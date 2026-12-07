"""FINN GBM experiment; importing this module never starts training."""
from __future__ import annotations

import math
import sys

import finn_common as common
import finn_runner as runner
import finn_evaluation as evaluation
from finn_common import BaseConfig, FINN, VOLATILITY_LEVELS, RUN_SEEDS, WORKER_THREADS, PLOT_TRAIN_SAMPLES
from finn_common import predict, delta_loss as losses
import numpy as np
from scipy.special import ndtr
import torch


KIND = "gbm"
REFERENCE = "BSM"
QUANTITIES = ('price', 'delta')
TRAINING_WORKERS = 10
PREDICTION_PROTOCOL = "Network price C = K * net(S/K, tau); Delta = dC/dS via autograd"

Config = BaseConfig

DATA_COLUMNS = ('s', 's_next', 'k', 'tau', 'tau_next')
SAMPLE_COLUMNS = (*DATA_COLUMNS, "h", "path_id", "step")


def simulate_gbm(cfg: Config, count: int, seed) -> np.ndarray:
    """Точный переход GBM (35) с дрифтом cfg.mu; seed также принимает Generator."""
    rng = np.random.default_rng(seed)
    increments = ((cfg.mu - 0.5 * cfg.sigma**2) * cfg.dt
                  + cfg.sigma * math.sqrt(cfg.dt) * rng.standard_normal((count, cfg.path_steps)))
    logs = np.concatenate((np.zeros((count, 1)), np.cumsum(increments, axis=1)), axis=1)
    return cfg.spot * np.exp(logs)


def gbm_step_to_maturity(s: np.ndarray, daily_next: np.ndarray, tau: np.ndarray,
                         cfg: Config, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GBM в момент h=min(dt,tau), согласованный с уже созданной дневной траекторией."""
    h = np.minimum(cfg.dt, tau)
    sn = daily_next.copy()
    short = h < cfg.dt
    # Условный лог-GBM внутри дня: среднее a*log(S_day/S), дисперсия sigma²*h*(1-a).
    a = h[short] / cfg.dt
    log_move = (a * np.log(daily_next[short] / s[short])
                + cfg.sigma * np.sqrt(h[short] * (1-a)) * rng.standard_normal(int(short.sum())))
    sn[short] = s[short] * np.exp(log_move)
    # Сохраняем до float32, чтобы округление tau около dt не создавало ложную экспирацию.
    tau_next = np.maximum(tau - h, 0.0)
    return sn, h, tau_next


def make_dataset(cfg: Config, split: str) -> dict[str, np.ndarray]:
    """Равномерные сроки; 100 разных дневных интервалов на путь, короткие шаги до выплаты."""
    split_id, count = {"train": (0, cfg.train_paths),
                       "validation": (1, cfg.validation_paths)}[split]
    # Пути и контракты используют прежние потоки; третий поток достраивает короткие шаги.
    path_seed, sample_seed, bridge_seed = np.random.SeedSequence(
        [cfg.effective_data_seed, split_id]).spawn(3)
    paths = simulate_gbm(cfg, count, path_seed)
    rng = np.random.default_rng(sample_seed)
    bridge_rng = np.random.default_rng(bridge_seed)
    rows = np.repeat(np.arange(count), cfg.transitions_per_path)
    steps = np.concatenate([rng.choice(cfg.path_steps, cfg.transitions_per_path, replace=False)
                            for _ in range(count)])
    s, daily_next = paths[rows, steps], paths[rows, steps + 1]
    ratio = rng.uniform(cfg.m_min, cfg.m_max, s.size)
    if cfg.atm_fraction:
        ratio = np.where(rng.random(s.size) < cfg.atm_fraction,
                         rng.uniform(0.8, 1.2, s.size), ratio)
    k = s / ratio if cfg.sampling == "spot_over_strike" else s * ratio
    tau = rng.uniform(cfg.min_tau, cfg.max_tau, s.size)  # Никаких замен сроков или квот.
    sn, h, tau_next = gbm_step_to_maturity(s, daily_next, tau, cfg, bridge_rng)
    return {"s": s, "s_next": sn, "k": k, "tau": tau, "tau_next": tau_next,
            "h": h, "path_id": rows, "step": steps}


def make_train_spot_pool(cfg: Config) -> tuple[dict, int]:
    """Пул однодневных GBM-переходов (S_t, S_{t+1}) только для ветки train (split_id=0)."""
    path_seed, batch_seed_seq = np.random.SeedSequence([cfg.effective_data_seed, 0]).spawn(2)
    paths = simulate_gbm(cfg, cfg.train_paths, path_seed)
    pool_s = torch.as_tensor(paths[:, :-1].reshape(-1), dtype=torch.float64, device=cfg.device)
    pool_sn = torch.as_tensor(paths[:, 1:].reshape(-1), dtype=torch.float64, device=cfg.device)
    batch_seed = int(batch_seed_seq.generate_state(1, dtype=np.uint64)[0] & np.uint64(0x7FFFFFFFFFFFFFFF))
    return {"s": pool_s, "sn": pool_sn}, batch_seed


def sample_dynamic_batch(pool: dict, cfg: Config,
                         rng: torch.Generator, size: int | None = None,
                         return_jump_count: bool = False) -> tuple[torch.Tensor, ...]:
    """Fresh contracts and the conditional GBM bridge for h=min(dt,tau)."""
    n = cfg.batch_size if size is None else size
    pool_s, pool_sn = pool["s"], pool["sn"]
    device = pool_s.device
    idx = torch.randint(pool_s.shape[0], (n,), generator=rng, device=device)
    s = pool_s[idx]
    daily_next = pool_sn[idx]
    ratio = cfg.m_min + (cfg.m_max - cfg.m_min) * torch.rand(
        (n,), generator=rng, device=device, dtype=torch.float64)
    if cfg.atm_fraction:
        atm_mask = torch.rand((n,), generator=rng, device=device, dtype=torch.float64) < cfg.atm_fraction
        atm_ratio = 0.8 + 0.4 * torch.rand((n,), generator=rng, device=device, dtype=torch.float64)
        ratio = torch.where(atm_mask, atm_ratio, ratio)
    k = s / ratio if cfg.sampling == "spot_over_strike" else s * ratio
    dt = float(cfg.dt)
    tau = cfg.min_tau + (cfg.max_tau - cfg.min_tau) * torch.rand(
        (n,), generator=rng, device=device, dtype=torch.float64)
    h = torch.clamp(tau, max=dt)
    a = h / dt
    bridge_var = torch.clamp(h * (1.0 - a), min=0.0)
    z = torch.randn((n,), generator=rng, device=device, dtype=torch.float64)
    log_move = a * torch.log(daily_next / s) + cfg.sigma * torch.sqrt(bridge_var) * z
    sn = torch.where(h < dt, s * torch.exp(log_move), daily_next)
    tau_next = torch.clamp(tau - h, min=0.0)
    batch = tuple(v.to(torch.float32).unsqueeze(1) for v in (s, sn, k, tau, tau_next))
    return (batch, None) if return_jump_count else batch


def black_scholes(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                  sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Только проверка: европейский call, r=0, tau>0."""
    d1 = (np.log(s / k) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return s * ndtr(d1) - k * ndtr(d2), ndtr(d1)


def test_contracts(cfg: Config) -> tuple[np.ndarray, np.ndarray, int]:
    """10 000 независимых тестовых контрактов (S, K) по заданному cfg.test_sampling."""
    path_seed, sample_seed = np.random.SeedSequence([cfg.effective_data_seed, 2]).spawn(2)
    rng = np.random.default_rng(sample_seed)
    if cfg.test_sampling == "uniform_spot_discrete_strike_1":
        # v1 Section 5.3 (pp. 19-20): S in [75, 125], K in {90, 91, ..., 110} with $1 increments.
        s = rng.uniform(cfg.test_spot_min, cfg.test_spot_max, cfg.test_samples)
        strikes = np.arange(round(cfg.test_strike_min), round(cfg.test_strike_max) + 1, dtype=float)
        k = rng.choice(strikes, size=cfg.test_samples, replace=True)
        return s, k, 0
    if cfg.test_sampling != "gbm_spot_uniform_strike":
        raise ValueError(f"Unknown test_sampling: {cfg.test_sampling}")
    path_rng = np.random.default_rng(path_seed)
    pools, count, path_count = [], 0, 0
    # При нехватке подходящих состояний добавляем новые траектории, не дублируем точки.
    while count < cfg.test_samples:
        paths = simulate_gbm(cfg, cfg.test_paths, path_rng)
        states = paths[:, 1:].ravel()  # Начальное одинаковое S0 не включаем.
        eligible = states[(states >= cfg.test_spot_min) & (states <= cfg.test_spot_max)]
        pools.append(eligible)
        count += eligible.size
        path_count += cfg.test_paths
    states = np.concatenate(pools)
    s = states[rng.choice(states.size, cfg.test_samples, replace=False)]
    k = rng.uniform(cfg.test_strike_min, cfg.test_strike_max, cfg.test_samples)
    return s, k, path_count


def reference(s, k, tau, cfg):
    return black_scholes(s, k, tau, cfg.sigma)


def evaluate(model, cfg, out):
    return evaluation.evaluate(sys.modules[__name__], model, cfg, out)


def completed_report(directory, cfg):
    return evaluation.completed_report(sys.modules[__name__], directory, cfg)


def draw_prediction_plots(*args, **kwargs):
    return evaluation.draw_prediction_plots(sys.modules[__name__], *args, **kwargs)


def fixed_dataset(cfg, split, directory):
    return common.fixed_dataset(sys.modules[__name__], cfg, split, directory)


def save_train_distribution_subset(pool, batch, jumps, cfg, rng, directory, count=PLOT_TRAIN_SAMPLES):
    return common.save_train_distribution_subset(sys.modules[__name__], pool, batch, jumps, cfg, rng, directory, count)


def device_dataset(data, cfg):
    return common.device_dataset(data, cfg, DATA_COLUMNS)


def train(cfg, out, tb_dir=None):
    return common.train(sys.modules[__name__], cfg, out, tb_dir)


def execution_settings(workers=TRAINING_WORKERS, worker_threads=WORKER_THREADS):
    return runner.execution_settings(sys.modules[__name__], workers, worker_threads)


def launch_training(directory, workers=TRAINING_WORKERS, worker_threads=WORKER_THREADS):
    return runner.launch(sys.modules[__name__], directory, workers, worker_threads)


def launch_evaluation(directory, workers=TRAINING_WORKERS, worker_threads=WORKER_THREADS):
    return runner.launch(sys.modules[__name__], directory, workers, worker_threads, evaluate=True)


if __name__ == "__main__":
    runner.main(sys.modules[__name__])
