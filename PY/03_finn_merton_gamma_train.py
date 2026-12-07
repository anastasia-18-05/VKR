"""FINN Merton delta-gamma experiment; importing this module never starts training."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import finn_common as common
import finn_runner as runner
import finn_evaluation as evaluation
from finn_common import FINN, VOLATILITY_LEVELS, RUN_SEEDS, WORKER_THREADS, PLOT_TRAIN_SAMPLES
import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
import torch

from finn_merton import MertonConfig, test_contracts, sample_transition, make_dataset as make_merton_dataset, make_train_spot_pool as make_merton_pool

KIND = "merton_gamma"
REFERENCE = "Merton"
QUANTITIES = ('price', 'delta', 'gamma')
TRAINING_WORKERS = 6
PREDICTION_PROTOCOL = "Network price C = K * net(S/K, tau); Delta = dC/dS and Gamma = d^2C/dS^2 via autograd"

@dataclass
class Config(MertonConfig):
    hedge_tau: float = 0.12
    transition_protocol: str = "merton_delta_gamma_uniform_tau_short_step_v1"
    gamma_mask: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        if self.hedge_tau <= self.dt:
            raise ValueError("hedge_tau must exceed dt")

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

DATA_COLUMNS = ('s', 's_next', 'k', 'tau', 'tau_next', 'hedge_price', 'hedge_next_price', 'hedge_delta', 'hedge_gamma')
SAMPLE_COLUMNS = (*DATA_COLUMNS, "h", "path_id", "step", "jump_count")


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * np.square(x))


def black_scholes(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                  sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Европейский call Black–Scholes (Цена, Delta, Gamma), r=0, tau>0."""
    s, k, tau = np.broadcast_arrays(np.asarray(s, dtype=np.float64),
                                    np.asarray(k, dtype=np.float64),
                                    np.asarray(tau, dtype=np.float64))
    vol_sqrt_t = sigma * np.sqrt(tau)
    d1 = (np.log(s / k) + 0.5 * sigma**2 * tau) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    price = s * ndtr(d1) - k * ndtr(d2)
    delta = ndtr(d1)
    gamma = _norm_pdf(d1) / (s * vol_sqrt_t)
    return price, delta, gamma


def merton_price_delta_gamma(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                             cfg: Config, *, tail_tolerance: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Аналитическая цена, Delta и Gamma Мертона с калиброванной diffusion_sigma; при jump_intensity=0 равна black_scholes."""
    sigma_diff = cfg.diffusion_sigma
    if cfg.jump_intensity == 0:
        return black_scholes(s, k, tau, sigma_diff)
    s, k, tau = np.broadcast_arrays(np.asarray(s, dtype=np.float64),
                                    np.asarray(k, dtype=np.float64),
                                    np.asarray(tau, dtype=np.float64))
    mean_count = cfg.jump_intensity * tau
    stock_count = cfg.jump_intensity * (1.0 + cfg.jump_kappa) * tau
    max_mean = float(max(np.max(mean_count), np.max(stock_count)))
    n_max = 0 if max_mean == 0 else int(poisson.isf(tail_tolerance, max_mean))
    while poisson.sf(n_max, max_mean) > tail_tolerance:
        n_max += 1
    call = np.zeros_like(s)
    delta = np.zeros_like(s)
    gamma = np.zeros_like(s)
    drift = (-cfg.jump_intensity * cfg.jump_kappa - 0.5 * sigma_diff**2) * tau
    for n in range(n_max + 1):
        std = np.sqrt(sigma_diff**2 * tau + n * cfg.jump_log_std**2)
        d2 = (np.log(s / k) + drift + n * cfg.jump_log_mean) / std
        d1 = d2 + std
        weight = poisson.pmf(n, mean_count)
        stock_weight = poisson.pmf(n, stock_count)
        stock_leg = stock_weight * ndtr(d1)
        call += s * stock_leg - k * weight * ndtr(d2)
        delta += stock_leg
        gamma += stock_weight * _norm_pdf(d1) / (s * std)
    return call, delta, gamma


def merton_price_delta(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                       cfg: Config, *, tail_tolerance: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Обратная совместимость: возвращает (price, delta)."""
    p, d, _ = merton_price_delta_gamma(s, k, tau, cfg, tail_tolerance=tail_tolerance)
    return p, d


def _merton_n_max(cfg: Config, max_tau_val: float, tail_tolerance: float = 1e-12) -> int:
    if cfg.jump_intensity <= 0:
        return 0
    max_mean = cfg.jump_intensity * max(1.0, 1.0 + cfg.jump_kappa) * float(max_tau_val)
    n_max = 0 if max_mean <= 0 else int(poisson.isf(tail_tolerance, max_mean))
    while poisson.sf(n_max, max_mean) > tail_tolerance:
        n_max += 1
    return n_max


def _merton_call_price_torch(s: torch.Tensor, k: torch.Tensor, tau: torch.Tensor,
                             cfg: Config, n_max: int) -> torch.Tensor:
    """Точная аналитическая цена call-опциона Мертона на GPU/CPU в float64 (векторизованный ряд Пуассона)."""
    sigma_diff = cfg.diffusion_sigma
    if cfg.jump_intensity == 0:
        vol_sqrt_t = sigma_diff * torch.sqrt(tau)
        d1 = (torch.log(s / k) + 0.5 * sigma_diff**2 * tau) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        return s * torch.special.ndtr(d1) - k * torch.special.ndtr(d2)

    device = s.device
    n_arr = torch.arange(n_max + 1, device=device, dtype=torch.float64).unsqueeze(0)
    log_fact = torch.lgamma(n_arr + 1.0)
    mean_c = (cfg.jump_intensity * tau).unsqueeze(1)
    stock_c = (cfg.jump_intensity * (1.0 + cfg.jump_kappa) * tau).unsqueeze(1)
    w_n = torch.exp(-mean_c + n_arr * torch.log(mean_c.clamp_min(1e-300)) - log_fact)
    ws_n = torch.exp(-stock_c + n_arr * torch.log(stock_c.clamp_min(1e-300)) - log_fact)
    std_n = torch.sqrt((sigma_diff**2 * tau).unsqueeze(1) + n_arr * (cfg.jump_log_std**2))
    drift_t = ((-cfg.jump_intensity * cfg.jump_kappa - 0.5 * sigma_diff**2) * tau).unsqueeze(1)
    d2_n = (torch.log(s / k).unsqueeze(1) + drift_t + n_arr * cfg.jump_log_mean) / std_n
    d1_n = d2_n + std_n
    return (s.unsqueeze(1) * ws_n * torch.special.ndtr(d1_n)
            - k.unsqueeze(1) * w_n * torch.special.ndtr(d2_n)).sum(dim=1)


def make_dataset(cfg: Config, split: str) -> dict[str, np.ndarray]:
    """Равномерные сроки; 100 разных дневных интервалов на путь, короткие шаги до выплаты + ATM опцион для гамма-хеджа."""
    data = make_merton_dataset(cfg, split)
    s, sn, h = (data[key] for key in ("s", "s_next", "h"))
    # ATM хеджирующий опцион H_t по методологии статьи (Definition 3.3, Algorithm 1):
    # страйк K_H = S_t фиксируется в начале шага t, срок до погашения tau_H = cfg.hedge_tau;
    # в конце шага t+h спот равен S_{t+h}, страйк остаётся K_H = S_t, а срок равен tau_H - h.
    hedge_tau_arr = np.full_like(s, cfg.hedge_tau)
    hp, hd, hg = merton_price_delta_gamma(s, s, hedge_tau_arr, cfg)
    hn, _, _ = merton_price_delta_gamma(sn, s, hedge_tau_arr - h, cfg)
    if not np.all(np.isfinite(hg)) or np.any(hg <= 1e-12):
        raise ValueError("Degenerate hedging instrument Gamma_H encountered (violates Assumption 3.2)")
    return {**data, "hedge_price": hp, "hedge_next_price": hn, "hedge_delta": hd, "hedge_gamma": hg}


def make_train_spot_pool(cfg: Config) -> tuple[dict, int]:
    """Пул однодневных переходов Мертона + предвычисленные ATM-параметры хедж-опциона H_t (K_H = S_t)."""
    pool, batch_seed = make_merton_pool(cfg)
    s_t, sn_t = pool["s"], pool["sn"]

    # По однородности степени 1 при K_H = S_t и tau_H = const:
    # H_t = S_t * h0, Delta_H = d0, Gamma_H = g0 / S_t.
    h0_arr, d0_arr, g0_arr = merton_price_delta_gamma(
        np.array([1.0]), np.array([1.0]), np.array([cfg.hedge_tau]), cfg
    )
    h0, d0, g0 = float(h0_arr[0]), float(d0_arr[0]), float(g0_arr[0])
    if not (math.isfinite(g0) and g0 > 1e-12):
        raise ValueError("Degenerate hedging instrument Gamma_H encountered (violates Assumption 3.2)")

    # Предвычисляем H_{t+dt}(S_{t+dt}, K_H = S_t, tau_H - dt) для всех 2.5 млн полных дневных шагов чанками на устройстве.
    n_max = _merton_n_max(cfg, cfg.hedge_tau)
    tau_next_daily = float(cfg.hedge_tau - cfg.dt)
    hn_chunks = []
    chunk_sz = 250_000
    with torch.no_grad():
        for start in range(0, s_t.shape[0], chunk_sz):
            s_c = s_t[start:start + chunk_sz]
            sn_c = sn_t[start:start + chunk_sz]
            tt_c = torch.full_like(s_c, tau_next_daily)
            hn_chunks.append(_merton_call_price_torch(sn_c, s_c, tt_c, cfg, n_max))
    hn_daily = torch.cat(hn_chunks, dim=0)

    pool.update(hn_daily=hn_daily, h0=h0, d0=d0, g0=g0, n_max=n_max)
    return pool, batch_seed


def sample_dynamic_batch(pool: dict, cfg: Config,
                         rng: torch.Generator, size: int | None = None,
                         return_jump_count: bool = False) -> tuple:
    """Динамический батч Мертона + ATM хедж-опцион H_t (K_H = S_t) с точным мостом при tau < dt."""
    values, counts_h, idx, h = sample_transition(pool, cfg, rng, size)
    s, sn, k, tau, tau_next = values
    short = h < cfg.dt
    # Параметры хеджирующего ATM-опциона H_t (K_H = S_t, tau_H = cfg.hedge_tau):
    hp = s * pool["h0"]
    hd = torch.full_like(s, pool["d0"])
    hg = pool["g0"] / s
    hn = pool["hn_daily"][idx].clone()
    short_indices = torch.nonzero(short, as_tuple=False).squeeze(1)
    if short_indices.numel() > 0:
        hn[short_indices] = _merton_call_price_torch(
            sn[short_indices],
            s[short_indices],
            cfg.hedge_tau - h[short_indices],
            cfg,
            pool["n_max"],
        )

    batch = tuple(v.to(torch.float32).unsqueeze(1) for v in (s, sn, k, tau, tau_next, hp, hn, hd, hg))
    if return_jump_count:
        return batch, counts_h
    return batch


def losses(model: FINN, batch: tuple[torch.Tensor, ...], cfg: Config,
           training: bool) -> dict[str, torch.Tensor]:
    """Delta-Gamma Hedging Loss по методологии статьи (Definition 3.3, Eq. (2)-(6), Algorithm 1)."""
    s, sn, k, tau, next_tau, hp, hn, hd, hg = batch
    s = s.detach().requires_grad_(True)
    price = model.price(s, k, tau)
    # Первая производная по споту (Delta_C); create_graph=True обязателен для взятия второй производной Gamma_C.
    delta = torch.autograd.grad(price.sum(), s, create_graph=True, retain_graph=True)[0]
    # Вторая производная по споту (Gamma_C); при training=True градиент по параметрам сети течёт и через Gamma_C.
    gamma = torch.autograd.grad(delta.sum(), s, create_graph=training, retain_graph=training)[0]
    with torch.set_grad_enabled(training):
        next_price = model.price(sn, k, next_tau)
    # Коэффициенты дельта-гамма-нейтрального портфеля (Eq. 5 и Algorithm 1, строки 7-9):
    # eta_t = Gamma_t / Gamma_{H,t}, alpha_t = Delta_t - eta_t * Delta_{H,t}
    eta = gamma / hg
    alpha = delta - eta * hd
    # Приращение самофинансируемого портфеля при r=0:
    # Pi_{t+h} - Pi_t = alpha_t * (S_{t+h} - S_t) + eta_t * (H_{t+h} - H_t) - (C_{t+h} - C_t)
    residual = alpha * (sn - s) + eta * (hn - hp) - (next_price - price)
    return {"loss": residual.square().mean()}


def predict(model: FINN, s: np.ndarray, k: np.ndarray, tau: np.ndarray,
            cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Гладкое предсказание цены C = K * net(S/K, tau), Delta = dC/dS и Gamma = d^2C/dS^2 через autograd."""
    model.eval()
    prices, deltas, gammas = [], [], []
    with torch.enable_grad():
        for start in range(0, len(s), cfg.batch_size):
            values = (s[start:start + cfg.batch_size], k[start:start + cfg.batch_size],
                      tau[start:start + cfg.batch_size])
            st, kt, tt = [torch.as_tensor(v.reshape(-1, 1), dtype=torch.float32,
                                         device=cfg.device) for v in values]
            st = st.detach().requires_grad_(True)
            p = model.price(st, kt, tt)  # Гладкая цена без floor -> точные C^inf производные Delta и Gamma.
            delta = torch.autograd.grad(p.sum(), st, create_graph=True, retain_graph=True)[0]
            gamma = torch.autograd.grad(delta.sum(), st)[0]
            prices.append(p.detach().cpu().numpy().ravel())
            deltas.append(delta.detach().cpu().numpy().ravel())
            gammas.append(gamma.detach().cpu().numpy().ravel())
    p_arr, d_arr, g_arr = np.concatenate(prices), np.concatenate(deltas), np.concatenate(gammas)
    if not (np.isfinite(p_arr).all() and np.isfinite(d_arr).all() and np.isfinite(g_arr).all()):
        raise FloatingPointError("Non-finite price, delta, or gamma prediction")
    return p_arr, d_arr, g_arr


def reference(s, k, tau, cfg):
    return merton_price_delta_gamma(s, k, tau, cfg)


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
