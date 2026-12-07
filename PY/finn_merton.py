"""Shared Merton configuration and exact jump-diffusion transitions."""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
from finn_common import BaseConfig

LAMBDA_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 3.0, 4.0, 5.0)

@dataclass
class MertonConfig(BaseConfig):
    mu: float = 0.0  # Риск-нейтральная мера Q (r=0); дрифт между скачками равен mu - lambda*kappa - 0.5*sigma_diff^2.
    jump_intensity: float = 1.0  # Интенсивность скачков lambda под Q (базовый уровень: lambda = 1.0).
    jump_log_mean: float = -0.04  # Базовое среднее логарифма скачка при lambda=1 (при lambda>0 масштабируется в 1/sqrt(lambda)).
    jump_log_std: float = 0.08  # Базовое std логарифма скачка при lambda=1 (при lambda>0 масштабируется в 1/sqrt(lambda)).
    max_tau: float = 1.0  # Новый бейзлайн: равномерный срок tau ~ U(0, 1.0).
    transition_protocol: str = "merton_uniform_tau_short_step_v1"  # h=min(dt,tau); винеровский и пуассоновский мост при h<dt.

    def __post_init__(self) -> None:
        if not math.isfinite(self.jump_intensity) or self.jump_intensity < 0:
            raise ValueError("jump_intensity must be finite and non-negative")
        # Фиксируем годовую дисперсию скачков lambda*(mu_J^2 + sigma_J^2) = const = (-0.04)^2 + 0.08^2 = 0.008:
        # если переданы базовые значения при lambda=1, автоматически масштабируем их в 1/sqrt(lambda).
        base_jump_var = (-0.04)**2 + 0.08**2
        raw_jump_var = self.jump_log_mean**2 + self.jump_log_std**2
        if self.jump_intensity > 0 and self.jump_intensity != 1.0 and math.isclose(
                raw_jump_var, base_jump_var, rel_tol=1e-12, abs_tol=1e-15):
            scale = 1.0 / math.sqrt(self.jump_intensity)
            self.jump_log_mean = self.jump_log_mean * scale
            self.jump_log_std = self.jump_log_std * scale

    @property
    def jump_kappa(self) -> float:
        return math.expm1(self.jump_log_mean + 0.5 * self.jump_log_std**2)

    @property
    def jump_variance(self) -> float:
        return self.jump_intensity * (self.jump_log_mean**2 + self.jump_log_std**2)

    @property
    def diffusion_sigma(self) -> float:
        """Калиброванная диффузионная волатильность: sigma_diff^2 + lambda*(mu_J^2 + sigma_J^2) == sigma^2."""
        diff_var = self.sigma**2 - self.jump_variance
        if diff_var <= 0:
            raise ValueError(
                f"Дисперсия скачков lambda*(mu_J^2+sigma_J^2)={self.jump_variance:.6g} "
                f"должна быть строго меньше общей дисперсии sigma^2={self.sigma**2:.6g}"
            )
        return math.sqrt(diff_var)


def simulate_merton_components(cfg: MertonConfig, count: int, seed) -> dict[str, np.ndarray]:
    """Точный переход Мертона с калиброванной diffusion_sigma и дрифтом cfg.mu (по умолчанию 0 под Q)."""
    rng = np.random.default_rng(seed)
    shape = (count, cfg.path_steps)
    sigma_diff = cfg.diffusion_sigma
    diffusion = sigma_diff * math.sqrt(cfg.dt) * rng.standard_normal(shape)
    counts = np.zeros(shape, dtype=np.int64)
    jump_logs = np.zeros(shape, dtype=np.float64)
    if cfg.jump_intensity > 0:
        counts = rng.poisson(cfg.jump_intensity * cfg.dt, size=shape)
        jump_logs = (counts * cfg.jump_log_mean
                     + np.sqrt(counts) * cfg.jump_log_std * rng.standard_normal(shape))
        drift = cfg.mu - cfg.jump_intensity * cfg.jump_kappa - 0.5 * sigma_diff**2
        increments = drift * cfg.dt + diffusion + jump_logs
    else:
        increments = (cfg.mu - 0.5 * sigma_diff**2) * cfg.dt + diffusion
    logs = np.concatenate((np.zeros((count, 1)), np.cumsum(increments, axis=1)), axis=1)
    return {"paths": cfg.spot * np.exp(logs), "diffusion": diffusion,
            "jump_count": counts, "jump_logs": jump_logs}


def simulate_merton(cfg: MertonConfig, count: int, seed) -> np.ndarray:
    """Траектории S_t процесса Мертона; при jump_intensity=0 совпадают с simulate_gbm."""
    return simulate_merton_components(cfg, count, seed)["paths"]


def merton_step_to_maturity(s: np.ndarray, daily_next: np.ndarray, tau: np.ndarray,
                            daily_diffusion: np.ndarray, daily_count: np.ndarray,
                            daily_jump_logs: np.ndarray, cfg: MertonConfig,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Мертон в момент h=min(dt,tau), согласованный с дневной траекторией (винеровский + маркированный пуассоновский мост)."""
    h = np.minimum(cfg.dt, tau)
    sn, counts = daily_next.copy(), daily_count.copy()
    short = h < cfg.dt
    a = h[short] / cfg.dt
    sigma_diff = cfg.diffusion_sigma
    if cfg.jump_intensity > 0:
        diffusion = (a * daily_diffusion[short]
                     + sigma_diff * np.sqrt(h[short] * (1 - a)) * rng.standard_normal(int(short.sum())))
        n = daily_count[short]
        m = rng.binomial(n, a)
        fraction = np.divide(m, n, out=np.zeros_like(a), where=n > 0)
        jumps = (fraction * daily_jump_logs[short]
                 + cfg.jump_log_std * np.sqrt(m * (1 - fraction)) * rng.standard_normal(int(short.sum())))
        drift = cfg.mu - cfg.jump_intensity * cfg.jump_kappa - 0.5 * sigma_diff**2
        sn[short] = s[short] * np.exp(drift * h[short] + diffusion + jumps)
        counts[short] = m
    else:
        log_move = (a * np.log(daily_next[short] / s[short])
                    + sigma_diff * np.sqrt(h[short] * (1 - a)) * rng.standard_normal(int(short.sum())))
        sn[short] = s[short] * np.exp(log_move)
        counts[short] = 0
    # Сохраняем до float32, чтобы округление tau около dt не создавало ложную экспирацию.
    tau_next = np.maximum(tau - h, 0.0)
    return sn, h, tau_next, counts


def black_scholes(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                  sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Европейский call Black–Scholes, r=0, tau>0."""
    d1 = (np.log(s / k) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return s * ndtr(d1) - k * ndtr(d2), ndtr(d1)


def merton_price_delta(s: np.ndarray, k: np.ndarray, tau: np.ndarray,
                       cfg: MertonConfig, *, tail_tolerance: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Аналитическая цена и Delta Мертона с калиброванной diffusion_sigma; при jump_intensity=0 равна black_scholes."""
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
    call, delta = np.zeros_like(s), np.zeros_like(s)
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
    return call, delta


def test_contracts(cfg: MertonConfig) -> tuple[np.ndarray, np.ndarray, int]:
    """10 000 независимых тестовых контрактов (S, K) по заданному cfg.test_sampling."""
    path_seed, sample_seed = np.random.SeedSequence([cfg.effective_data_seed, 2]).spawn(2)
    rng = np.random.default_rng(sample_seed)
    if cfg.test_sampling == "uniform_spot_discrete_strike_1":
        # Единый тестовый набор с новым GBM-бейзлайном: S in [75, 125], K in {90..110} шаг $1.
        s = rng.uniform(cfg.test_spot_min, cfg.test_spot_max, cfg.test_samples)
        strikes = np.arange(round(cfg.test_strike_min), round(cfg.test_strike_max) + 1, dtype=float)
        k = rng.choice(strikes, size=cfg.test_samples, replace=True)
        return s, k, 0
    if cfg.test_sampling != "merton_spot_uniform_strike":
        raise ValueError(f"Unknown test_sampling: {cfg.test_sampling}")
    path_rng = np.random.default_rng(path_seed)
    pools, count, path_count = [], 0, 0
    while count < cfg.test_samples:
        paths = simulate_merton(cfg, cfg.test_paths, path_rng)
        states = paths[:, 1:].ravel()
        eligible = states[(states >= cfg.test_spot_min) & (states <= cfg.test_spot_max)]
        pools.append(eligible)
        count += eligible.size
        path_count += cfg.test_paths
    states = np.concatenate(pools)
    s = states[rng.choice(states.size, cfg.test_samples, replace=False)]
    k = rng.uniform(cfg.test_strike_min, cfg.test_strike_max, cfg.test_samples)
    return s, k, path_count


def make_dataset(cfg: MertonConfig, split: str) -> dict[str, np.ndarray]:
    """Равномерные сроки; 100 разных дневных интервалов на путь, короткие шаги до выплаты."""
    split_id, count = {"train": (0, cfg.train_paths),
                       "validation": (1, cfg.validation_paths)}[split]
    # Пути и контракты используют те же три потока SeedSequence, что и GBM.
    path_seed, sample_seed, bridge_seed = np.random.SeedSequence(
        [cfg.effective_data_seed, split_id]).spawn(3)
    simulated = simulate_merton_components(cfg, count, path_seed)
    paths = simulated["paths"]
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
    sn, h, tau_next, jumps = merton_step_to_maturity(
        s, daily_next, tau,
        simulated["diffusion"][rows, steps],
        simulated["jump_count"][rows, steps],
        simulated["jump_logs"][rows, steps],
        cfg, bridge_rng,
    )
    return {"s": s, "s_next": sn, "k": k, "tau": tau, "tau_next": tau_next,
            "h": h, "path_id": rows, "step": steps, "jump_count": jumps}


def make_train_spot_pool(cfg: MertonConfig) -> tuple[dict[str, torch.Tensor], int]:
    """Пул однодневных переходов Мертона (S_t, S_{t+1}, diffusion, jump_count, jump_logs) для train (split_id=0)."""
    path_seed, batch_seed_seq = np.random.SeedSequence([cfg.effective_data_seed, 0]).spawn(2)
    simulated = simulate_merton_components(cfg, cfg.train_paths, path_seed)
    paths = simulated["paths"]
    pool = {
        "s": torch.as_tensor(paths[:, :-1].reshape(-1), dtype=torch.float64, device=cfg.device),
        "sn": torch.as_tensor(paths[:, 1:].reshape(-1), dtype=torch.float64, device=cfg.device),
        "diff": torch.as_tensor(simulated["diffusion"].reshape(-1), dtype=torch.float64, device=cfg.device),
        "jcnt": torch.as_tensor(simulated["jump_count"].reshape(-1), dtype=torch.int64, device=cfg.device),
        "jlog": torch.as_tensor(simulated["jump_logs"].reshape(-1), dtype=torch.float64, device=cfg.device),
    }
    batch_seed = int(batch_seed_seq.generate_state(1, dtype=np.uint64)[0] & np.uint64(0x7FFFFFFFFFFFFFFF))
    return pool, batch_seed


def sample_transition(pool, cfg, rng, size=None):
    """Float64 contract transition; keep rounding until after hedge values are computed."""
    n = cfg.batch_size if size is None else size
    device = pool["s"].device
    idx = torch.randint(pool["s"].shape[0], (n,), generator=rng, device=device)
    s = pool["s"][idx]
    daily_next = pool["sn"][idx]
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
    short = h < dt
    bridge_var = torch.clamp(h * (1.0 - a), min=0.0)
    sigma_diff = cfg.diffusion_sigma
    z_diff = torch.randn((n,), generator=rng, device=device, dtype=torch.float64)
    daily_count = pool["jcnt"][idx]

    if cfg.jump_intensity > 0:
        daily_diff = pool["diff"][idx]
        daily_jlog = pool["jlog"][idx]
        diff_h = a * daily_diff + sigma_diff * torch.sqrt(bridge_var) * z_diff
        jumps_h = torch.zeros((n,), device=device, dtype=torch.float64)
        counts_h = torch.where(short, torch.zeros_like(daily_count), daily_count)

        has_jumps = short & (daily_count > 0)
        j_indices = torch.nonzero(has_jumps, as_tuple=False).squeeze(1)
        if j_indices.numel() > 0:
            n_j = daily_count[j_indices]
            a_j = a[j_indices]
            jlog_j = daily_jlog[j_indices]
            max_n = int(n_j.max().item())
            u_j = torch.rand((j_indices.numel(), max_n), generator=rng, device=device, dtype=torch.float64)
            col_j = torch.arange(max_n, device=device, dtype=torch.int64).unsqueeze(0)
            m_j = ((u_j < a_j.unsqueeze(1)) & (col_j < n_j.unsqueeze(1))).sum(dim=1)
            m_jf = m_j.to(torch.float64)
            frac_j = m_jf / n_j.to(torch.float64)
            z_j = torch.randn((j_indices.numel(),), generator=rng, device=device, dtype=torch.float64)
            j_var = torch.clamp(m_jf * (1.0 - frac_j), min=0.0)
            jumps_h[j_indices] = frac_j * jlog_j + cfg.jump_log_std * torch.sqrt(j_var) * z_j
            counts_h[j_indices] = m_j

        drift = cfg.mu - cfg.jump_intensity * cfg.jump_kappa - 0.5 * sigma_diff**2
        sn = torch.where(short, s * torch.exp(drift * h + diff_h + jumps_h), daily_next)
    else:
        log_move = a * torch.log(daily_next / s) + sigma_diff * torch.sqrt(bridge_var) * z_diff
        sn = torch.where(short, s * torch.exp(log_move), daily_next)
        counts_h = torch.zeros((n,), device=device, dtype=torch.int64)

    tau_next = torch.clamp(tau - h, min=0.0)
    return (s, sn, k, tau, tau_next), counts_h, idx, h
