"""Shared FINN network, training loop, data I/O and metrics."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

VOLATILITY_LEVELS = [0.125, 0.15, 0.175]
RUN_SEEDS = list(range(42, 52))
WORKER_THREADS = 1
PLOT_TRAIN_SAMPLES = 5000
TABLE_MATURITIES = (0.24, 0.28, 0.32, 0.36, 0.40, 0.44, 0.48)
METRICS = ("RMAD", "RMSE_relative", "NMAD", "MAD", "MSE")

@dataclass
class BaseConfig:
    seed: int = 42  # Начальный seed; серия и усреднение задаются через RUN_SEEDS.
    data_seed: int | None = 42
    sigma: float = 0.15
    mu: float = 0.0  # Риск-нейтральный дрифт: mu = r = 0.
    spot: float = 100.0  # S0; GBM с дрифтом mu, без дивидендов, r=0.
    dt: float = 1 / 250  # Один торговый день.
    max_tau: float = 2.0  # Верхняя граница по Figure 2
    # Согласовано: m=S/K ~ U(0.5,2), K=S/m.
    m_min: float = 0.5
    m_max: float = 2.0
    train_sampling: str = "dynamic_contracts"  # "fixed" или "dynamic_contracts" (свежие K, tau на каждом батче).
    train_paths: int = 5000  # В fixed: train_paths*100 примеров; в dynamic_contracts: train_paths*path_steps переходов S.
    validation_paths: int = 2500  # Отдельные независимые траектории для фиксированной валидации.
    transitions_per_path: int = 100  # Число переходов на путь в фиксированных выборках (train/val).
    test_paths: int = 256  # Пакет независимых траекторий для набора 10 000 точек.
    test_samples: int = 10000  # Те же пары (S,K) при каждом из семи сроков.
    test_spot_min: float = 75.0  # Отбор состояний S, без обрезания GBM-цен.
    test_spot_max: float = 125.0
    test_strike_min: float = 90.0
    test_strike_max: float = 110.0
    test_sampling: str = "uniform_spot_discrete_strike_1"  # Или "gbm_spot_uniform_strike".
    batch_size: int = 5000
    epochs: int = 250
    steps_per_epoch: int = 500
    learning_rate: float = 5e-4  # Оптимальный старт по серии экспериментов и разд. 4.8.1 (0.0005)
    patience: int = 40
    lr_final_ratio: float = 0.02  # lr в последней эпохе / начальный lr (5e-4 -> 1e-5)
    adam_eps: float = 1e-8  # Стандартный epsilon в PyTorch Adam
    weight_init: str = "pytorch_default"  # Стандартная инициализация PyTorch nn.Linear или "xavier_uniform"
    min_tau: float = 0.0  # Равномерный срок от 0 до max_tau, без добавленной массы у нуля.
    path_horizon: float = 2.0  # t от 0 до 2 лет: ровно 500 переходов.
    sampling: str = "spot_over_strike"  # Равномерно S/K, K = S / m.
    atm_fraction: float = 0.0  # Базовый опыт: без дополнительной массы около ATM
    transition_protocol: str = "uniform_tau_short_step_v1"  # h=min(dt,tau); лог-броуновский мост при h<dt.
    price_mask: float = 0.1  # Порог маски delta для метрик цены (|C_BSM| >= price_mask)
    delta_mask: float = 0.01  # Порог маски delta для метрик Delta (|Delta_BSM| >= delta_mask)
    surface_sigma: float = 0.15  # Срез sigma для графиков.
    surface_tau: float = 0.36  # Срез tau для графиков.
    device: str = "cpu"
    threads: int = 4

    @property
    def effective_data_seed(self) -> int:
        return self.seed if self.data_seed is None else self.data_seed

    @property
    def path_steps(self) -> int:
        return int(round(self.path_horizon / self.dt))

    @property
    def train_samples(self) -> int:
        return self.train_paths * self.transitions_per_path

    @property
    def train_spot_transitions(self) -> int:
        return self.train_paths * self.path_steps

    @property
    def train_samples_per_epoch(self) -> int:
        return self.steps_per_epoch * self.batch_size

    @property
    def saved_train_samples(self) -> int:
        return PLOT_TRAIN_SAMPLES if self.train_sampling == "dynamic_contracts" else self.train_samples

    @property
    def validation_samples(self) -> int:
        return self.validation_paths * self.transitions_per_path


class FINN(nn.Module):
    """Точно 2 -> 50 -> 50 -> 1; tanh, tanh, softplus; выход C/K."""

    def __init__(self, weight_init: str = "pytorch_default") -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, 50), nn.Tanh(),
            nn.Linear(50, 50), nn.Tanh(),
            nn.Linear(50, 1), nn.Softplus(),
        )
        if weight_init == "xavier_uniform":
            for layer in self.layers:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        elif weight_init != "pytorch_default":
            raise ValueError(f"Unknown weight_init: {weight_init}")

    def forward(self, m: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat((m, tau), dim=1))

    def price(self, s: torch.Tensor, k: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        raw_price = k * self(s / k, tau)
        # В экспирацию цена известна по контракту; отдельного terminal loss нет.
        return torch.where(tau <= 0, (s - k).clamp_min(0), raw_price)


def sample_batch(dataset: tuple[torch.Tensor, ...], size: int,
                 rng: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Повторные обращения к фиксированному train не создают новых контрактов."""
    indices = torch.randint(dataset[0].shape[0], (size,), generator=rng, device=dataset[0].device)
    return tuple(values[indices] for values in dataset)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_history(path: Path) -> np.ndarray:
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, deletechars=""))


def load_checkpoint(path: Path, device: str, expected_config: BaseConfig | None = None) -> dict:
    saved = torch.load(path, map_location=device, weights_only=True)
    if expected_config is not None and saved["config"] != asdict(expected_config):
        raise ValueError(f"Checkpoint configuration mismatch: {path}")
    return saved


def restore_model(saved: dict, device: str) -> FINN:
    model = FINN().to(device)
    model.load_state_dict(saved["state_dict"])
    return model


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_directory(directory: Path, cfg: BaseConfig) -> Path:
    return Path(directory) / f"sigma_{cfg.sigma:.3f}" / f"seed_{cfg.seed}"


def checked_training_summary(folder: Path, cfg: BaseConfig) -> dict | None:
    """Only a fully written training result can bypass training after a restart."""
    folder = Path(folder)
    config_path = folder / "config.json"
    if config_path.exists() and read_json(config_path) != asdict(cfg):
        raise ValueError(f"Configuration mismatch: {folder}")
    summary_path = folder / "training_summary.json"
    if not summary_path.is_file():
        return None
    required = ("config.json", "best_model.pt", "last_model.pt", "history.csv",
                "train_samples.npz", "validation_samples.npz")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete training result in {folder}: {missing}")
    summary = read_json(summary_path)
    if not (1 <= summary["best_epoch"] <= summary["last_epoch"] <= cfg.epochs):
        raise ValueError(f"Invalid training epochs: {folder}")
    if summary["optimizer_steps"] != summary["last_epoch"] * cfg.steps_per_epoch:
        raise ValueError(f"Invalid optimizer step count: {folder}")
    for filename, epoch_key, loss_key in (
        ("best_model.pt", "best_epoch", "best_validation_loss"),
        ("last_model.pt", "last_epoch", "last_validation_loss"),
    ):
        saved = load_checkpoint(folder / filename, "cpu", cfg)
        if (saved["epoch"] != summary[epoch_key]
                or saved["validation"]["loss"] != summary[loss_key]
                or not math.isfinite(summary[loss_key])):
            raise ValueError(f"Checkpoint/summary mismatch: {folder / filename}")
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def paper_metrics(pred: np.ndarray, target: np.ndarray, tolerance: float) -> dict:
    """Метрики F.1 (v2) и Table 1 (v1): RMAD (62), relative RMSE (63), NMAD (67), MAD (v1/64), MSE (68)."""
    pred, target = np.asarray(pred, dtype=float), np.asarray(target, dtype=float)
    if pred.shape != target.shape or pred.size == 0:
        raise ValueError("Metrics require nonempty arrays of identical shape")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite prediction or reference")
    mask = np.abs(target) >= tolerance
    e = target - pred  # F.1: BSM - FINN; абсолютные/квадратичные метрики не меняются.
    result = {"count": int(target.size), "masked_count": int(mask.sum()),
              "mask_tolerance": tolerance, "MAD": float(np.mean(np.abs(e))),
              "MSE": float(np.mean(e**2))}
    if not mask.any():
        result.update(RMAD=None, RMSE_relative=None, NMAD=None)
    else:
        y, em = target[mask], e[mask]
        result.update(RMAD=float(np.abs(em).sum() / (np.abs(y).sum() + 1e-12)),
                      RMSE_relative=float(np.sqrt(np.sum(em**2) / (np.sum(y**2) + 1e-12))),
                      NMAD=float(np.abs(em).mean() / (np.ptp(y) + 1e-12)))
    return result


def prediction_grid(cfg: BaseConfig) -> tuple:
    ss, kk = np.meshgrid(np.linspace(80, 120, 41), np.linspace(90, 110, 21), indexing="ij")
    m = np.linspace(0.5, 2.0, 301)
    spots = np.concatenate((ss.ravel(), 100 * m))
    strikes = np.concatenate((kk.ravel(), np.full_like(m, 100)))
    times = np.full_like(spots, cfg.surface_tau)
    return ss, kk, spots, strikes, times


def draw_loss_plot(directory: Path, epochs: np.ndarray, curves: dict, title: str) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, values in curves.items():
        ax.semilogy(epochs, np.maximum(values, 1e-16), label=label)
    ax.set(title=title, xlabel="Epoch", ylabel="Mean squared monetary residual")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "training.png", dpi=160)
    plt.close(fig)


def plot_training_history(out: Path, cfg: BaseConfig) -> None:
    h = read_history(out / "history.csv")
    draw_loss_plot(out, h["epoch"], {split: h[f"{split}_loss"] for split in ("train", "val")},
                   "Hedging loss")


def device_dataset(data: dict[str, np.ndarray], cfg: BaseConfig, columns) -> tuple[torch.Tensor, ...]:
    return tuple(torch.as_tensor(data[name].reshape(-1, 1), dtype=torch.float32, device=cfg.device)
                 for name in columns)


def validation(backend, model: FINN, batch: tuple[torch.Tensor, ...], cfg: BaseConfig) -> dict:
    """Delta требует autograd; итог переносится с устройства один раз за проход."""
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=cfg.device)
    count = batch[0].shape[0]
    with torch.enable_grad():
        for start in range(0, count, cfg.batch_size):
            part = tuple(t[start:start + cfg.batch_size] for t in batch)
            value = backend.losses(model, part, cfg, training=False)["loss"]
            total += value.detach().double() * len(part[0])
    return {"loss": total.item() / count}


def train(backend, cfg: BaseConfig, out: Path, tb_dir: Path | bool | None = None) -> FINN:
    started = time.perf_counter()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    model = FINN(weight_init=cfg.weight_init).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
    gamma = cfg.lr_final_ratio ** (1 / max(cfg.epochs - 1, 1))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    val_fixed = backend.fixed_dataset(cfg, "validation", out)
    val_batch = backend.device_dataset(val_fixed, cfg)
    if cfg.train_sampling == "dynamic_contracts":
        pool, batch_seed = backend.make_train_spot_pool(cfg)
        train_data = None
        rng = torch.Generator(device=cfg.device).manual_seed(batch_seed)
        train_expiry_info = None
        train_jump_info = int((pool["jcnt"] > 0).sum().item()) if backend.KIND != "gbm" else 0
    else:
        pool = None
        train_fixed = backend.fixed_dataset(cfg, "train", out)
        train_data = backend.device_dataset(train_fixed, cfg)
        rng = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
        train_expiry_info = int(np.count_nonzero(train_fixed["tau_next"] == 0))
        train_jump_info = int(np.count_nonzero(train_fixed["jump_count"] > 0)) if backend.KIND != "gbm" else 0
    data_summary = {
        **asdict(cfg), "data_seed": cfg.effective_data_seed,
        "train_samples": cfg.train_samples_per_epoch if cfg.train_sampling == "dynamic_contracts" else cfg.train_samples,
        "train_spot_transitions": cfg.train_spot_transitions,
        "train_distribution_subset": cfg.saved_train_samples,
        "validation_samples": cfg.validation_samples,
        "train_expiry_transitions": train_expiry_info,
        "validation_expiry_transitions": int(np.count_nonzero(val_fixed["tau_next"] == 0)),
        "prediction": backend.PREDICTION_PROTOCOL,
    }
    if backend.KIND != "gbm":
        data_summary.update(
            diffusion_sigma=cfg.diffusion_sigma, jump_variance=cfg.jump_variance,
            train_jump_transitions=train_jump_info,
            validation_jump_transitions=int(np.count_nonzero(val_fixed["jump_count"] > 0)),
        )
    write_json(out / "data_summary.json", data_summary)
    best, stale, best_epoch = float("inf"), 0, 0
    saved_subset = cfg.train_sampling == "fixed"
    fields = ["epoch", "learning_rate", "train_loss", "val_loss"]
    param_names = [name for name, _ in model.named_parameters()]
    grad_fields = (
        ["epoch", "learning_rate", "train_loss", "val_loss", "grad_norm_total"]
        + [f"grad_norm_{n}" for n in param_names]
        + [f"weight_norm_{n}" for n in param_names]
    )
    resolved_tb_dir = None if tb_dir is False else (out / "tensorboard" if tb_dir is None else Path(tb_dir))
    writer = None
    if resolved_tb_dir is not None:
        resolved_tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(resolved_tb_dir))

    try:
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream, \
             (out / "grad_stats.csv").open("w", newline="", encoding="utf-8") as grad_stream:
            writer_csv = csv.DictWriter(stream, fieldnames=fields)
            writer_csv.writeheader()
            grad_csv = csv.DictWriter(grad_stream, fieldnames=grad_fields)
            grad_csv.writeheader()
            for epoch in range(1, cfg.epochs + 1):
                model.train()
                lr = optimizer.param_groups[0]["lr"]
                average = torch.zeros((), device=cfg.device)
                for _ in range(cfg.steps_per_epoch):
                    if cfg.train_sampling == "dynamic_contracts":
                        if not saved_subset:
                            batch, first_jumps = backend.sample_dynamic_batch(pool, cfg, rng, return_jump_count=True)
                            subset_expiry, subset_jumps = backend.save_train_distribution_subset(
                                pool, batch, first_jumps, cfg, rng, out
                            )
                            data_summary["train_distribution_subset_expiry"] = subset_expiry
                            data_summary["train_distribution_subset_jumps"] = subset_jumps
                            write_json(out / "data_summary.json", data_summary)
                            saved_subset = True
                        else:
                            batch = backend.sample_dynamic_batch(pool, cfg, rng)
                    else:
                        batch = sample_batch(train_data, cfg.batch_size, rng)
                    optimizer.zero_grad(set_to_none=True)
                    vals = backend.losses(model, batch, cfg, training=True)
                    vals["loss"].backward()
                    optimizer.step()
                    average += vals["loss"].detach()
                train_loss = (average / cfg.steps_per_epoch).item()
                val = validation(backend, model, val_batch, cfg)
                if not math.isfinite(train_loss) or not math.isfinite(val["loss"]):
                    raise FloatingPointError("Non-finite train/validation loss")
                writer_csv.writerow(dict(zip(fields, [epoch, lr, train_loss, val["loss"]])))
                stream.flush()
                grad_row = {
                    "epoch": epoch, "learning_rate": lr,
                    "train_loss": train_loss, "val_loss": val["loss"],
                }
                for name, param in model.named_parameters():
                    for group, values in (("weight", param.detach()), ("grad", param.grad.detach())):
                        norm = values.norm().item()
                        grad_row[f"{group}_norm_{name}"] = norm
                        if writer is not None:
                            writer.add_histogram(f"{group}s/{name}", values.cpu(), epoch)
                            writer.add_scalar(f"{group.title()}Norm/{name}", norm, epoch)
                grad_row["grad_norm_total"] = math.sqrt(sum(
                    grad_row[f"grad_norm_{name}"] ** 2 for name in param_names))
                grad_csv.writerow(grad_row)
                grad_stream.flush()
                if writer is not None:
                    for tag, value in (("Loss/train", train_loss), ("Loss/val", val["loss"]),
                                       ("LR", lr), ("GradNorm/total", grad_row["grad_norm_total"])):
                        writer.add_scalar(tag, value, epoch)
                if val["loss"] < best:
                    best, stale, best_epoch = val["loss"], 0, epoch
                    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                                "epoch": epoch, "validation": val}, out / "best_model.pt")
                else:
                    stale += 1
                if epoch == 1 or epoch % 50 == 0 or epoch == cfg.epochs:
                    print(f"sigma={cfg.sigma:.3f} seed={cfg.seed} "
                          f"epoch={epoch:4d} lr={lr:.2e} train={train_loss:.6g} val={val['loss']:.6g}", flush=True)
                scheduler.step()
                if stale >= cfg.patience:
                    print(f"sigma={cfg.sigma:.3f} seed={cfg.seed}: "
                          f"early stopping at epoch {epoch}", flush=True)
                    break
    finally:
        if writer is not None:
            writer.flush()
            writer.close()
    torch.save({
        "epoch": epoch,
        "weights": {name: param.detach().cpu() for name, param in model.named_parameters()},
        "grads": {name: param.grad.detach().cpu()
                  for name, param in model.named_parameters()},
    }, out / "final_weights_and_grads.pt")
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                "epoch": epoch, "validation": val}, out / "last_model.pt")
    write_json(out / "training_summary.json", {
        "best_epoch": best_epoch, "last_epoch": epoch, "best_validation_loss": best,
        "last_validation_loss": val["loss"], "optimizer_steps": epoch * cfg.steps_per_epoch,
        "elapsed_seconds": time.perf_counter() - started,
        "stop_reason": "patience" if stale >= cfg.patience else "epoch_limit",
    })
    saved = load_checkpoint(out / "best_model.pt", cfg.device, cfg)
    model.load_state_dict(saved["state_dict"])
    return model



def predict(model: FINN, s: np.ndarray, k: np.ndarray, tau: np.ndarray,
            cfg: BaseConfig) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    prices, deltas = [], []
    with torch.enable_grad():
        for start in range(0, len(s), cfg.batch_size):
            values = (s[start:start + cfg.batch_size], k[start:start + cfg.batch_size],
                      tau[start:start + cfg.batch_size])
            st, kt, tt = [torch.as_tensor(v.reshape(-1, 1), dtype=torch.float32,
                                         device=cfg.device) for v in values]
            st = st.detach().requires_grad_(True)
            p = model.price(st, kt, tt)  # Гладкая цена C = K * net(S/K, tau) и Delta = dC/dS.
            delta = torch.autograd.grad(p.sum(), st)[0]
            prices.append(p.detach().cpu().numpy().ravel())
            deltas.append(delta.detach().cpu().numpy().ravel())
    return np.concatenate(prices), np.concatenate(deltas)


def delta_loss(model: FINN, batch: tuple[torch.Tensor, ...], cfg: BaseConfig,
           training: bool) -> dict[str, torch.Tensor]:
    s, sn, k, tau, next_tau = batch
    s = s.detach().requires_grad_(True)
    price = model.price(s, k, tau)
    delta = torch.autograd.grad(price.sum(), s, create_graph=training,
                                retain_graph=training)[0]
    # next_tau=tau-min(dt,tau) сохранён вместе с соответствующей ценой S_next.
    # При tau_next=0 используется выплата; иначе C_next предсказывает сеть.
    with torch.set_grad_enabled(training):
        next_price = model.price(sn, k, next_tau)
    # Algorithm 1 при r=0: денежные C и одна Delta_t на обоих концах шага.
    residual = delta * (sn - s) - (next_price - price)
    return {"loss": residual.square().mean()}  # Только hedging loss, без множителей и штрафов.


def fixed_dataset(backend, cfg, split, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}_samples.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if stored["transition_protocol"].item() != cfg.transition_protocol:
                raise ValueError(f"Dataset transition protocol mismatch: {path}")
            if "gamma" in backend.QUANTITIES and float(stored["hedge_tau"]) != cfg.hedge_tau:
                raise ValueError(f"Dataset hedge_tau mismatch: {path}")
            return {name: stored[name] for name in backend.SAMPLE_COLUMNS}
    data = backend.make_dataset(cfg, split)
    metadata = {"transition_protocol": np.array(cfg.transition_protocol)}
    if "gamma" in backend.QUANTITIES:
        metadata["hedge_tau"] = np.array(cfg.hedge_tau)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **metadata, **data)
    temporary.replace(path)
    return data


def save_train_distribution_subset(backend, pool, batch, jumps, cfg, rng, directory, count=PLOT_TRAIN_SAMPLES):
    """Consume exactly the same first-batch/extra-batch draws as training diagnostics."""
    if len(batch[0]) >= count:
        source = tuple(t[:count] for t in batch)
        jumps = jumps[:count] if jumps is not None else None
    else:
        extra, extra_jumps = backend.sample_dynamic_batch(pool, cfg, rng, size=count-len(batch[0]), return_jump_count=True)
        source = tuple(torch.cat((a, b), dim=0) for a, b in zip(batch, extra))
        if jumps is not None:
            jumps = torch.cat((jumps, extra_jumps), dim=0)
    data = {name: t.detach().cpu().numpy().ravel().astype(np.float64) for name, t in zip(backend.DATA_COLUMNS, source)}
    data.update(h=np.minimum(float(cfg.dt), data["tau"]),
                transition_protocol=np.array(cfg.transition_protocol), train_sampling=np.array(cfg.train_sampling))
    if jumps is not None:
        data["jump_count"] = jumps.detach().cpu().numpy().ravel().astype(np.int64)
    if "gamma" in backend.QUANTITIES:
        data["hedge_tau"] = np.array(cfg.hedge_tau)
    path = directory / "train_samples.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)
    return int(np.count_nonzero(data["tau_next"] == 0)), int(np.count_nonzero(data["jump_count"] > 0)) if jumps is not None else 0
