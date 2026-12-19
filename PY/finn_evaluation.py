"""Checkpoint evaluation and plots for any FINN experiment."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from finn_common import (BaseConfig, TABLE_MATURITIES, METRICS, read_json, write_json, write_csv,
                         run_directory, paper_metrics, prediction_grid, plot_training_history)

def completed_report(backend, directory: Path, cfg: BaseConfig) -> dict | None:
    folder = run_directory(directory, cfg)
    required = ("complete.json", "metrics.json", "best_model.pt", "training_summary.json")
    if not all((folder / name).is_file() for name in required):
        return None
    marker = read_json(folder / "complete.json")
    if marker["config"] != asdict(cfg):
        raise ValueError(f"Configuration mismatch: {folder}")
    report = read_json(folder / "metrics.json")
    rows = report["by_maturity"]
    expected = {(t, q) for t in TABLE_MATURITIES if t <= cfg.max_tau + 1e-9 for q in backend.QUANTITIES}
    if len(rows) != len(expected) or {(r["tau"], r["quantity"]) for r in rows} != expected:
        raise ValueError(f"Incomplete maturity metrics: {folder}")
    if report["evaluation"]["seed"] != cfg.seed or report["evaluation"]["sigma"] != cfg.sigma:
        raise ValueError(f"Evaluation metadata mismatch: {folder}")
    for row in rows:
        if row["count"] != cfg.test_samples:
            raise ValueError(f"Incorrect number of test contracts: {folder}")
        if any(key not in row for key in METRICS):
            return None
        for key in METRICS:
            if row[key] is None or not math.isfinite(row[key]):
                raise ValueError(f"Missing or non-finite {key}: {folder}")
    return report


def draw_prediction_plots(backend, directory: Path, cfg: BaseConfig, ss: np.ndarray, kk: np.ndarray,
                          spots: np.ndarray, predictions: np.ndarray, truth: np.ndarray,
                          std: np.ndarray | None = None, count: int = 1) -> None:
    """Поверхности Price, Delta, Gamma и их ошибки ({reference_label} - FINN) + сечения по S/K."""
    label = "FINN" if count == 1 else f"FINN mean ({count} seeds)"
    n = len(backend.QUANTITIES)
    reference_label = backend.REFERENCE
    errors = truth - predictions
    fig = plt.figure(figsize=(6 * n, 10))
    zlabels = ("C", "Δ", "Γ")
    for i, quantity in enumerate(q.title() for q in backend.QUANTITIES):
        ax = fig.add_subplot(2, n, i + 1, projection="3d")
        for values, color, legend in ((predictions, "red", label), (truth, "green", reference_label)):
            ax.plot_wireframe(ss, kk, values[i, :ss.size].reshape(ss.shape), color=color,
                              rstride=1, cstride=1, linewidth=0.5, label=legend)
        ax.set(zlabel=zlabels[i], title=quantity)
        ax.set_xlabel("S", fontweight="bold")
        ax.set_ylabel("K", fontweight="bold")
        ax.view_init(elev=30, azim=-135)
        ax.legend(loc="upper right", fontsize=8)
        ax = fig.add_subplot(2, n, i + n + 1, projection="3d")
        ax.plot_surface(ss, kk, errors[i, :ss.size].reshape(ss.shape), cmap="coolwarm")
        ax.set(title=f"{quantity} error ({reference_label} - FINN)")
        ax.zaxis.set_rotate_label(False)
        ax.set_zlabel(f"{reference_label} - FINN", rotation=90)
        ax.set_xlabel("S", fontweight="bold")
        ax.set_ylabel("K", fontweight="bold")
        ax.view_init(elev=30, azim=-135)
    fig.suptitle(f"{label}; {backend.KIND}, sigma={cfg.sigma}, tau={cfg.surface_tau}")
    fig.tight_layout()
    fig.savefig(directory / "surfaces.png", dpi=160)
    plt.close(fig)

    m = spots[ss.size:] / 100
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.7 * n))
    for i, quantity in enumerate(q.title() for q in backend.QUANTITIES):
        estimate, reference = predictions[i, ss.size:], truth[i, ss.size:]
        axes[i, 0].plot(m, estimate, color="red", label=label)
        if std is not None:
            spread = std[i, ss.size:]
            axes[i, 0].fill_between(m, estimate - spread, estimate + spread, color="red", alpha=0.12,
                                    label="±1 std across seeds")
        axes[i, 0].plot(m, reference, "--", color="green", label=reference_label)
        axes[i, 0].set_title(quantity)
        axes[i, 1].plot(m, reference - estimate, label=f"{reference_label} - FINN")
        axes[i, 1].set(title=f"{quantity.split(',')[0]} error", ylabel=f"{reference_label} - FINN")
    for ax in axes.flat:
        ax.set_xlabel("S/K")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"{backend.KIND}, sigma={cfg.sigma}, tau={cfg.surface_tau}")
    fig.tight_layout()
    fig.savefig(directory / "comparison.png", dpi=160)
    plt.close(fig)


def evaluate(backend, model, cfg, out):
    s, k, path_count = backend.test_contracts(cfg)
    np.savetxt(out / "test_contracts.csv", np.column_stack((s, k)), delimiter=",",
               header="S,K", comments="", fmt="%.17g")
    metadata = {
        "sigma": cfg.sigma, "seed": cfg.seed, "data_seed": cfg.effective_data_seed,
        "test_points": cfg.test_samples, "test_paths": path_count,
        "strike_range": [cfg.test_strike_min, cfg.test_strike_max],
        "spot_range": [cfg.test_spot_min, cfg.test_spot_max],
        "realized_spot_range": [float(s.min()), float(s.max())],
        "test_sampling": cfg.test_sampling, "prediction_protocol": backend.PREDICTION_PROTOCOL,
        "metric_source": "arXiv:2412.12213v2, Appendix F.1",
    }
    if backend.KIND != "gbm":
        metadata.update(diffusion_sigma=cfg.diffusion_sigma, jump_intensity=cfg.jump_intensity,
                        jump_log_mean=cfg.jump_log_mean, jump_log_std=cfg.jump_log_std)
    hedge = {"hedge_tau": cfg.hedge_tau} if "gamma" in backend.QUANTITIES else {}
    rows = []
    for t in TABLE_MATURITIES:
        if t > cfg.max_tau + 1e-9:
            continue
        times = np.full_like(s, t)
        estimates = backend.predict(model, s, k, times, cfg)
        reference = backend.reference(s, k, times, cfg)
        for quantity, estimate, truth in zip(backend.QUANTITIES, estimates, reference):
            rows.append({"sigma": cfg.sigma, **hedge, "tau": t, "quantity": quantity,
                         **paper_metrics(estimate, truth, getattr(cfg, f"{quantity}_mask"))})
    report = {"evaluation": {**metadata, **hedge}, "by_maturity": rows}
    write_csv(out / "metrics_by_maturity.csv", rows)
    write_json(out / "metrics.json", report)
    if math.isclose(cfg.sigma, cfg.surface_sigma, rel_tol=0, abs_tol=1e-12):
        ss, kk, spots, strikes, times = prediction_grid(cfg)
        draw_prediction_plots(backend, out, cfg, ss, kk, spots,
                              np.stack(backend.predict(model, spots, strikes, times, cfg)),
                              np.stack(backend.reference(spots, strikes, times, cfg)))
        plot_training_history(out, cfg)
    return report
