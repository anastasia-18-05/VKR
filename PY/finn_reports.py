"""Study preparation and shared notebook reports; no work runs on import."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
from dataclasses import asdict
import numpy as np
import matplotlib.pyplot as plt
import torch
from IPython.display import HTML, display
from finn_common import (BaseConfig, TABLE_MATURITIES, METRICS, read_json, read_history, write_json,
                         write_csv, run_directory, load_checkpoint, restore_model,
                         prediction_grid, draw_loss_plot)
from finn_runner import source_files

def prepare_plan(backend, root, plan, notebook_path):
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    prefix = "gbm_table9" if backend.KIND == "gbm" else f"{backend.KIND}_call"
    directory = root / f"{prefix}_{signature}"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "study.json", plan)
    source = directory / notebook_path.name
    if not source.exists():
        shutil.copy2(notebook_path, source)
    write_json(directory / "training_source.json", {
        "files": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                            "source": p.read_text(encoding="utf-8")} for p in source_files(backend)},
    })
    return directory


def auto_reuse_completed_runs(backend, directory, configurations, root, source_setting="auto"):
    """Reuse only identical code, environment and configurations; leave the source intact."""
    if not source_setting:
        return 0
    target_plan = read_json(directory / "study.json")
    candidates = sorted(root.glob(directory.name.rsplit("_", 1)[0] + "_*"),
                        key=lambda p: p.stat().st_mtime, reverse=True) if source_setting == "auto" else [root / source_setting]
    copied = 0
    for source in candidates:
        if source == directory or not (source / "study.json").is_file():
            continue
        plan = read_json(source / "study.json")
        if ({k: v for k, v in plan.items() if k != "configurations"}
                != {k: v for k, v in target_plan.items() if k != "configurations"}):
            continue
        for cfg in configurations:
            target = run_directory(directory, cfg)
            if target.exists() or asdict(cfg) not in plan["configurations"]:
                continue
            if backend.completed_report(source, cfg) is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(run_directory(source, cfg), target)
            write_json(target / "reused_from.json", {"source_study": source.name})
            tb_name = f"sigma_{cfg.sigma:.3f}_seed_{cfg.seed}"
            if (source / "tensorboard" / tb_name).is_dir():
                shutil.copytree(source / "tensorboard" / tb_name, directory / "tensorboard" / tb_name)
            copied += 1
    return copied


def run_study(backend, configurations, directory, workers, worker_threads):
    if read_json(directory / "study.json")["configurations"] != [asdict(c) for c in configurations]:
        raise ValueError("Configurations differ from study.json")
    backend.launch_training(directory, workers, worker_threads)
    backend.launch_evaluation(directory, workers, worker_threads)


def save_mean_training_history(histories: list, directory: Path, count: int) -> int:
    common_epochs = min(map(len, histories))
    x = np.arange(1, common_epochs + 1)
    columns, curves = [x, np.full(common_epochs, count)], {}
    for split in ("train", "val"):
        losses_by_seed = np.stack([h[f"{split}_loss"][:common_epochs] for h in histories])
        avg, spread = losses_by_seed.mean(axis=0), losses_by_seed.std(axis=0, ddof=1)
        columns.extend((avg, spread))
        curves[f"{split}: mean of {count} seeds"] = avg
    draw_loss_plot(directory, x, curves, f"Hedging loss: common epochs 1–{common_epochs}")
    np.savetxt(directory / "history_mean.csv", np.column_stack(columns), delimiter=",",
               header="epoch,n_seeds,train_loss_mean,train_loss_std,val_loss_mean,val_loss_std",
               comments="", fmt="%.17g")
    return common_epochs


def build_mean_plots(backend, directory: Path, configurations: list[BaseConfig],
                     reference_cfg: BaseConfig, seeds: list[int]) -> Path:
    """Рисунки по сохраненным данным и best_model.pt; обучение не запускается."""
    chosen = sorted((c for c in configurations if math.isclose(
        c.sigma, reference_cfg.surface_sigma, rel_tol=0, abs_tol=1e-12)), key=lambda c: c.seed)
    expected = sorted(seeds)
    if [c.seed for c in chosen] != expected:
        raise ValueError("Missing seeds in the plot selection")
    c0, count = chosen[0], len(chosen)
    folders = [run_directory(directory, c) for c in chosen]
    reports = [backend.completed_report(directory, c) for c in chosen]
    if any(report is None for report in reports):
        raise FileNotFoundError("Не все запуски завершены; усреднение подмножества запрещено")

    ss, kk, spots, strikes, times = prediction_grid(c0)
    truth = np.stack(backend.reference(spots, strikes, times, c0))
    predictions, histories, samples, epochs = [], [], [], []
    jump_shares = []
    sample_count = 5000
    for c, folder, report in zip(chosen, folders, reports):
        stored = load_checkpoint(folder / "best_model.pt", c.device, c)
        if stored["epoch"] != report["evaluated_checkpoint"]["epoch"]:
            raise ValueError(f"Checkpoint не соответствует итоговым метрикам: {folder}")
        model_for_plot = restore_model(stored, c.device)
        predictions.append(np.stack(backend.predict(model_for_plot, spots, strikes, times, c)).astype(np.float64))
        epochs.append(int(stored["epoch"]))
        del model_for_plot, stored
        history = read_history(folder / "history.csv")
        histories.append(history)
        npz_path = folder / "train_samples.npz"
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as data:
                expected_saved = c.saved_train_samples
                if data["transition_protocol"].item() != c.transition_protocol or len(data["s"]) != expected_saved:
                    raise ValueError(f"Несовместимые данные: {folder}")
                if expected_saved == sample_count:
                    s, k, tau = (data[name] for name in ("s", "k", "tau"))
                    jc = data["jump_count"] if "jump_count" in data else None
                else:
                    selected = np.random.default_rng(np.random.SeedSequence(
                        [c.effective_data_seed, 3])).choice(expected_saved, sample_count, replace=False)
                    s, k, tau = (data[name][selected] for name in ("s", "k", "tau"))
                    jc = data["jump_count"][selected] if "jump_count" in data else None
                ratio = k / s if c.sampling == "strike_over_spot" else s / k
                samples.append((s, ratio, tau))
                if jc is not None:
                    jump_shares.append(float(np.mean(jc > 0)))

    predictions = np.stack(predictions)
    mean, std = predictions.mean(axis=0), predictions.std(axis=0, ddof=1)
    errors = truth - mean
    plot_dir = directory / f"sigma_{c0.sigma:.3f}" / "mean_10_seeds"
    plot_dir.mkdir(parents=True, exist_ok=True)

    rows = np.column_stack((spots, strikes, times,
        *(values[i] for i in range(len(backend.QUANTITIES)) for values in (mean, std, truth)),
        *errors, np.full(spots.size, count)))
    header = ",".join(("S", "K", "tau",
        *(f"{q}_{suffix}" for q in backend.QUANTITIES
          for suffix in ("finn_mean", "finn_std", backend.REFERENCE.lower())),
        *(f"{q}_error" for q in backend.QUANTITIES), "n_seeds"))
    for filename, part in (("surface_predictions.csv", slice(0, ss.size)),
                           ("comparison_predictions.csv", slice(ss.size, None))):
        np.savetxt(plot_dir / filename, rows[part], delimiter=",", header=header, comments="", fmt="%.17g")
    per_seed_rows = np.concatenate([np.column_stack((np.full(spots.size, c.seed), spots, strikes,
        times, *predictions[j])) for j, c in enumerate(chosen)])
    np.savetxt(plot_dir / "predictions_by_seed.csv", per_seed_rows, delimiter=",",
               header="seed,S,K,tau," + ",".join(f"{q}_finn" for q in backend.QUANTITIES), comments="", fmt="%.17g")

    backend.draw_prediction_plots(plot_dir, c0, ss, kk, spots, mean, truth, std, count)
    common_epochs = save_mean_training_history(histories, plot_dir, count)

    if len(samples) == count:
        ratio_label = "K/S" if c0.sampling == "strike_over_spot" else "S/K"
        edges = [np.linspace(min(a[0].min() for a in samples), max(a[0].max() for a in samples), 51),
                 np.linspace(c0.m_min, c0.m_max, 51), np.linspace(c0.min_tau, c0.max_tau, 51)]
        titles = ["Stock price S", f"Moneyness {ratio_label}", "Time to maturity (years)"]
        features = ["S", ratio_label, "tau"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        histogram_rows = []
        for j, (ax, bins, title, color) in enumerate(zip(axes, edges, titles, ("#4C9AC7", "#63A65F", "#D95F5F"))):
            counts = np.stack([np.histogram(a[j], bins=bins)[0] for a in samples])
            avg, spread = counts.mean(axis=0), counts.std(axis=0, ddof=1)
            ax.bar(bins[:-1], avg, width=np.diff(bins), align="edge", color=color, edgecolor="#444444", linewidth=0.45)
            ax.set(title=title, xlabel=features[j], ylabel="Mean frequency per seed", xlim=(bins[0], bins[-1]))
            ax.set_axisbelow(True)
            ax.grid(alpha=0.2)
            histogram_rows.extend({"feature": features[j], "left": float(bins[b]), "right": float(bins[b + 1]),
                                   "mean_count": float(avg[b]), "std_count": float(spread[b]), "n_seeds": count}
                                  for b in range(len(avg)))
        j_note = f"; mean jump share = {100.0 * np.mean(jump_shares):.2f}%" if jump_shares else ""
        fig.suptitle(f"{backend.KIND}: mean of {count} seeds; {sample_count} train examples/seed{j_note}")
        fig.tight_layout()
        fig.savefig(plot_dir / "training_distribution.png", dpi=160)
        plt.close(fig)
        write_csv(plot_dir / "training_distribution_mean.csv", histogram_rows)

    metadata = {"config": asdict(c0), "sigma": c0.sigma, "tau": c0.surface_tau,
                "seeds": expected, "n_seeds": count,
                "checkpoint_epochs": dict(zip(map(str, expected), epochs)),
                "selection": "minimum_validation_loss per seed", "common_history_epochs": common_epochs,
                "aggregation": "pointwise mean; sample std ddof=1",
                "sign": f"{backend.REFERENCE} - mean FINN", "points": int(ss.size)}
    write_json(plot_dir / "mean_figures.json", metadata)
    error_report = dict(metadata)
    for j, label in enumerate(backend.QUANTITIES):
        values = errors[j, :ss.size]
        low, high = int(np.argmin(values)), int(np.argmax(values))
        error_report[label] = {"min": float(values[low]), "max": float(values[high]),
            "max_abs": float(np.max(np.abs(values))),
            "min_at": {"S": float(ss.ravel()[low]), "K": float(kk.ravel()[low])},
            "max_at": {"S": float(ss.ravel()[high]), "K": float(kk.ravel()[high])}}
    write_json(plot_dir / "surface_errors.json", error_report)
    return plot_dir


def plot_weights_and_grads_summary(stats_dir, save_path, ref_cfg):
    rows = read_history(stats_dir / "grad_stats.csv")
    snapshot = torch.load(stats_dir / "final_weights_and_grads.pt", map_location="cpu", weights_only=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2))
    for col, group in enumerate(("grad", "weight")):
        for name in snapshot["weights"]:
            axes[0, col].plot(rows["epoch"], rows[f"{group}_norm_{name}"], label=name)
            if name.endswith(".weight"):
                values = snapshot[f"{group}s"][name].numpy().ravel()
                axes[1, col].hist(values, bins=30, alpha=0.55, density=True, label=name)
        axes[0, col].set(title=f"{group.title()} norms", xlabel="Epoch", ylabel="L2 norm")
        axes[1, col].set(title=f"{group.title()} distribution (epoch {snapshot['epoch']})", xlabel="Value", ylabel="Density")
    axes[0, 0].plot(rows["epoch"], rows["grad_norm_total"], "--", color="black", label="total")
    axes[0, 0].set_yscale("log")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"FINN: σ={ref_cfg.sigma:.3f}, seed={ref_cfg.seed}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def collect_run_metrics(backend, directory: Path, configurations: list[BaseConfig],
                        require_complete: bool = False) -> tuple[list[dict], list[tuple]]:
    """Метрики выбранных best checkpoint, без подстановки другой серии."""
    records, completed = [], []
    for cfg in configurations:
        report = backend.completed_report(directory, cfg)
        if report is None:
            if require_complete:
                raise FileNotFoundError(f"Обучение или оценка не завершены: {run_directory(directory, cfg)}")
            continue
        completed.append((cfg.sigma, cfg.seed))
        for row in report["by_maturity"]:
            records.append({"sigma": cfg.sigma, **({"hedge_tau": cfg.hedge_tau} if "gamma" in backend.QUANTITIES else {}), "tau": row["tau"], "seed": cfg.seed,
                            "data_seed": cfg.effective_data_seed,
                            "checkpoint_epoch": report["evaluated_checkpoint"]["epoch"],
                            "quantity": row["quantity"], "count": row["count"],
                            "masked_count": row["masked_count"], "mask_tolerance": row["mask_tolerance"],
                            **{key: row[key] for key in METRICS}})
    return records, completed


def build_overall_summary(backend, directory: Path, configurations: list[BaseConfig]) -> list[dict]:
    records, _ = collect_run_metrics(backend, directory, configurations, require_complete=True)
    rows = []
    for quantity, label in ((q, "Цена" if q == "price" else q.title()) for q in backend.QUANTITIES):
        sel = [r for r in records if r["quantity"] == quantity]
        for metric, name, scale, digits in SUMMARY_METRICS:
            vals = np.array([r[metric] for r in sel], dtype=float) * scale
            rows.append({
                "quantity": label,
                "metric": name,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "digits": digits,
            })
    return rows


def display_overall_summary(backend, rows: list[dict], configurations: list[BaseConfig]) -> None:
    n_sigma = len({c.sigma for c in configurations})
    n_total = len(configurations) * len(TABLE_MATURITIES)
    c0 = configurations[0]
    body = []
    for row in rows:
        d = row["digits"]
        val_str = f"{row['mean']:.{d}f} ± {row['std']:.{d}f}".replace(".", ",")
        body.append(
            f"<tr><td>{row['quantity']}</td><td>{row['metric']}</td>"
            f"<td style='text-align:right'><b>{val_str}</b></td></tr>"
        )
    display(HTML(
        f"<p><b>Сводка метрик FINN {backend.KIND} (max_tau = {c0.max_tau:g})</b><br>"
        f"Среднее ± общий (pooled, ddof=1) std по {n_total} оценкам "
        f"({len(configurations)} запусков = {n_sigma} σ × {len(configurations) // max(n_sigma, 1)} seed, "
        f"{len(TABLE_MATURITIES)} сроков).</p>"
        "<table><thead><tr><th>Величина</th><th>Метрика</th><th>FINN (mean ± std)</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table>"
    ))


def export_study_tables(backend, directory: Path, configurations: list[BaseConfig]) -> tuple[dict, list[dict], list[dict]]:
    records, completed = collect_run_metrics(backend, directory, configurations, require_complete=True)
    write_csv(directory / "metrics_runs.csv", records)
    numeric, formatted, main_table, summaries, full_pretty = [], [], [], [], []
    for sigma in sorted({c.sigma for c in configurations}):
        expected_runs = sum(c.sigma == sigma for c in configurations)
        for tau in TABLE_MATURITIES:
            selection = [r for r in records if r["sigma"] == sigma and r["tau"] == tau]
            if not selection:
                continue
            n_runs = len({r["seed"] for r in selection})
            row = {"sigma": sigma, "tau": tau, "n_runs": n_runs, "expected_runs": expected_runs}
            pretty = {"sigma": sigma, "tau": tau}
            main_pretty = {"sigma": sigma, "tau": tau}
            combined_row = {"sigma": sigma, "tau": tau}
            for quantity, label in ((q, "Call" if q == "price" else q.title()) for q in backend.QUANTITIES):
                summary = {"sigma": sigma, "tau": tau, "quantity": quantity,
                           "n_runs": n_runs, "expected_runs": expected_runs}
                for metric in METRICS:
                    values = [r[metric] for r in selection if r["quantity"] == quantity]
                    mean = float(np.mean(values))
                    std = float(np.std(values, ddof=1)) if n_runs > 1 else None
                    summary[f"{metric}_mean"] = mean
                    summary[f"{metric}_std"] = std
                    fmt_d = 5 if (quantity == "gamma" and metric in ("MAD", "MSE")) else 3
                    value = f"{mean:.{fmt_d}f} ({std:.{fmt_d}f})" if std is not None else f"{mean:.{fmt_d}f} (n/a)"
                    combined_row[f"{label}_{metric}"] = value
                    if metric in ("NMAD", "MSE"):
                        row[f"{label}_{metric}_mean"] = mean
                        row[f"{label}_{metric}_std"] = std
                        pretty[f"{label}_{metric}"] = value
                    elif metric in ("RMAD", "RMSE_relative"):
                        main_pretty[f"{label}_{metric}"] = value
                    else:
                        row[f"{label}_{metric}_mean"] = mean
                        row[f"{label}_{metric}_std"] = std
                summaries.append(summary)
            main_pretty.update(n_runs=n_runs, expected_runs=expected_runs)
            main_table.append(main_pretty)
            pretty.update(n_runs=n_runs, expected_runs=expected_runs)
            numeric.append(row)
            formatted.append(pretty)
            full_pretty.append(combined_row)
    complete = True
    suffix = ""
    write_csv(directory / f"metrics_summary{suffix}.csv", summaries)
    write_csv(directory / f"table1{suffix}.csv", main_table)
    write_csv(directory / f"table9_summary{suffix}.csv", numeric)
    write_csv(directory / f"table9{suffix}.csv", formatted)
    status = {"completed_runs": len(completed), "expected_runs": len(configurations),
              "complete": complete, "table": f"table9{suffix}.csv",
              "numeric_table": f"table9_summary{suffix}.csv",
              "all_metrics_summary": f"metrics_summary{suffix}.csv",
              "main_table": f"table1{suffix}.csv"}
    write_json(directory / "study_status.json", status)
    return status, records, full_pretty


SUMMARY_METRICS = (("RMAD", "RMAD, %", 100, 2), ("RMSE_relative", "RMSE, %", 100, 2),
                   ("NMAD", "NMAD, %", 100, 3), ("MAD", "MAD", 1, 5), ("MSE", "MSE", 1, 6))


def display_table(headers, rows, title):
    from html import escape
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    display(HTML(f"<h4>{escape(title)}</h4><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))


def display_study_tables(backend, rows):
    for q in backend.QUANTITIES:
        label = "Call" if q == "price" else q.title()
        display_table(["σ", "τ", *METRICS],
                      [[f"{r['sigma']:.3f}", f"{r['tau']:.2f}", *(r[f"{label}_{m}"] for m in METRICS)] for r in rows],
                      f"{label}: среднее (std) по seed")


def display_per_seed_tables(backend, records, configurations):
    quantities, metrics = backend.QUANTITIES, METRICS
    headers = [f"{q.title()} {m}" for q in quantities for m in metrics]
    def means(rows):
        return [f"{np.mean([r[m] for r in rows if r['quantity'] == q]):.6g}" for q in quantities for m in metrics]
    seeds = sorted({r["seed"] for r in records})
    display_table(["seed", *headers], [[seed, *means([r for r in records if r["seed"] == seed])] for seed in seeds],
                  "Средние метрики каждого seed")
    for seed in seeds:
        selected = [r for r in records if r["seed"] == seed]
        indexed = {(r["sigma"], r["tau"], r["quantity"]): r for r in selected}
        rows = [[f"{sigma:.3f}", f"{tau:.2f}",
                 *(f"{indexed[sigma, tau, q][m]:.6g}" for q in quantities for m in metrics)]
                for sigma, tau in sorted({(r["sigma"], r["tau"]) for r in selected})]
        rows.append(["Среднее", "", *means(selected)])
        display_table(["σ", "τ", *headers], rows, f"Seed {seed}: best checkpoint")


def plot_error_vs_maturity_and_volatility(backend, directory, configurations):
    records, _ = collect_run_metrics(backend, directory, configurations, require_complete=True)
    sigmas = sorted({c.sigma for c in configurations})
    taus = sorted({r["tau"] for r in records})
    panels = [(q, m, scale) for q in backend.QUANTITIES for m, scale in (("RMAD", 100), ("MAD", 1), ("MSE", 1))]
    saved = []
    # Same plot construction with either tau or sigma on the horizontal axis.
    for axis, xvalues, curves, filename in (
        ("tau", taus, sigmas, "error_by_maturity.png"),
        ("sigma", sigmas, [t for t in (0.24, 0.36, 0.48) if t in taus], "error_by_volatility.png"),
    ):
        fig, axes = plt.subplots(len(backend.QUANTITIES), 3, figsize=(15.5, 3.8 * len(backend.QUANTITIES)))
        for ax, (q, metric, scale) in zip(axes.flat, panels):
            for curve in curves:
                means, stds = [], []
                for x in xvalues:
                    sigma, tau = (curve, x) if axis == "tau" else (x, curve)
                    values = [r[metric] * scale for r in records if r["sigma"] == sigma and r["tau"] == tau and r["quantity"] == q]
                    means.append(np.mean(values))
                    stds.append(np.std(values, ddof=1) if len(values) > 1 else 0)
                mean, std = np.array(means), np.array(stds)
                line, = ax.plot(xvalues, mean, "-o", label=f"{'σ' if axis == 'tau' else 'τ'}={curve:g}")
                ax.fill_between(xvalues, mean - std, mean + std, color=line.get_color(), alpha=0.14)
            ax.set(title=f"{q.title()} {metric}" + (" (%)" if scale == 100 else ""), xlabel=axis, xticks=xvalues)
            ax.grid(alpha=0.25)
        axes[0, 0].legend()
        fig.suptitle(f"{backend.KIND}: среднее ± std по seed")
        fig.tight_layout()
        path = directory / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        saved.append(path)

    times = np.linspace(0.04, configurations[0].max_tau, 120)
    strikes = np.full_like(times, 100)
    spots = [np.full_like(times, 110 if q == "delta" else 100) for q in backend.QUANTITIES]
    fig, axes = plt.subplots(2, len(spots), figsize=(5.5 * len(spots), 8.2))
    for sigma in sigmas:
        configs = sorted((c for c in configurations if c.sigma == sigma), key=lambda c: c.seed)
        truths = [backend.reference(s, strikes, times, configs[0])[i] for i, s in enumerate(spots)]
        errors = []
        for cfg in configs:
            model = restore_model(load_checkpoint(run_directory(directory, cfg) / "best_model.pt", cfg.device, cfg), cfg.device)
            errors.append([truths[i] - backend.predict(model, s, strikes, times, cfg)[i] for i, s in enumerate(spots)])
            del model
        errors = np.stack(errors)
        for i, q in enumerate(backend.QUANTITIES):
            mean = errors[:, i].mean(axis=0)
            std = errors[:, i].std(axis=0, ddof=1) if len(configs) > 1 else np.zeros_like(mean)
            for row, mask in ((0, slice(None)), (1, (times >= 0.20) & (times <= 0.52))):
                ax = axes[row, i]
                line, = ax.plot(times[mask], mean[mask], label=f"σ={sigma:g}")
                ax.fill_between(times[mask], (mean-std)[mask], (mean+std)[mask], color=line.get_color(), alpha=0.14)
    for i, q in enumerate(backend.QUANTITIES):
        axes[0, i].axvspan(0.24, 0.48, color="grey", alpha=0.12)
        axes[1, i].set_xlim(0.24, 0.48)
        for ax in axes[:, i]:
            ax.axhline(0, color="grey", linestyle=":")
            ax.set(title=f"{q.title()}, S/K={1.1 if q == 'delta' else 1.0}", xlabel="τ", ylabel=f"{backend.REFERENCE} − FINN")
            ax.grid(alpha=0.25)
            ax.legend()
    fig.tight_layout()
    path = directory / "pointwise_error_by_tau_sigma.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [*saved, path]


def cleanup_temporary_files(directory, configurations):
    cleaned = 0
    for cfg in configurations:
        for name in ("train_samples.npz", "validation_samples.npz", "last_model.pt"):
            path = run_directory(directory, cfg) / name
            if path.exists():
                path.unlink()
                cleaned += 1
    return cleaned
