"""Study identity and isolated spawn workers, shared by all three experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import importlib
import multiprocessing as mp
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from finn_common import (checked_training_summary, load_checkpoint, read_json,
                         restore_model, run_directory, write_json)


def environment():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__}


def source_files(backend):
    script = Path(backend.__file__).resolve()
    return [script, *sorted(script.parent.glob("finn_*.py"))]


def execution_settings(backend, workers, worker_threads):
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files(backend)}
    return {"backend": "spawn_seed_workers_v2", "workers": workers,
            "worker_threads": worker_threads,
            "training_script_sha256": sources[Path(backend.__file__).name],
            "source_sha256": sources}


def read_training_plan(backend, directory, workers, worker_threads):
    plan = read_json(directory / "study.json")
    if plan["execution"] != execution_settings(backend, workers, worker_threads):
        raise ValueError("Source or worker settings differ from study.json; prepare a new study")
    if plan["environment"] != environment():
        raise ValueError("Training environment differs from study.json; prepare a new study")
    configurations = [backend.Config(**value) for value in plan["configurations"]]
    destinations = [run_directory(directory, cfg) for cfg in configurations]
    if not configurations or len(set(destinations)) != len(destinations):
        raise ValueError("Study must contain distinct nonempty sigma/seed jobs")
    return configurations


def run_job(module_name, config, directory, worker_threads, evaluate):
    """Import the experiment inside each worker; only plain values cross processes."""
    backend = importlib.import_module(module_name)
    cfg = backend.Config(**config)
    directory = Path(directory)
    folder = run_directory(directory, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(worker_threads)
    if evaluate:
        if backend.completed_report(directory, cfg) is not None:
            return
        summary = read_json(folder / "training_summary.json")
        saved = load_checkpoint(folder / "best_model.pt", cfg.device, cfg)
        model = restore_model(saved, cfg.device)
        report = backend.evaluate(model, cfg, folder)
        report["evaluated_checkpoint"] = {
            "epoch": summary["best_epoch"], "selection": "minimum_validation_loss"}
        write_json(folder / "metrics.json", report)
        write_json(folder / "complete.json", {"config": asdict(cfg)})
    else:
        write_json(folder / "config.json", asdict(cfg))
        write_json(folder / "environment.json", {
            **environment(), "device": cfg.device, "worker_threads": worker_threads})
        tb_dir = directory / "tensorboard" / f"sigma_{cfg.sigma:.3f}_seed_{cfg.seed}"
        backend.train(cfg, folder, tb_dir=tb_dir)


def run_study(backend, directory, workers, worker_threads, evaluate=False):
    directory = Path(directory).resolve()
    configurations = read_training_plan(backend, directory, workers, worker_threads)
    pending = []
    for cfg in configurations:
        if backend.completed_report(directory, cfg) is not None:
            continue
        summary = checked_training_summary(run_directory(directory, cfg), cfg)
        if evaluate and summary is None:
            raise FileNotFoundError(f"Training is incomplete: {run_directory(directory, cfg)}")
        if evaluate or summary is None:
            pending.append(cfg)
    stage, counter, verb = ("evaluation", "evaluated_runs", "Оценено") if evaluate else ("training", "trained_runs", "Обучено")
    status = {"expected_runs": len(configurations), "skipped_runs": len(configurations)-len(pending),
              counter: 0, "workers": workers, "worker_threads": worker_threads,
              "status": "running", "elapsed_seconds": 0.0}
    status_path = directory / f"{stage}_status.json"
    write_json(status_path, status)
    started = time.perf_counter()
    executor, futures = None, []
    module_name = Path(backend.__file__).stem
    jobs = [(module_name, asdict(cfg), str(directory), worker_threads, evaluate) for cfg in pending]
    try:
        if workers == 1:
            results = (run_job(*job) for job in jobs)
        elif jobs:
            executor = ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn"))
            futures = [executor.submit(run_job, *job) for job in jobs]
            results = (future.result() for future in as_completed(futures))
        else:
            results = ()
        for _ in results:
            status[counter] += 1
            print(f"{verb} {status[counter]}/{len(pending)}", flush=True)
        status["status"] = "complete"
    except BaseException as error:
        for future in futures:
            future.cancel()
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        status["elapsed_seconds"] = time.perf_counter() - started
        write_json(status_path, status)
    return status


def _stop_process_group(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def launch(backend, directory, workers, worker_threads, evaluate=False):
    directory = Path(directory).resolve()
    command = [sys.executable, "-u", str(Path(backend.__file__).resolve()),
               "--study", str(directory), "--workers", str(workers),
               "--worker-threads", str(worker_threads)]
    if evaluate:
        command.append("--evaluate")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1,
                               env=env, start_new_session=True)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        _stop_process_group(process)
        raise
    finally:
        process.stdout.close()
    stage = "evaluation" if evaluate else "training"
    return read_json(directory / f"{stage}_status.json")


def main(backend):
    parser = argparse.ArgumentParser(description=f"Train/evaluate FINN {backend.KIND}")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=backend.TRAINING_WORKERS)
    parser.add_argument("--worker-threads", type=int, default=backend.WORKER_THREADS)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    status = run_study(backend, args.study, args.workers, args.worker_threads, args.evaluate)
    print(f"Готово за {status['elapsed_seconds']:.1f} с", flush=True)
