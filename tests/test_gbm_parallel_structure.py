"""AST and mocked process/file checks only; never import torch/numpy or run models."""
import __future__
import ast
import builtins
from concurrent.futures import Future, as_completed
from dataclasses import asdict, dataclass
import hashlib
import importlib
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import symtable
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch
import os

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "PY"
SCRIPTS = sorted(PY.glob("0[123]_finn*_train.py"))
NOTEBOOKS = sorted((ROOT / "ipynb").glob("0[123]_finn*.ipynb"))


def definitions(path, names):
    return [n for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]


def controls():
    c = types.ModuleType("finn_controls_test")
    sys.modules[c.__name__] = c
    c.__dict__.update(Path=Path, asdict=asdict, dataclass=dataclass, hashlib=hashlib,
                      json=json, math=math, platform=platform, sys=sys, time=time, shutil=shutil,
                      mp=mp, os=os, signal=signal, subprocess=subprocess, importlib=importlib,
                      as_completed=as_completed, ProcessPoolExecutor=Mock(), print=Mock(),
                      torch=types.SimpleNamespace(__version__="stub", set_num_threads=Mock()),
                      np=types.SimpleNamespace(__version__="stub"))
    nodes = definitions(PY / "finn_common.py", {"BaseConfig", "read_json", "write_json", "run_directory"})
    nodes += [n for n in ast.parse((PY / "finn_runner.py").read_text()).body if isinstance(n, ast.FunctionDef)]
    nodes += definitions(PY / "finn_reports.py", {"prepare_plan", "auto_reuse_completed_runs"})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "control code", "exec",
                 flags=__future__.annotations.compiler_flag), c.__dict__)
    c.checked_training_summary = Mock(return_value=None)
    c.backend = types.SimpleNamespace(__file__=str(SCRIPTS[0]), Config=c.BaseConfig, KIND="gbm",
                                      TRAINING_WORKERS=10, WORKER_THREADS=1,
                                      completed_report=Mock(return_value=None))
    return c


class ParallelStructureTests(unittest.TestCase):
    def setUp(self):
        self.c = controls()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def plan(self, workers=2):
        c = self.c
        configs = [c.BaseConfig(seed=seed, data_seed=seed, device="cuda") for seed in (42, 43, 44)]
        c.write_json(self.root / "study.json", {
            "configurations": [asdict(cfg) for cfg in configs],
            "execution": c.execution_settings(c.backend, workers, 1), "environment": c.environment(),
        })
        return configs

    def test_training_queue_skips_finished_jobs_and_uses_spawn(self):
        c = self.c
        self.plan()
        c.checked_training_summary.side_effect = lambda path, cfg: {} if cfg.seed == 42 else None
        executor = c.ProcessPoolExecutor.return_value
        submitted = []
        def submit(*args):
            submitted.append(args)
            result = Future()
            result.set_result(None)
            return result
        executor.submit.side_effect = submit
        status = c.run_study(c.backend, self.root, 2, 1)
        self.assertEqual([x[2]["seed"] for x in submitted], [43, 44])
        self.assertEqual(c.ProcessPoolExecutor.call_args.kwargs["mp_context"].get_start_method(), "spawn")
        self.assertEqual((status["trained_runs"], status["skipped_runs"], status["status"]), (2, 1, "complete"))
        self.assertEqual(c.read_json(self.root / "training_status.json"), status)
        self.assertFalse((self.root / "complete.json").exists())

    def test_worker_failure_is_recorded_and_propagated(self):
        c = self.c
        self.plan()
        future = Future()
        future.set_exception(RuntimeError("worker failed"))
        c.ProcessPoolExecutor.return_value.submit.return_value = future
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            c.run_study(c.backend, self.root, 2, 1)
        self.assertEqual(c.read_json(self.root / "training_status.json")["status"], "failed")
        c.ProcessPoolExecutor.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_completed_cleaned_runs_do_not_require_deleted_datasets(self):
        c = self.c
        self.plan()
        c.backend.completed_report.return_value = {"complete": True}
        for evaluate in (False, True):
            status = c.run_study(c.backend, self.root, 2, 1, evaluate)
            self.assertEqual(status["skipped_runs"], 3)
        c.checked_training_summary.assert_not_called()
        c.ProcessPoolExecutor.assert_not_called()

    def test_evaluation_requires_training_and_supports_single_worker(self):
        c = self.c
        self.plan(workers=1)
        with self.assertRaises(FileNotFoundError):
            c.run_study(c.backend, self.root, 1, 1, evaluate=True)
        c.checked_training_summary.return_value = {"best_epoch": 2}
        with patch.object(c, "run_job") as job:
            status = c.run_study(c.backend, self.root, 1, 1, evaluate=True)
        self.assertEqual(status["evaluated_runs"], 3)
        self.assertEqual(job.call_count, 3)
        self.assertTrue(all(call.args[-1] for call in job.call_args_list))
        c.ProcessPoolExecutor.assert_not_called()

    def test_shared_source_change_invalidates_study_identity(self):
        c = self.c
        script = self.root / "01_finn_gbm_train.py"
        helper = self.root / "finn_common.py"
        script.write_text("# entry point")
        helper.write_text("# shared source")
        backend = types.SimpleNamespace(__file__=str(script))
        old = c.execution_settings(backend, 2, 1)
        helper.write_text("# changed shared source")
        new = c.execution_settings(backend, 2, 1)
        self.assertEqual(old["training_script_sha256"], new["training_script_sha256"])
        self.assertNotEqual(old, new)

    def test_source_snapshot_contains_all_dependencies(self):
        c = self.c
        notebook = self.root / "notebook.ipynb"
        notebook.write_text('{"cells": []}')
        plan = {"execution": c.execution_settings(c.backend, 2, 1)}
        directory = c.prepare_plan(c.backend, self.root, plan, notebook)
        snapshot = c.read_json(directory / "training_source.json")["files"]
        self.assertIn("finn_common.py", snapshot)
        for name, info in snapshot.items():
            self.assertEqual(hashlib.sha256(info["source"].encode()).hexdigest(), info["sha256"])
            self.assertEqual(info["sha256"], plan["execution"]["source_sha256"][name])

    def test_launcher_uses_kernel_python_and_terminates_on_interrupt(self):
        c = self.c
        for evaluate in (False, True):
            stage = "evaluation" if evaluate else "training"
            c.write_json(self.root / f"{stage}_status.json", {"status": "complete"})
            with patch.object(subprocess, "Popen") as popen, patch.object(c, "_stop_process_group") as stop:
                process = popen.return_value
                process.stdout = io.StringIO("progress\n")
                process.wait.return_value = 0
                self.assertEqual(c.launch(c.backend, self.root, 2, 1, evaluate)["status"], "complete")
                command = popen.call_args.args[0]
                self.assertEqual(command[:3], [sys.executable, "-u", str(SCRIPTS[0])])
                self.assertEqual("--evaluate" in command, evaluate)
                self.assertTrue(process.stdout.closed)
                stop.assert_not_called()
                process.stdout = io.StringIO("")
                process.wait.side_effect = KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    c.launch(c.backend, self.root, 2, 1, evaluate)
                stop.assert_called_once_with(process)

    def test_syntax_and_name_resolution_without_importing_model_libraries(self):
        sources = {p.name: p.read_text() for p in PY.glob("*.py")}
        for p in NOTEBOOKS:
            nb = json.loads(p.read_text())
            sources[p.name] = "\n".join(line for cell in nb["cells"] if cell["cell_type"] == "code"
                                       for line in "".join(cell["source"]).splitlines() if not line.startswith("%"))
        for name, source in sources.items():
            with self.subTest(file=name):
                compile(source, name, "exec")
                table = symtable.symtable(source, name, "exec")
                defined = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
                defined |= set(dir(builtins)) | {"__file__", "__name__"}
                def check(scope):
                    for symbol in scope.get_symbols():
                        if symbol.is_global() and symbol.is_referenced():
                            self.assertIn(symbol.get_name(), defined, f"{name}: {scope.get_name()}")
                    for child in scope.get_children():
                        check(child)
                check(table)

    def test_shared_imports_and_backend_interfaces_resolve(self):
        exports = {}
        for path in PY.glob("*.py"):
            table = symtable.symtable(path.read_text(), str(path), "exec")
            exports[path.stem] = {s.get_name() for s in table.get_symbols()
                                  if s.is_assigned() or s.is_imported() or s.is_namespace()}
        for path in PY.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module in exports:
                    for alias in node.names:
                        self.assertIn(alias.name, exports[node.module], f"{path.name}: {node.module}")
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "backend":
                    for script in SCRIPTS:
                        self.assertIn(node.attr, exports[script.stem] | {"__file__"}, f"{path.name}: {script.name}")

    def test_best_checkpoint_and_gamma_gradient_remain_automatic(self):
        train = definitions(PY / "finn_common.py", {"train"})[0]
        branch = next(n for n in ast.walk(train) if isinstance(n, ast.If) and ast.unparse(n.test) == "val['loss'] < best")
        self.assertIn("'best_model.pt'", ast.unparse(branch))
        self.assertIn("load_checkpoint(out / 'best_model.pt'", ast.unparse(train))
        gamma_loss = ast.unparse(definitions(SCRIPTS[2], {"losses"})[0])
        self.assertIn("create_graph=training", gamma_loss)
        reports = ast.parse((PY / "finn_reports.py").read_text())
        calls = [n for n in ast.walk(reports) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertFalse(any(n.func.attr == "train" for n in calls), "Reports must not train diagnostic models")


if __name__ == "__main__":
    unittest.main()
