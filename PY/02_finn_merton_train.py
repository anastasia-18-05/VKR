"""FINN Merton delta experiment; importing this module never starts training."""
from __future__ import annotations

import sys

import finn_common as common
import finn_runner as runner
import finn_evaluation as evaluation
from finn_common import FINN, VOLATILITY_LEVELS, RUN_SEEDS, WORKER_THREADS, PLOT_TRAIN_SAMPLES
from finn_common import predict, delta_loss as losses
import torch

from finn_merton import MertonConfig, test_contracts
from finn_merton import merton_price_delta, make_dataset, make_train_spot_pool, sample_transition

KIND = "merton"
REFERENCE = "Merton"
QUANTITIES = ('price', 'delta')
TRAINING_WORKERS = 10
PREDICTION_PROTOCOL = "Network price C = K * net(S/K, tau); Delta = dC/dS via autograd"

Config = MertonConfig

DATA_COLUMNS = ('s', 's_next', 'k', 'tau', 'tau_next')
SAMPLE_COLUMNS = (*DATA_COLUMNS, "h", "path_id", "step", "jump_count")


def sample_dynamic_batch(pool, cfg, rng, size=None, return_jump_count=False):
    values, counts, _, _ = sample_transition(pool, cfg, rng, size)
    batch = tuple(v.to(torch.float32).unsqueeze(1) for v in values)
    return (batch, counts) if return_jump_count else batch


def reference(s, k, tau, cfg):
    return merton_price_delta(s, k, tau, cfg)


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
