#!/usr/bin/env python3
"""Fast synthetic smoke test. Uses a test-only reward proxy, not SRMR."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neural_exp import Config, NeuralExpEstimator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    cfg.rir.filter_lengths = [4096]
    cfg.optimization.steps_per_episode = 2
    cfg.policy.update_epochs = 1
    rng = np.random.default_rng(7)
    t = np.arange(16_000, dtype=np.float32) / 16_000
    clean = 0.2 * np.sin(2 * np.pi * 170 * t) + 0.1 * np.sin(2 * np.pi * 310 * t)
    rir = np.zeros(4096, dtype=np.float32)
    rir[0] = 1.0
    rir[120] = 0.35
    rir[460] = 0.12
    observed = np.convolve(clean, rir)[:clean.size]
    observed += 0.002 * rng.normal(size=observed.size).astype(np.float32)
    estimator = NeuralExpEstimator(cfg, allow_test_proxy=True)
    result = estimator.enhance(observed, rt60_estimate=0.35)
    assert result.enhanced.shape == observed.shape
    assert result.rir.shape == (4096,)
    assert np.all(np.isfinite(result.enhanced))
    assert abs(np.linalg.norm(result.rir) - 1.0) < 1e-4
    print("Smoke test passed (proxy reward; not a paper result).")


if __name__ == "__main__":
    main()
