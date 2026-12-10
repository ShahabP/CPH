#!/usr/bin/env python3
"""Run Neural-Exp on one reverberant WAV file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neural_exp import Config, NeuralExpEstimator
from neural_exp.audio import load_audio, save_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="Reverberant mono WAV")
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--output-dir", default="outputs/run", type=Path)
    parser.add_argument("--filter-length", type=int, default=None)
    parser.add_argument("--rt60", type=float, default=None, help="Optional known estimate for diagnostics; omit for blind estimation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-test-proxy", action="store_true", help="Permit non-SRMR proxy only for smoke tests")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.filter_length is not None:
        cfg.rir.filter_lengths = [args.filter_length]
    cfg.device = args.device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    signal = load_audio(args.input, cfg.audio.sample_rate)
    estimator = NeuralExpEstimator(cfg, device=args.device, allow_test_proxy=args.allow_test_proxy)
    result = estimator.enhance(signal, rt60_estimate=args.rt60)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_audio(args.output_dir / "enhanced.wav", result.enhanced, cfg.audio.sample_rate)
    np.save(args.output_dir / "estimated_rir.npy", result.rir)
    with (args.output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(result.history, handle, indent=2)
    metadata = {
        **result.metadata,
        "input": str(args.input),
        "rt60_estimate_s": result.rt60_estimate,
        "selected_episode": result.selected_episode,
        "selected_iterate": result.selected_iterate,
        "selected_srmr_normalized": result.selected_srmr,
        "rtf": result.real_time_factor,
        "config": {
            "audio": cfg.audio.__dict__,
            "rir": cfg.rir.__dict__,
            "optimization": cfg.optimization.__dict__,
            "policy": cfg.policy.__dict__,
            "reward": cfg.reward.__dict__,
        },
    }
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps({k: metadata[k] for k in ["rt60_estimate_s", "selected_episode", "selected_iterate", "rtf"]}, indent=2))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
