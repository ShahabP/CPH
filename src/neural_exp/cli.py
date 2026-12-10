"""Package command-line entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .audio import load_audio, save_audio
from .optimizer import NeuralExpEstimator


def main():
    parser = argparse.ArgumentParser(prog="neural-exp")
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--output", default="outputs/enhanced.wav", type=Path)
    parser.add_argument("--filter-length", type=int, default=None)
    parser.add_argument("--rt60", type=float, default=None)
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    if args.filter_length:
        cfg.rir.filter_lengths = [args.filter_length]
    signal = load_audio(args.input, cfg.audio.sample_rate)
    estimator = NeuralExpEstimator(cfg, device=cfg.device)
    result = estimator.enhance(signal, rt60_estimate=args.rt60)
    save_audio(args.output, result.enhanced, cfg.audio.sample_rate)
    print(f"Wrote {args.output}; RTF={result.real_time_factor:.3f}")
