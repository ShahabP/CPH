#!/usr/bin/env python3
"""Run an explicit TIMIT x room x filter-length benchmark grid.

The full manuscript-scale grid can be very expensive. Use the --max-* switches
for smoke tests; remove them for a complete run after validating resources.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from neural_exp import Config, NeuralExpEstimator
from neural_exp.audio import load_audio
from neural_exp.dataset import load_manifest
from neural_exp.metrics import (
    compute_evaluation_metrics,
    intrusive_speech_metrics,
    output_only_effective_drr,
)
from neural_exp.baselines import (
    decision_directed_wiener,
    spectral_subtraction,
    wpe_dereverberation,
)
from neural_exp.rir import truncate_with_half_hann
from neural_exp.simulation import simulate_reverberant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--timit-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/timit_manifest.csv"))
    parser.add_argument("--rooms-dir", type=Path, default=Path("data/generated_rooms"))
    parser.add_argument("--output", type=Path, default=Path("reports/neural_exp_results.csv"))
    parser.add_argument("--max-utterances", type=int, default=None)
    parser.add_argument("--max-rooms", type=int, default=None)
    parser.add_argument("--filter-lengths", type=int, nargs="*", default=None)
    parser.add_argument("--allow-test-proxy", action="store_true")
    parser.add_argument("--include-baselines", action="store_true", help="Also run implemented classical baselines")
    parser.add_argument("--include-wpe", action="store_true", help="Include WPE (requires nara-wpe)")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    utterances = load_manifest(args.manifest, args.timit_root)
    with (args.rooms_dir / "rooms.csv").open("r", encoding="utf-8", newline="") as handle:
        rooms = list(csv.DictReader(handle))
    if args.max_utterances:
        utterances = utterances[:args.max_utterances]
    if args.max_rooms:
        rooms = rooms[:args.max_rooms]
    lengths = args.filter_lengths or cfg.rir.filter_lengths
    rows = []
    for room_row in rooms:
        rir_full = np.load(args.rooms_dir / room_row["rir_file"])
        for length in lengths:
            rir = truncate_with_half_hann(rir_full, length, cfg.rir.fade_ms, cfg.audio.sample_rate)
            for utterance in utterances:
                clean = load_audio(utterance["absolute_path"], cfg.audio.sample_rate)
                y = simulate_reverberant(clean, rir)
                current = Config.from_dict({
                    "audio": cfg.audio.__dict__, "rir": {**cfg.rir.__dict__, "filter_lengths": [length]},
                    "optimization": cfg.optimization.__dict__, "policy": cfg.policy.__dict__,
                    "reward": cfg.reward.__dict__, "simulation": cfg.simulation.__dict__,
                    "seed": int(room_row.get("seed", cfg.seed)), "device": cfg.device,
                })
                torch.manual_seed(current.seed)
                np.random.seed(current.seed)
                estimator = NeuralExpEstimator(current, device=cfg.device, allow_test_proxy=args.allow_test_proxy)
                result = estimator.enhance(y)
                metrics = compute_evaluation_metrics(clean, result.enhanced, result.rir, rir, cfg.audio.sample_rate)
                common = {
                    "room_id": room_row["room_id"],
                    "utterance": utterance["path"],
                    "speaker_id": utterance["speaker_id"],
                    "filter_length": length,
                    "seed": current.seed,
                }
                rows.append({
                    **common,
                    "method": "Neural-Exp",
                    "rt60_estimate_s": result.rt60_estimate,
                    "rtf": result.real_time_factor,
                    "selected_episode": result.selected_episode,
                    "selected_iterate": result.selected_iterate,
                    **metrics,
                })
                print(f"{len(rows)}: Neural-Exp {room_row['room_id']} {utterance['path']} L={length} DRR={metrics.get('drr', float('nan')):.2f}")

                if args.include_baselines:
                    baseline_functions = [
                        ("Spectral subtraction", spectral_subtraction),
                        ("Wiener filtering", decision_directed_wiener),
                    ]
                    if args.include_wpe:
                        baseline_functions.append(("WPE", wpe_dereverberation))
                    for method_name, baseline_fn in baseline_functions:
                        baseline_started = time.perf_counter()
                        enhanced = baseline_fn(y, sample_rate=cfg.audio.sample_rate)
                        baseline_seconds = time.perf_counter() - baseline_started
                        baseline_metrics = intrusive_speech_metrics(clean, enhanced, cfg.audio.sample_rate)
                        drr_surrogate, effective_rir = output_only_effective_drr(
                            clean, enhanced, length, cfg.audio.sample_rate
                        )
                        baseline_metrics["drr"] = drr_surrogate
                        baseline_metrics["npm"] = float("nan")
                        baseline_metrics["drr_effective_surrogate"] = drr_surrogate
                        rows.append({
                            **common,
                            "method": method_name,
                            "rt60_estimate_s": float("nan"),
                            "rtf": baseline_seconds / max(len(y) / cfg.audio.sample_rate, 1e-12),
                            "selected_episode": float("nan"),
                            "selected_iterate": float("nan"),
                            **baseline_metrics,
                        })
                        print(f"{len(rows)}: {method_name} {room_row['room_id']} {utterance['path']} L={length} DRR*={drr_surrogate:.2f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
