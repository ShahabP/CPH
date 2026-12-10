#!/usr/bin/env python3
"""Measure energy in the paper's four lag regions before/after onset cropping."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neural_exp.config import Config
from neural_exp.rir import lag_region_bounds
from neural_exp.simulation import generate_room_rir


def region_energy_fractions(rir: np.ndarray, sample_rate: int):
    h = np.asarray(rir, dtype=np.float64).reshape(-1)
    total = float(np.sum(h * h))
    if total <= 1e-20:
        return [float("nan")] * 4
    return [
        float(np.sum(h[start:end] ** 2) / total)
        for start, end in lag_region_bounds(h.size, sample_rate)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--output", type=Path, default=Path("reports/rir_onset_diagnostic.csv"))
    parser.add_argument("--rooms", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    length = 16384
    fs = cfg.audio.sample_rate
    rows = []
    try:
        import pyroomacoustics as pra
        global_delay = int(pra.constants.get("frac_delay_length") // 2)
    except Exception:
        global_delay = 40  # the documented default in the manuscript diagnostic

    for index in range(args.rooms):
        rir, record = generate_room_rir(cfg, index, args.seed, max_length=length)
        direct_index = record.geometric_delay_index + global_delay
        crop_start = max(0, direct_index - 40)
        aligned = np.concatenate([rir[crop_start:], np.zeros(crop_start, dtype=np.float32)])[:length]
        before = region_energy_fractions(rir, fs)
        after = region_energy_fractions(aligned, fs)
        for region_index, ((start, end), frac_before, frac_after) in enumerate(
            zip(lag_region_bounds(length, fs), before, after), start=1
        ):
            rows.append({
                "room_id": record.room_id,
                "seed": args.seed,
                "distance_m": record.source_receiver_distance_m,
                "geometric_delay_index": record.geometric_delay_index,
                "global_fractional_delay": global_delay,
                "peak_index": record.rir_peak_index,
                "region": region_index,
                "region_start_sample": start,
                "region_end_sample": end,
                "unaligned_energy_fraction": frac_before,
                "aligned_energy_fraction": frac_after,
            })
        print(f"{record.room_id}: geometric={record.geometric_delay_index}, peak={record.rir_peak_index}, crop={crop_start}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"Saved {len(rows)} room-region rows to {args.output}")


if __name__ == "__main__":
    main()
