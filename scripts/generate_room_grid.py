#!/usr/bin/env python3
"""Generate and archive image-source RIRs and room metadata."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neural_exp.config import Config
from neural_exp.simulation import generate_room_rir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("data/generated_rooms"))
    parser.add_argument("--rooms", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    count = args.rooms or cfg.simulation.rooms
    seeds = args.seeds if args.seeds is not None else cfg.simulation.random_seeds
    args.output_dir.mkdir(parents=True, exist_ok=True)
    max_length = max(cfg.rir.filter_lengths)
    records = []
    for seed in seeds:
        for room_index in range(count):
            rir, record = generate_room_rir(cfg, room_index, seed, max_length=max_length)
            path = args.output_dir / f"{record.room_id}.npy"
            np.save(path, rir)
            row = record.to_dict()
            row["rir_file"] = path.name
            records.append(row)
            print(f"Generated {record.room_id}: T60={record.measured_rt60_s:.3f}s")
    csv_path = args.output_dir / "rooms.csv"
    fields = list(records[0]) if records else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    print(f"Saved {len(records)} RIRs and metadata to {args.output_dir}")


if __name__ == "__main__":
    main()
