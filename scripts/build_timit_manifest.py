#!/usr/bin/env python3
"""Create a deterministic TIMIT manifest (audio is not copied or redistributed)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from neural_exp.dataset import discover_timit, write_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timit-root", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/timit_manifest.csv"), type=Path)
    parser.add_argument("--speakers", type=int, default=20)
    parser.add_argument("--utterances-per-speaker", type=int, default=5)
    args = parser.parse_args()

    records = discover_timit(args.timit_root)
    by_speaker = defaultdict(list)
    for record in records:
        by_speaker[record["speaker_id"]].append(record)
    selected = []
    for speaker in sorted(by_speaker)[:args.speakers]:
        selected.extend(by_speaker[speaker][:args.utterances_per_speaker])
    if len(selected) != args.speakers * args.utterances_per_speaker:
        raise RuntimeError(
            f"Found {len(selected)} eligible files; expected "
            f"{args.speakers * args.utterances_per_speaker}. Check the TIMIT root."
        )
    write_manifest(selected, args.output)
    print(f"Wrote {len(selected)} utterances from {args.speakers} speakers to {args.output}")
    print("NOTE: This deterministic selection is not guaranteed to match the paper's exact utterance IDs.")


if __name__ == "__main__":
    main()
