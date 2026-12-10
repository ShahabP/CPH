"""TIMIT manifest utilities. TIMIT audio is not bundled with this repository."""
from __future__ import annotations

import csv
from pathlib import Path

import soundfile as sf


def discover_timit(root: str | Path, limit: int | None = None):
    root = Path(root)
    files = sorted(list(root.rglob("*.WAV")) + list(root.rglob("*.wav")))
    seen = set()
    result = []
    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        relative = path.relative_to(root)
        speaker = path.parent.name
        try:
            info = sf.info(str(path))
        except RuntimeError:
            continue
        result.append({
            "path": str(relative).replace("\\", "/"),
            "speaker_id": speaker,
            "sample_rate": info.samplerate,
            "num_samples": info.frames,
            "duration_s": info.duration,
        })
        if limit is not None and len(result) >= limit:
            break
    return result


def write_manifest(records, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "speaker_id", "sample_rate", "num_samples", "duration_s"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def load_manifest(path: str | Path, timit_root: str | Path):
    path = Path(path)
    root = Path(timit_root)
    records = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            audio_path = (root / row["path"]).resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            records.append({**row, "absolute_path": str(audio_path)})
    return records
