from __future__ import annotations

import argparse
import random
import wave
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from scripts.common import OPENSLR, inspect_wav, read_csv, setup_logging, write_csv


def select_sample(rows: list[dict[str, str]], size: int = 100, seed: int = 42,
                  audio_root: Path = OPENSLR / "raw" / "female") -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for row in rows:
        path = (audio_root / row["audio_path"]).resolve()
        if path in seen_paths or not row.get("transcript", "").strip() or not path.is_file():
            continue
        try:
            inspect_wav(path)
        except (OSError, EOFError, ValueError, wave.Error):
            continue
        seen_paths.add(path)
        candidates.append(dict(row))
    if size < 0:
        raise ValueError("sample size must be nonnegative")
    if size > len(candidates):
        raise ValueError(f"Requested {size} but only {len(candidates)} valid rows are available")
    if size == len(candidates):
        return sorted(candidates, key=lambda row: row.get("source_utterance_id", row["audio_id"]))
    durations = sorted((float(row["duration_sec"]), i) for i, row in enumerate(candidates))
    duration_bin: dict[int, int] = {}
    for rank, (_, index) in enumerate(durations):
        duration_bin[index] = min(3, rank * 4 // max(len(durations), 1))
    buckets: defaultdict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(candidates):
        speaker = row.get("speaker_id", "") or "unknown"
        buckets[(speaker, duration_bin[index])].append(row)
    rng = random.Random(seed)
    for values in buckets.values():
        values.sort(key=lambda row: row.get("source_utterance_id", row["audio_id"]))
        rng.shuffle(values)
    keys = sorted(buckets)
    rng.shuffle(keys)
    queues = {key: deque(values) for key, values in buckets.items()}
    selected: list[dict[str, Any]] = []
    selected_texts: set[str] = set()
    while len(selected) < size:
        progressed = False
        for key in keys:
            if not queues[key] or len(selected) >= size:
                continue
            for _ in range(len(queues[key])):
                candidate = queues[key].popleft()
                text = candidate.get("transcript", "")
                if text not in selected_texts:
                    selected.append(candidate)
                    selected_texts.add(text)
                    progressed = True
                    break
                queues[key].append(candidate)
        if not progressed:
            break
    # Only repeat transcript text if the dataset has fewer unique texts than requested.
    if len(selected) < size:
        for key in keys:
            while queues[key] and len(selected) < size:
                candidate = queues[key].popleft()
                selected.append(candidate)
                selected_texts.add(candidate["transcript"])
    selected.sort(key=lambda row: (row.get("source_utterance_id", row["audio_id"])))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a deterministic OpenSLR evaluation subset")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-dir", type=Path, default=OPENSLR)
    args = parser.parse_args()
    setup_logging()
    rows = read_csv(args.dataset_dir / "metadata.csv")
    selected = select_sample(rows, args.size, args.seed, args.dataset_dir / "raw" / "female")
    output = args.dataset_dir / f"sample_{args.size}.csv"
    write_csv(output, selected, list(rows[0]))
    print(f"Selected {len(selected)} of {len(rows)} valid recordings with {len({row['transcript'] for row in selected})} unique transcripts; seed={args.seed}; output={output}")


if __name__ == "__main__":
    main()
