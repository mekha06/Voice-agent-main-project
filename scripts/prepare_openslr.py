from __future__ import annotations

import argparse
import csv
import logging
import re
import wave
from pathlib import Path

from scripts.common import OPENSLR, inspect_wav, setup_logging, write_csv

ID_PATTERN = re.compile(r"^(?P<prefix>[^_]+)_(?P<speaker>[^_]+)_(?P<utterance>.+)$")


def build_manifest(dataset_dir: Path = OPENSLR) -> list[dict[str, object]]:
    index = dataset_dir / "line_index_female.tsv"
    audio_root = dataset_dir / "raw" / "female"
    result: list[dict[str, object]] = []
    seen: set[str] = set()
    with index.open("r", encoding="utf-8-sig", newline="") as stream:
        for line_number, fields in enumerate(csv.reader(stream, delimiter="\t", strict=True), 1):
            if len(fields) != 2:
                logging.warning("TSV line %d has %d columns; skipped", line_number, len(fields))
                continue
            utterance_id, transcript = fields
            utterance_id = utterance_id.strip()
            if not utterance_id or utterance_id in seen:
                logging.warning("TSV line %d has an empty or duplicate ID: %r", line_number, utterance_id)
                continue
            seen.add(utterance_id)
            path = audio_root / f"{utterance_id}.wav"
            metadata = {"audio_id": f"openslr63_f_{utterance_id}", "audio_path": path.name,
                        "transcript": transcript, "language_type": "malayalam", "contains_slang": "",
                        "noise_level": "", "duration_sec": "", "sample_rate": "",
                        "source_utterance_id": utterance_id, "speaker_id": "", "valid_audio": False}
            match = ID_PATTERN.match(utterance_id)
            if match:
                metadata["speaker_id"] = match.group("speaker")
            try:
                audio_info = inspect_wav(path)
                metadata.update(duration_sec=f"{audio_info['duration_sec']:.6f}",
                                sample_rate=str(audio_info["sample_rate"]), valid_audio=True)
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                logging.warning("Cannot inspect %s: %s", path, exc)
            result.append(metadata)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert OpenSLR female TSV to a UTF-8 audio manifest")
    parser.add_argument("--dataset-dir", type=Path, default=OPENSLR)
    args = parser.parse_args()
    setup_logging()
    rows = build_manifest(args.dataset_dir)
    write_csv(args.dataset_dir / "metadata.csv", rows)
    print(f"Wrote {len(rows)} rows to {args.dataset_dir / 'metadata.csv'}")


if __name__ == "__main__":
    main()
