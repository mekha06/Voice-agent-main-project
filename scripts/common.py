from __future__ import annotations

import csv
import hashlib
import logging
import wave
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("voiceagent.dataset")
CUSTOM = Path("data/custom")
OPENSLR = Path("data/openslr_63")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter, strict=True))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inspect_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        rate = audio.getframerate()
        frames = audio.getnframes()
        if channels < 1 or width not in (1, 2, 3, 4) or rate <= 0 or frames <= 0:
            raise ValueError("unsupported or empty WAV stream")
        return {"sample_rate": rate, "channels": channels, "sample_width": width,
                "compression": audio.getcomptype(), "duration_sec": frames / rate,
                "frames": frames, "valid_audio": True}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_audio_path(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    resolved_root = root.resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ValueError("audio path escapes the dataset directory")
    return candidate


def parse_optional_float(value: str) -> float | None:
    if not value or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None
