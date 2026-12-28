import csv
import subprocess
import wave
from pathlib import Path, PureWindowsPath


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = set(required.split()) - set(fields)
        if missing:
            raise ValueError(f"{path} missing columns {sorted(missing)}")
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate column name")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no records")
    seen = set()
    for i, row in enumerate(rows, 2):
        if None in row or None in row.values():
            raise ValueError(f"Check column count at record {i}")
        key = row["audio_id"].strip()
        if not key or key.casefold() in seen:
            raise ValueError(f"Missing or duplicate audio_id at record {i}")
        seen.add(key.casefold())
        row["audio_id"] = key
    return rows


def validate(data, files=True):
    rows = read_csv(data / "metadata.csv", "audio_id audio_path transcript")
    names, errors = set(), []
    root = (data / "raw_audio").resolve()
    for row in rows:
        key = row["audio_id"]
        if not row["transcript"].strip():
            errors.append(f"{key} empty transcript")
        name = row["audio_path"].strip()
        path = PureWindowsPath(name)
        if (not path.name or path.anchor or ".." in path.parts or ":" in name
                or path.is_reserved() or path in names):
            errors.append(f"{key} unsafe or duplicate audio_path")
            continue
        names.add(path)
        source = root.joinpath(*path.parts).resolve()
        if not source.is_relative_to(root):
            errors.append(f"{key} outside raw_audio")
        elif files and (not source.is_file() or not source.stat().st_size):
            errors.append(f"{key} missing or empty file {name}")
        row["_source"] = source
    if errors:
        raise ValueError("\n".join(errors))
    return rows


def prepare(rows, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows, 1):
        target = folder / f"{i:04}.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n",
                        "-i", str(row["_source"]), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(target)], check=True)
        with wave.open(str(target)) as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or not wav.getnframes():
                raise ValueError(f"Invalid conversion for {row['audio_id']}")
            row["_duration"] = wav.getnframes() / 16000
            row["_wav"] = target
