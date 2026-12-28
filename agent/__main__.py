import argparse
import csv
import json
import subprocess
from pathlib import Path
from datetime import datetime

from .dataset import validate, prepare
from .evaluation import from_csv, score
from .stt import transcribe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["metadata", "check", "prepare", "score", "benchmark"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--model", choices=["tiny", "base", "small"], default="base")
    parser.add_argument("--all", action="store_true", help="Benchmark all clips instead of five")
    args = parser.parse_args()
    cmd = args.command
    rows = validate(args.data, cmd not in ("metadata", "score"))
    print(f"{len(rows)} rows validated")
    if cmd in ("metadata", "check"):
        return
    folder = Path("reports") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print("Run folder", folder)
    if cmd == "score":
        if not args.predictions:
            parser.error("score requires --predictions")
        report = from_csv(rows, args.predictions)
    else:
        if cmd == "benchmark" and not args.all:
            rows = rows[:5]
        prepare(rows, folder / "audio")
        manifest = [{"audio_id": r["audio_id"], "wav": "audio/" + r["_wav"].name,
                     "seconds": r["_duration"]} for r in rows]
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if cmd == "prepare":
            print(f"Converted {len(rows)} clips")
            return
        from faster_whisper import WhisperModel
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
        predictions, timings = transcribe(rows, folder, model)
        report = score(rows, predictions)
        report.update(model=args.model, language="ml", timings=timings,
                      rtf=sum(t["seconds"] for t in timings)/sum(t["audio_seconds"] for t in timings))
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Scored {report['clips']} clips")
    for metric, rate in report["rates"].items():
        print(f"{metric}: {rate:.2%}")
    print("Review digits:", [d["audio_id"] for d in report["details"] if d["digit_review"]])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, csv.Error, subprocess.CalledProcessError, ImportError) as exc:
        raise SystemExit(str(exc))
