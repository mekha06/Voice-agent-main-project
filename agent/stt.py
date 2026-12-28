from time import perf_counter
import csv


def transcribe(rows, folder, model):
    timings, predictions = [], {}
    with (folder / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_id", "prediction"])
        for row in rows:
            start = perf_counter()
            segments, _ = model.transcribe(str(row["_wav"]), language="ml",
                                           task="transcribe", beam_size=5)
            text = "".join(segment.text for segment in segments).strip()
            elapsed = perf_counter() - start
            key = row["audio_id"]
            predictions[key] = text
            writer.writerow([key, text])
            f.flush()
            timings.append({"audio_id": key, "seconds": elapsed,
                            "audio_seconds": row["_duration"], "file": row["_wav"].name})
    return predictions, timings
