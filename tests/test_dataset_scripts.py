import csv
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from scripts.prepare_openslr import build_manifest
from scripts.preprocess_audio import convert
from scripts.sample_dataset import select_sample
from scripts.validate_dataset import validate_one


class DatasetScripts(unittest.TestCase):
    def test_openslr_tsv_preserves_unicode_and_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw/female").mkdir(parents=True)
            (root / "line_index_female.tsv").write_text("mlf_00123_00001\tമലയാളം വാചകം\n", encoding="utf-8")
            wavfile.write(str(root / "raw/female/mlf_00123_00001.wav"), 16000, np.zeros(1600, dtype=np.int16))
            rows = build_manifest(root)
            self.assertEqual(rows[0]["transcript"], "മലയാളം വാചകം")
            self.assertEqual(rows[0]["speaker_id"], "00123")
            self.assertEqual(rows[0]["source_utterance_id"], "mlf_00123_00001")

    def test_sample_is_deterministic_and_not_order_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(20):
                name = f"a{i}.wav"
                wavfile.write(str(root / name), 16000, np.zeros(1600 + i * 100, dtype=np.int16))
                rows.append({"audio_id": str(i), "audio_path": name, "transcript": f"വാചകം {i}",
                             "duration_sec": str((1600 + i * 100) / 16000), "speaker_id": f"{i % 4:02}"})
            a = select_sample(rows, 8, 42, root)
            b = select_sample(rows, 8, 42, root)
            self.assertEqual([x["audio_id"] for x in a], [x["audio_id"] for x in b])
            self.assertNotEqual({x["audio_id"] for x in a}, {str(i) for i in range(8)})
            self.assertEqual(len({x["transcript"] for x in a}), len(a))

    def test_conversion_format_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source.wav", root / "out.wav"
            wavfile.write(str(source), 48000, np.zeros((48000, 2), dtype=np.int16))
            info = convert(source, target, 1.0)
            self.assertEqual((info["sample_rate"], info["channels"], info["sample_width"]), (16000, 1, 2))
            self.assertAlmostEqual(info["duration_sec"], 1.0, places=2)

    def test_validation_finds_orphan_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            audio.mkdir()
            wavfile.write(str(audio / "extra.wav"), 16000, np.zeros(100, dtype=np.int16))
            manifest = root / "metadata.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["audio_id", "audio_path", "transcript"])
                writer.writeheader()
                writer.writerow({"audio_id": "x", "audio_path": "missing.wav", "transcript": "മലയാളം"})
            report, summary = validate_one("test", manifest, audio)
            self.assertIn("missing_audio_file", report[0]["errors"])
            self.assertEqual(summary["orphan_audio_files"], 1)


if __name__ == "__main__":
    unittest.main()
