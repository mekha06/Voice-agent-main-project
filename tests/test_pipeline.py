import unittest
import wave
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from types import SimpleNamespace
from agent.dataset import prepare, validate
from agent.evaluation import score, from_csv
from agent.stt import transcribe


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "raw_audio").mkdir()
        self.csv = self.root / "metadata.csv"
        self.header = "audio_id,audio_path,transcript\n"
        self.csv.write_text(self.header + "a,a.wav,നാളെ 10\n", encoding="utf-8-sig")
        self.rows = validate(self.root, False)

    def test_validation(self):
        with self.assertRaises(ValueError):
            validate(self.root)
        for bad in ["a,a.wav,test\na,b.wav,test", "a,../x.wav,text", "a,x.wav,"]:
            self.csv.write_text(self.header + bad)
            with self.assertRaises(ValueError):
                validate(self.root, False)

    def test_scoring(self):
        self.assertEqual(score(self.rows, {"a": ""})["rates"]["raw_wer"], 1)
        self.assertTrue(score(self.rows, {"a": "നാളെ 11"})["details"][0]["digit_review"])
        with self.assertRaises(ValueError):
            score(self.rows, {})

    def test_demo(self):
        result = from_csv(validate(Path("examples"), False), Path("examples/predictions.csv"))
        self.assertEqual(result["counts_errors_reference"]["norm_wer"], [2, 11])
        self.assertEqual(result["details"][0]["norm_cer"], 0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg missing")
    def test_audio(self):
        with wave.open(str(self.root / "raw_audio/a.wav"), "wb") as f:
            f.setparams((2, 2, 8000, 0, "NONE", ""))
            f.writeframes(bytes(32000))
        rows = validate(self.root)
        prepare(rows, self.root / "out")
        self.assertEqual(rows[0]["_duration"], 1)
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(text=" നാളെ 10")], None)
        transcribe(rows, self.root, model)
        self.assertEqual(from_csv(rows, self.root / "predictions.csv")["rates"]["raw_wer"], 0)
