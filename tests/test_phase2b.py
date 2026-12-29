import unittest
from agent.evaluation import normalize
from evaluation.linguistic import Rules, evaluate


class TestRules(unittest.TestCase):
    def setUp(self):
        base = Rules()
        self.rules = Rules(dict(version="test", categories=["digits","chillu","numbers","spacing","transliteration"],
                                approved=[k for k,(_,x,_) in base.catalog.items()
                                          if x in {"പത്ത്","എനിക്കൊരു","അപ്പോയിന്റ്മെന്റ്"}]))

    def text(self,x):
        return self.rules.normalize(x)[0]

    def test_script(self):
        self.assertEqual(self.text("അപ്പോയിന്റ്മെന്റ്"),"appointment")
        self.assertEqual(self.text("അപ്പോയിന്റ്മെന്റിന്"),"അപ്പോയിന്റ്മെന്റിന്")

    def test_numbers(self):
        self.assertEqual(self.text("നാളെ പത്ത് മണിക്ക്"),"നാളെ 10 മണിക്ക്")
        self.assertEqual(self.text("പത്ത് അഞ്ച്"),"പത്ത് അഞ്ച്")
        self.assertEqual(self.text("൦൧൦"),"010")

    def test_safety(self):
        for a,b in [(".5","5"),("-5","5"),("1.5","15"),("10 AM","10 PM"),
                    ("5 mg","50 mg"),("വേണം","വേണ്ട"),("കിട്ടോ","കിട്ടുമോ"),("0012","12")]:
            self.assertNotEqual(self.text(a),self.text(b))
        self.assertNotEqual(normalize(".5"),normalize("5"))

    def test_unicode(self):
        self.assertEqual(self.text("ന്\u200d"),"ൻ")
        self.assertNotEqual(self.text("ന്\u200c"),"ൻ")

    def test_spacing(self):
        self.assertEqual(self.text("എനിക്കൊരു"),"എനിക്ക് ഒരു")

    def test_approval(self):
        with self.assertRaises(ValueError):
            Rules(dict(categories=[],approved=["invalid"]))

    def test_summary(self):
        rep=evaluate([dict(audio_id="1",transcript="നാളെ appointment")],
                     [dict(audio_id="1",prediction="നാളെ അപ്പോയിന്റ്മെന്റ്")],rules=self.rules)
        self.assertEqual(rep["summary"]["raw"]["wer"]["rate"],.5)
        self.assertEqual(rep["summary"]["linguistic"]["wer"]["rate"],0)
        self.assertTrue(rep["per_clip"][0]["trace"]["prediction"])
