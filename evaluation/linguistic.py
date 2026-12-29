"""Offline linguistic scoring. No model or dataset access on import."""
import hashlib
import json
from pathlib import Path

from .evaluator import evaluate_records, _metric_result, _corpus_metric
from .normalization import BasicNormalizer

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "agent/evaluation/resources"
POLICY = ROOT / "configs/linguistic.json"
DIGITS = str.maketrans("൦൧൨൩൪൫൬൭൮൯", "0123456789")
CHILLUS = {base + "്\u200d": letter for base, letter in zip("ണനരലളക", "ൺൻർൽൾൿ")}
BASIC = BasicNormalizer()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Rules:
    def __init__(self, policy=None):
        cfg = json.loads(POLICY.read_text(encoding="utf8")) if policy is None else policy
        self.categories = set(cfg["categories"])
        groups = json.loads((RES/"variants.json").read_text(encoding="utf8"))
        groups.pop("colloquial")
        groups["numbers"] = json.loads((RES/"numbers.json").read_text(encoding="utf8"))
        if self.categories - (groups.keys() | {"digits", "chillu"}):
            raise ValueError("Unknown category")
        self.catalog = {}
        self.active = {}
        for category, pairs in groups.items():
            for src, dst in pairs.items():
                key = category + "-" + digest([src, dst])[:12]
                self.catalog[key] = (category, src, dst)
                if key in cfg["approved"] and category in self.categories:
                    if src in self.active or src.split() != [src] or not dst.strip():
                        raise ValueError("Invalid or conflicting rule " + key)
                    self.active[src] = (key, dst)
        if set(cfg["approved"]) - self.catalog.keys():
            raise ValueError("Unknown or changed approval")
        self.info = {"policy": cfg, "sha256": digest([cfg, groups, CHILLUS]),
                     "active_rules": len(self.active)}

    def apply(self, text):
        trace = []
        base = BASIC.normalize(text)
        if base != text:
            trace.append(("basic", text, base))
        words = base.split()
        output = []
        for i, token in enumerate(words):
            word = token
            if "digits" in self.categories:
                word = word.translate(DIGITS)
                if word != token:
                    trace.append(("digits", token, word))
            if "chillu" in self.categories:
                for old, new in CHILLUS.items():
                    if word.endswith(old):
                        changed = word[:-len(old)] + new
                        trace.append(("chillu", word, changed))
                        word = changed
                        break
            if word in self.active:
                key, dst = self.active[word]
                # Only isolated number words and explicit clock-hour contexts.
                if key.startswith("numbers-") and not (
                    len(words) == 1 or (words[i+1:i+2] == ["മണിക്ക്"] and
                    (not i or words[i-1] in {"നാളെ","ഇന്ന്","രാവിലെ","വൈകിട്ട്"}))
                ):
                    output.append(word)
                    continue
                trace.append((key, word, dst))
                word = dst
            output.append(word)
        return " ".join(output), trace

    def normalize(self, text):
        result, trace = self.apply(text)
        if self.apply(result)[0] != result:
            raise ValueError("Non-idempotent rule combination. Review mappings.")
        return result, trace


def evaluate(references, predictions, *, dataset_name=None, rules=None):
    rules = rules or Rules()
    report = evaluate_records(references, predictions, dataset_name=dataset_name)
    report["linguistic_policy"] = rules.info
    clips = report["per_clip"]
    for clip in clips:
        a, ta = rules.normalize(clip["reference_transcript"])
        b, tb = rules.normalize(clip["predicted_transcript"])
        clip.update(linguistic_reference=a, linguistic_prediction=b,
                    trace={"reference": ta, "prediction": tb})
        clip["metrics"]["linguistic"] = {
            k: _metric_result(k, a, b, "preserve") for k in ("wer","cer","ger")}
    report["summary"]["linguistic"] = {
        k: _corpus_metric([c["metrics"]["linguistic"][k] for c in clips], k)
        for k in ("wer","cer","ger")}
    return report
