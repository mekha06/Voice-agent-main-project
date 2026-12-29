from evaluation.evaluator import _metric_result
from ..dataset import read_csv
from .metrics import distance, units
from .normalization import basic, normalize, relaxed, digit_tokens, RULES, NUMBERS

MODES = {"raw": str, "basic": basic, "norm": normalize, "relaxed": relaxed}


def score(rows, predictions):
    if set(predictions) != {r["audio_id"] for r in rows}:
        raise ValueError("Prediction IDs must match the selected metadata exactly")
    totals = {k: [0, 0] for k in (f"{m}_{u}" for m in MODES for u in ("wer", "cer", "ger"))}
    details = []
    for row in rows:
        key = row["audio_id"]
        ref, hyp = row["transcript"], predictions[key]
        result = {"audio_id": key}
        for prefix, transform in MODES.items():
            a, b = transform(ref), transform(hyp)
            if not a.strip():
                raise ValueError(f"{key} has no usable reference")
            for unit in ("wer", "cer", "ger"):
                name = f"{prefix}_{unit}"
                metric = _metric_result(unit, a, b, "preserve")
                errors = metric["total_errors"]
                totals[name][0] += errors
                totals[name][1] += metric["reference_count"]
                result[name] = errors / metric["reference_count"]
            if prefix == "norm":
                result.update(normalized_reference=a, normalized_prediction=b,
                              digit_review=digit_tokens(a) != digit_tokens(b))
        result["surface_digit_change"] = digit_tokens(basic(ref)) != digit_tokens(basic(hyp))
        details.append(result)
    return {"normalization_version": "1.1-legacy", "variants": RULES, "numbers": NUMBERS, "clips": len(rows), "rates": {k: e/n for k, (e,n) in totals.items()},
            "counts_errors_reference": totals, "details": details}


def from_csv(rows, path):
    return score(rows, {r["audio_id"]: r["prediction"]
                        for r in read_csv(path, "audio_id prediction")})
