# Malayalam evaluation v1

Both score and benchmark automatically apply the same functions to both sides. Original CSVs and recognition output remain unchanged. This is offline evaluation only. Use raw and norm results together. Check the details in reports/<run>/report.json before interpreting a score change.

| Prefix | What the scorer accepts |
|---|---|
| raw | Original text. WER splits on whitespace in every mode. |
| basic | NFC, case folding, whitespace cleanup, selected edge punctuation. This matches the earlier norm baseline. |
| norm | Basic plus legacy chillu conversions, Malayalam digits, listed number words from 0 through 20, and listed spacing, spelling and script variants. |
| relaxed | Also accepts selected colloquial substitutions such as കിട്ടോ and കിട്ടുമോ. Use only for a secondary comparison. |

Every mode reports word, code-point and grapheme error rates (WER, CER, GER). Rates are fractions in JSON. Normalization can change the denominator. Compare models within the same mode and rule version.

* appointment and അപ്പോയിന്റ്മെന്റ് match under norm. എനിക്കൊരു expands to എനിക്ക് ഒരു.
* പത്ത് and 10 match. Changing 10 to 11 remains an error. digit_review compares tokens containing digits after normalization. surface_digit_change checks the basic forms. Review both when auditing times.
* This is a small whole-token dictionary. It cannot interpret general Manglish, inflections, compound numbers, number sequences, dates, units or medical meaning. A word such as ഒന്ന് may have a nonnumeric use. Edge punctuation removal can affect decimals like .5. Never treat a matching score as proof of clinical correctness.
* Edit agent/evaluation/resources/variants.json and numbers.json with reviewed examples. Keep the canonical form on the right. Add regression tests, bump normalization_version and freeze rules before comparing models. Each report includes the mappings and normalized text. Keep reports private.

Run the fictional example with the README commands. ML_002 must still be flagged and ML_003 should match only in relaxed mode. Live STT requires the separate model installation and your recordings.
