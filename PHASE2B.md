# Phase 2B · offline scoring

Use the patch ZIP in your existing repository. Back up local edits first. Copy its folders into the project root, merging directories. It updates the two agent/evaluation initializer files and adds the new scorer, rules config and tests. The full source bundle includes replacement synthetic examples because the original examples were absent. Keep your original examples locally.

From Git Bash in the project root run

    .venv/Scripts/python.exe -m unittest -v
    .venv/Scripts/python.exe -m evaluation.phase2b

For a fresh Python environment first install dependencies using python -m pip install -r requirements.txt. No speech model is required.

## Review

Open reports/normalization/rule_review.csv. Each row is an existing legacy mapping. Compare variant and canonical. Only copy reviewed IDs into the approved array in configs/linguistic.json. Increment version, rerun tests and the synthetic command. Changing a mapping invalidates its ID. Freeze the policy before model comparisons. Do not tune it against test predictions. Keep annotations and reports private.

The default synthetic run writes ten examples. The comparison CSV reports fractions. The JSON includes per-side transformation traces, metric counts, policy hash and corpus results. With an empty approval list, Malayalam digits and word-final legacy chillu conversion are active. Script, spelling, spacing and number-word mappings remain pending. Colloquial substitutions stay out of linguistic scoring. Number words apply only in isolation or limited clock-hour contexts. Avoid approving ambiguous words. No general date, dose or meaning interpretation is attempted.

For later paired UTF-8 CSVs use audio_id and transcript for references and audio_id and prediction for outputs. For a successful empty output explicitly include prediction_status=success. Failed requests stop scoring. Run once per dataset, changing custom to openslr_63 as needed.

    .venv/Scripts/python.exe -m evaluation.phase2b --dataset custom --references refs.csv --predictions preds.csv

Outputs replace same-name reports. Archive reports per model. The new command calls the Phase 2A scorer for raw and normalized modes and adds linguistic results. The legacy agent score command uses the same edit metrics and basic normalizer but still enables legacy dictionaries and relaxed matching. Do not mix its scores with official results. Its version changed because punctuation behavior changed. No Phase 1 files or Phase 2A manifests are regenerated.

## Verification scope

43 existing tests including a demo using replacement fictional inputs, plus seven new tests. Synthetic fixtures approve selected mappings only within tests. No private audio, original example CSVs, or 140-recording manifest were supplied. Run tests with local files before comparing models.
