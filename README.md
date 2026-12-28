# Malayalam–English voice agent • Sprint 1

Start with a reproducible offline speech benchmark. See [Architecture](ARCHITECTURE.md) for the full build plan. No patient data, audio, weights or credentials are included.

## Windows and VS Code

Install Python 3.11 and the VS Code Python extension. Extract the ZIP, open the folder containing this README, and use a PowerShell terminal there. No activation or execution policy change is needed.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest -v
    .\.venv\Scripts\python.exe -m agent score --data examples --predictions examples/predictions.csv

The fictional demo should show 36.36% raw WER, 18.18% normalized WER and ML_002 for review. The audio test skips until FFmpeg is on PATH.

## Connect your recordings

Copy your original CSV to data/metadata.csv (UTF-8, comma separated). Keep a backup. See examples/metadata.csv. Required columns are audio_id (unique text), audio_path (unique filename or relative path inside data/raw_audio), transcript (verbatim human reference). Other columns are allowed. No speaker ID required. Put the corresponding recordings in data/raw_audio/. Keep the original filenames. If your headers differ, adapt the reader before changing the originals.

    .\.venv\Scripts\python.exe -m agent metadata
    .\.venv\Scripts\python.exe -m agent check

The first command checks the table. The second checks file presence and size. Resolve every reported issue. Install FFmpeg if missing with the following command and restart VS Code.

    winget install --id Gyan.FFmpeg -e

    ffmpeg -version
    .\.venv\Scripts\python.exe -m agent prepare

Inspect reports/<run>/manifest.json and listen to a few generated files in audio/. Verify IDs, duration, complete speech and reference alignment. Every run gets a fresh folder. Preparation leaves the sources untouched. Benchmark reconverts its selection to avoid stale audio.

## First local STT experiment

    .\.venv\Scripts\python.exe -m pip install -r requirements-stt.txt
    .\.venv\Scripts\python.exe -m agent benchmark --model base

The first run needs internet for weights. Audio inference runs locally on CPU in INT8. The first five rows are a smoke test. Inspect predictions.csv as text in VS Code and report.json. Only after review, run the full set.

    .\.venv\Scripts\python.exe -m agent benchmark --model base --all
    .\.venv\Scripts\python.exe -m agent benchmark --model small --all

Use tiny if memory is limited. Language is forced to Malayalam for this baseline. Evaluate automatic language detection separately before drawing conclusions on English-only clips. To score another recognizer, export audio_id,prediction with exactly one row per metadata ID and run

    .\.venv\Scripts\python.exe -m agent score --predictions predictions.csv

Only use blank predictions for genuine silence. A failed benchmark stops and may leave partial files. Require report.json for a completed benchmark. Never count a partial run as a full comparison.

## Interpreting report.json

Rates are fractions. Sum edit counts and divide by total reference units. WER uses whitespace words. CER includes spaces and counts Unicode code points, so Malayalam combining marks can contribute several errors. GER uses Unicode grapheme clusters including spaces. See [Normalization](NORMALIZATION.md) for the four scoring modes. RTF is total inference seconds divided by audio seconds, excluding conversion and model loading.

Keep data, reports and secrets private. Git ignores these paths. Avoid sharing raw recordings or reports with identifiers. Use only consented material. No clinical use.
