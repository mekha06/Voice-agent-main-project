# Malayalam–English Voice Agent: Phase 1 data pipeline

This repository currently covers dataset inspection, validation, reproducible sampling, WAV preprocessing, statistics, and an existing offline text scorer. It does not start model training, STT benchmarking, LLM integration, or telephony work.

## Dataset layout

```text
data/
  custom/
    raw_audio/              # original files; preserved
    processed_audio/        # generated mono 16 kHz PCM16 WAV
    metadata.csv            # original custom manifest
    processed_metadata.csv  # generated conversion manifest
  openslr_63/
    raw/female/             # original OpenSLR WAV files
    processed_audio/        # generated sample conversions
    line_index_female.tsv   # original two-column TSV, unchanged
    metadata.csv            # generated UTF-8 manifest
    sample_100.csv          # deterministic evaluation subset
    processed_metadata.csv
    LICENSE                 # supplied CC BY-SA 4.0 license, preserved
  augmented/                # reserved; no augmentation in Phase 1
scripts/                    # dataset pipeline commands
agent/                      # existing scorer and optional STT adapter
app/                        # future voice-agent module boundaries
evaluation/                 # evaluation architecture notes
reports/                    # generated private reports and plots
tests/                      # automated tests
```

`data/` and `reports/` are ignored by Git because they contain recordings, transcripts, and dataset-derived artifacts. Keep the OpenSLR attribution and license with any redistributed material.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pipeline reads WAV files using Python, NumPy, and SciPy. FFmpeg is optional and is not required for Phase 1 preprocessing. Matplotlib is used for plots. The existing CPU STT adapter has its separate `requirements-stt.txt`; model downloads and benchmarking are outside this phase.

## Reproduce Phase 1

Run each command from the repository root:

```powershell
# Parse the actual two-column, headerless OpenSLR TSV and inspect WAV metadata
.\.venv\Scripts\python.exe -m scripts.prepare_openslr

# Independently validate both datasets and write per-recording reports
.\.venv\Scripts\python.exe -m scripts.validate_dataset

# Create a deterministic, speaker and duration stratified OpenSLR subset
.\.venv\Scripts\python.exe -m scripts.sample_dataset --size 100 --seed 42

# Convert all available custom pairs and the selected OpenSLR sample
.\.venv\Scripts\python.exe -m scripts.preprocess_audio

# Summaries and PNG visualizations
.\.venv\Scripts\python.exe -m scripts.dataset_statistics

# Automated tests
.\.venv\Scripts\python.exe -m unittest -v
```

To choose another OpenSLR sample size, run sampling with `--size N`, then preprocessing with `--sample-size N`. The custom dataset is processed in full when its audio exists and its manifest row can be read; missing or failed files are logged and listed in `reports/preprocessing_failures.csv`. No original audio or transcript is changed. Existing valid processed files are reused.

## Existing evaluation

There is no `evaluate.py` in this checkout. The current implementation is in `agent/evaluation/`, with raw/basic/normalized/relaxed WER, CER and grapheme error rate, and can be run on the fictional examples using:

```powershell
.\.venv\Scripts\python.exe -m agent score --data examples --predictions examples/predictions.csv
```

See [evaluation/ARCHITECTURE.md](evaluation/ARCHITECTURE.md) for current gaps and the proposed next-phase metrics. Evaluation normalization remains separate from any future production slang correction.

## Phase 2A transcript evaluation

The reusable transcript-only evaluator is available under `evaluation/`. Run its synthetic cases and create the private hashed reference manifest with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.synthetic
```

This uses no recognition model and does not change Phase 1 data.
