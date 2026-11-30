# ECE8803 Tray Scan AI Tools

Synthetic tray-image generation and analysis tools for an AI-assisted semiconductor tray inspection workflow. The repository models trays, renders incoming and processed images, detects and itemizes image differences, and provides sequence-model and reporting components for downstream experiments.

## Workflow

1. **Generate trays and images.** `TrayGenerator` creates golden, incoming, and outgoing tray states. Its renderer produces 1000 x 2000 grayscale images with configurable defects, media age, macro warpage, and camera degradation.
2. **Extract defect features.** `TrayDetailExtractor` registers an incoming/outgoing pair, finds candidate changes, segments defect regions, assigns spatial zones, and aggregates the results into a 13-value tray feature vector.
3. **Classify sequences.** `AnomalyDecision` contains lot-level datasets, a training-only feature scaler, padded sequence batches, an MLP baseline, a GRU classifier, a Transformer-GRU autoencoder, training code, and evaluation metrics. A lot is represented by ordered tray feature vectors and disposition labels.
4. **Report results.** `pipelineReport` builds confusion-matrix, temporal excursion, precision-recall, and camera-quality sweep reports from supplied evaluation and sweep results.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `TrayGenerator/` | Tray schemas, synthetic tray-state generation, image rendering, and camera degradation. |
| `TrayDetailExtractor/` | Image registration, candidate detection, defect segmentation, spatial classification, and feature extraction. |
| `AnomalyDecision/` | Lot sequence data, model definitions, training, and evaluation. |
| `pipelineReport/` | Evaluation plots and sweep summary exports. |
| `requirements.txt` | Python dependencies for vision, machine learning, reporting, and experiment tooling. |
| `collabRunScript.ipynb` | Incomplete Colab setup stub; see [Known Limitations](#known-limitations). |

## Setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment in PowerShell, then install the project dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow scripts for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Run the Image Demo

From the repository root, generate a golden tray and an incoming/outgoing pair:

```powershell
python .\TrayGenerator\pipeline.py
```

The generated images are written to `TrayGenerator/output/`:

- `tray_golden.png`
- `tray_0001_incoming.png`
- `tray_0001_outgoing.png`

Run the image-analysis demo against those images. The repository root must be on `PYTHONPATH` so the extractor can import the sibling `TrayGenerator` package:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\TrayDetailExtractor\pipeline.py
```

The extractor prints the aggregated tray features and a short list of itemized defects. `DefectSeparationEngine.analyze_pair(...)` can also be used from Python with incoming and outgoing NumPy images and an optional golden reference image.

## Sequence Models and Reports

The decision layer accepts prepared `LotRecord` objects, each containing a lot ID, a `(timesteps, features)` NumPy array, per-timestep labels, and an optional excursion-start index. `DecisionEnginePipeline.fit_and_evaluate(train_lots, val_lots, test_lots)` scales features using the training split, trains the configured model, and returns training history and an `EvaluationReport`.

Supported model types are `mlp_baseline`, `gru`, and `transformer_gru_ae`. Evaluation includes a confusion matrix, harmful-excursion precision/recall/F1, false-alarm rate, PR-AUC, per-lot harmful scores, and time-to-detection when excursion onset is available.

`ReportingPipeline.generate_full_report(...)` accepts evaluation outputs and `SweepCellResult` records, then saves plots and tables to its configured output directory. The repository does not currently include a complete sweep runner or a real-data loader; callers must prepare the lot splits and sweep results.

## Known Limitations

- `AnomalyDecision/pipeline.py` currently mixes package-relative and top-level imports. Importing it as `AnomalyDecision.pipeline` fails on the `rnnDataset` import; correct those imports before using the decision pipeline as a package entry point.
- `collabRunScript.ipynb` is an unexecuted Colab stub. It references `run_colab_sweep.py`, which is not present in this repository, and its clone command has no repository URL.
- `temp.py` references a `DefectEngine` package that is not present. The current image analysis implementation is under `TrayDetailExtractor/`.
- Tray images and model inputs are synthetic/research tooling, not a production inspection system.
