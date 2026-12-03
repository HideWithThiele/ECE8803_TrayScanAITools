from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import copy
import json
import os
import pickle
from pathlib import Path
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import torch
import optuna

from TrayGenerator.pipeline import TrayGeneratorPipeline
from TrayGenerator.schemas import (
    CameraDegradationConfig,
    DefectOrigin,
    DefectType,
    DifficultyLevel,
    TrayLimits,
    TrayState,
)
from TrayDetailExtractor.pipeline import DefectSeparationEngine
from AnomalyDecision.pipeline import DecisionEnginePipeline
from AnomalyDecision.schemas import (
    DispositionClass,
    FEATURE_NAMES,
    LotRecord,
    ModelConfig,
    TrainConfig,
)
from pipelineReport.pipeline import ReportingPipeline
from pipelineReport.schemas import SweepCellResult


# ==============================================================================
# GLOBAL EXECUTION FLAGS (Toggle any module on/off independently)
# ==============================================================================
RUN_MODULE_1_TRAY_GEN = False    # Synthetic tray generation
RUN_MODULE_2_EXTRACTOR = False      # Defect separation & 13-feature extraction
RUN_MODULE_3_DECISION = True     # Sequence model training & evaluation
RUN_MODULE_4_REPORTING = True      # 300 DPI plots & CSV/MD/LaTeX tables

# "FULL"    -> Writes golden/incoming/outgoing PNGs + manifests to disk (debug / figures)
# "PARTIAL" -> Streams images in RAM only, discards PNGs immediately after extraction
GEN_RUN_MODE = "PARTIAL"           # "FULL" or "PARTIAL"

# Multi-core CPU parallelism for Modules 1 & 2
# Set to None to auto-use all CPU cores, or 1 to run sequentially for debugging
NUM_WORKERS: Optional[int] = max(1, (os.cpu_count() or 2) - 2)  # Uses 10 of 12 cores

# TBD
RUN_OPTUNA_TUNING = True
OPTUNA_TRIALS = 30
currentTime = datetime.now().strftime("%Y%m%d_%H%M%S")
# ==============================================================================
# EXPERIMENT CONFIGURATION (Keep small for local smoke tests; scale up on Colab)
# ==============================================================================
NUM_LOTS_PER_CELL = 60             # Lots per (Difficulty, Camera Quality) cell
TRAYS_PER_LOT = 25                 # Sequential trays per lot
DIFFICULTIES = [DifficultyLevel.EASY, DifficultyLevel.MEDIUM, DifficultyLevel.HARD]   # EASY, MEDIUM, HARD
CAMERA_QUALITIES = [0.9, 0.6, 0.3]
MODELS_TO_RUN = ["mlp_baseline", "gru", "transformer_gru_ae", "ccnn_gru", "lstm"]

EPOCHS = 30
BATCH_SIZE = 8
SEEDS = [42]                       # Add more seeds (e.g., [42, 43, 44]) for Colab error bars
HARMFUL_THRESHOLD = 0.50

# Paths (all artifacts live under ./run_outputs/)
ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / f"run_outputs_{currentTime}"
EDIT_OUTPUT_DIR = ROOT_DIR / "run_outputs_20261202_025458"

IMAGES_DIR = EDIT_OUTPUT_DIR / "images"
REPORTS_DIR = EDIT_OUTPUT_DIR / "reports"
MANIFEST_PATH = IMAGES_DIR / "manifests.json"
LOTS_CACHE_PATH = EDIT_OUTPUT_DIR / "lots_dataset.pkl"
FEATURES_PARQUET_PATH = EDIT_OUTPUT_DIR / "tray_features.parquet"
EVAL_CACHE_PATH = EDIT_OUTPUT_DIR / "eval_results.pkl"
BEST_PARAMS_PATH = EDIT_OUTPUT_DIR / "best_hyperparameters.json"
CHECKPOINT_PATH = EDIT_OUTPUT_DIR / "trained_model.pt"

# ==============================================================================
# WORKER PROCESS GLOBALS (Initialized once per worker to avoid overhead)
# ==============================================================================
_WORKER_LIMITS: Optional[TrayLimits] = None
_WORKER_GEN: Optional[TrayGeneratorPipeline] = None
_WORKER_ENGINE: Optional[DefectSeparationEngine] = None
_WORKER_GOLDEN: Optional[np.ndarray] = None


def _init_worker(
    img_golden: np.ndarray,
    enable_gen: bool,
    enable_extractor: bool,
) -> None:
    """Runs once per worker process; caps OpenCV threads to prevent CPU thrashing."""
    global _WORKER_LIMITS, _WORKER_GEN, _WORKER_ENGINE, _WORKER_GOLDEN
    cv2.setNumThreads(1)
    _WORKER_LIMITS = TrayLimits()
    _WORKER_GOLDEN = img_golden
    _WORKER_GEN = TrayGeneratorPipeline(_WORKER_LIMITS) if enable_gen else None
    _WORKER_ENGINE = DefectSeparationEngine(_WORKER_LIMITS) if enable_extractor else None


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def tune_hyperparameters(
    model_type: str,
    train_lots: List[LotRecord],
    val_lots: List[LotRecord],
    n_trials: int = OPTUNA_TRIALS,
) -> Tuple[ModelConfig, TrainConfig, Dict]:
    def objective(trial: optuna.Trial) -> float:
        m_cfg = ModelConfig(
            model_type=model_type,
            hidden_dim=trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            num_layers=trial.suggest_int("num_layers", 1, 2),
            dropout=trial.suggest_float("dropout", 0.1, 0.4),
            ae_loss_weight=(
                trial.suggest_float("ae_loss_weight", 0.1, 0.5)
                if model_type == "transformer_gru_ae"
                else 0.0
            ),
        )
        t_cfg = TrainConfig(
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            seed=42,
        )
        pipe = DecisionEnginePipeline(m_cfg, t_cfg, harmful_threshold=HARMFUL_THRESHOLD)
        _, val_report = pipe.fit_and_evaluate(train_lots, val_lots, val_lots)
        return val_report.pr_auc  # Maximize Harmful Excursion PR-AUC

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params

    return (
        ModelConfig(
            model_type=model_type,
            hidden_dim=best["hidden_dim"],
            num_layers=best["num_layers"],
            dropout=best["dropout"],
            ae_loss_weight=best.get("ae_loss_weight", 0.3),
        ),
        TrainConfig(epochs=EPOCHS, batch_size=BATCH_SIZE, lr=best["lr"]),
        best,
    )


def save_model_checkpoint(pipeline: DecisionEnginePipeline, path: Path) -> None:
    scaler_mean = pipeline.scaler.mean_
    scaler_std = pipeline.scaler.std_
    if scaler_mean is None or scaler_std is None:
        raise RuntimeError("Cannot save a checkpoint before fitting the feature scaler.")

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_cfg": asdict(pipeline.model_cfg),
            "model_state_dict": pipeline.model.state_dict(),
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "harmful_threshold": pipeline.harmful_threshold,
        },
        path,
    )
    print(f"[Module 3] Saved inference checkpoint -> {path}")

def label_tray_disposition(
    inc_state: TrayState, out_state: TrayState, limits: TrayLimits
) -> DispositionClass:
    """Maps ground-truth TrayState defects into the 4-class DispositionClass."""
    proc_defects = [d for d in out_state.defects if d.origin == DefectOrigin.PROCESS_INDUCED]
    inc_defects = [d for d in inc_state.defects if d.origin == DefectOrigin.INCOMING]

    if proc_defects:
        half = limits.die_size_px / 2.0
        for d in proc_defects:
            if d.defect_type in (
                DefectType.MISSING_DIE,
                DefectType.SHIFTED_DIE,
                DefectType.BURN,
                DefectType.FM_UNDER_DIE,
                DefectType.METAL_SHAVING,
            ):
                return DispositionClass.HARMFUL_EXCURSION
            # Foreign material: harmful if on a die, benign if strictly in open street
            if d.row is not None and d.col is not None:
                cx, cy = out_state.nominal_site_center(d.row, d.col)
                if abs(d.x_px - cx) <= half and abs(d.y_px - cy) <= half:
                    return DispositionClass.HARMFUL_EXCURSION
        return DispositionClass.BENIGN_ANOMALY

    if inc_defects:
        return DispositionClass.INCOMING_ONLY

    return DispositionClass.CLEAN


def make_healthy_outgoing(incoming: TrayState) -> TrayState:
    """Simulates a clean process pass (zero process-induced defects, fresh optical render)."""
    outgoing = copy.deepcopy(incoming)
    outgoing.stage = "outgoing"
    return outgoing

def make_benign_outgoing(
    gen: TrayGeneratorPipeline,
    incoming: TrayState,
    seed: int,
    difficulty: DifficultyLevel,
    limits: TrayLimits,
) -> TrayState:
    """
    Simulates a benign-only process pass: keeps only street-zone process-induced
    foreign material (no harmful defects), balancing DispositionClass.BENIGN_ANOMALY.
    """
    half = limits.die_size_px / 2.0
    harmful_types = (
        DefectType.MISSING_DIE,
        DefectType.SHIFTED_DIE,
        DefectType.BURN,
        DefectType.FM_UNDER_DIE,
        DefectType.METAL_SHAVING,
    )
    inc_count = len(incoming.defects)

    for attempt in range(8):
        cand = gen.stage1.apply_black_box(
            incoming, seed=seed + attempt * 97, difficulty=difficulty
        )
        new_defects = cand.defects[inc_count:]
        benign_new = []
        for d in new_defects:
            if d.origin != DefectOrigin.PROCESS_INDUCED or d.defect_type in harmful_types:
                continue
            if d.row is not None and d.col is not None:
                cx, cy = cand.nominal_site_center(d.row, d.col)
                if abs(d.x_px - cx) <= half and abs(d.y_px - cy) <= half:
                    # Nudge into the open street between dies
                    d.x_px = float(cx + half + max(4.0, limits.die_size_px * 0.15))
            benign_new.append(d)

        if benign_new:
            cand.defects = list(cand.defects[:inc_count]) + benign_new
            return cand

    return make_healthy_outgoing(incoming)

def _macro_f1_from_cm(cm: np.ndarray) -> float:
    """Computes 4-class Macro-F1 directly from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1_per_class = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return float(np.mean(f1_per_class))

def _process_lot_gen_extract(task: Dict) -> Dict:
    """
    Top-level picklable worker for generating (and optionally extracting) one lot.
    3-way lot split:
      lot_idx % 3 == 0 -> Healthy pass (CLEAN / INCOMING_ONLY)
      lot_idx % 3 == 1 -> Harmful excursion lot (HARMFUL_EXCURSION)
      lot_idx % 3 == 2 -> Benign-only drift lot (BENIGN_ANOMALY)
    """
    diff = DifficultyLevel(task["diff_value"])
    qual = float(task["qual"])
    lot_idx = int(task["lot_idx"])
    trays_per_lot = int(task["trays_per_lot"])
    base_seed = int(task["base_seed"])
    save_pngs = bool(task["save_pngs"])
    images_dir = Path(task["images_dir"])

    limits = _WORKER_LIMITS
    gen = _WORKER_GEN
    engine = _WORKER_ENGINE
    img_golden = _WORKER_GOLDEN
    if limits is None or gen is None:
        raise RuntimeError("Worker was not initialized with the tray generator.")

    cam_cfg = CameraDegradationConfig.from_quality(qual)
    lot_id = f"LOT_{diff.value}_q{int(qual * 100)}_{lot_idx:03d}"
    rng = np.random.default_rng(base_seed)

    lot_mode = lot_idx % 3  # 0=healthy, 1=harmful_excursion, 2=benign_drift
    is_harmful_lot = (lot_mode == 1)
    is_benign_lot = (lot_mode == 2)

    drift_start = (
        int(rng.integers(5, max(6, trays_per_lot // 2)))
        if (is_harmful_lot or is_benign_lot)
        else None
    )
    # Only harmful excursion lots carry a ground-truth excursion_start_idx for TTD
    excursion_start_idx = drift_start if is_harmful_lot else None

    feats_list: List[List[float]] = []
    labels_list: List[int] = []
    flat_rows: List[Dict] = []
    tray_manifest_entries: List[Dict] = []

    seed_cursor = base_seed
    for t in range(trays_per_lot):
        tray_id = f"{lot_id}_T{t:02d}"
        media_age = float(t / max(1, trays_per_lot - 1))

        inc = gen.stage1.generate_incoming(
            tray_id=tray_id,
            seed=seed_cursor,
            media_age=media_age,
            difficulty=diff,
        )
        if is_harmful_lot and drift_start is not None and t >= drift_start:
            out = gen.stage1.apply_black_box(inc, seed=seed_cursor + 1, difficulty=diff)
        elif is_benign_lot and drift_start is not None and t >= drift_start:
            out = make_benign_outgoing(gen, inc, seed=seed_cursor + 1, difficulty=diff, limits=limits)
        else:
            out = make_healthy_outgoing(inc)

        img_in = gen.render_tray(inc, degradation=cam_cfg, seed=seed_cursor + 2)
        img_out = gen.render_tray(out, degradation=cam_cfg, seed=seed_cursor + 3)
        seed_cursor += 10

        label = int(label_tray_disposition(inc, out, limits))

        if save_pngs:
            in_name = f"{tray_id}_in.png"
            out_name = f"{tray_id}_out.png"
            cv2.imwrite(str(images_dir / in_name), img_in)
            cv2.imwrite(str(images_dir / out_name), img_out)
            tray_manifest_entries.append(
                {"tray_id": tray_id, "in_file": in_name, "out_file": out_name, "label": label}
            )

        if engine is not None:
            res = engine.analyze_pair(tray_id, img_in, img_out, golden_img=img_golden)
            vec = res.to_tray_feature_vector()
            feats_list.append([vec[k] for k in FEATURE_NAMES])
            labels_list.append(label)
            flat_rows.append(
                {
                    **vec,
                    "tray_id": tray_id,
                    "lot_id": lot_id,
                    "difficulty": diff.value,
                    "camera_quality": qual,
                    "label": label,
                }
            )

    lot_rec = (
        LotRecord(
            lot_id=lot_id,
            features=np.array(feats_list, dtype=np.float32),
            labels=np.array(labels_list, dtype=np.int64),
            excursion_start_idx=excursion_start_idx,
        )
        if engine is not None
        else None
    )
    lot_manifest = (
        {
            "lot_id": lot_id,
            "difficulty": diff.value,
            "camera_quality": qual,
            "excursion_start_idx": excursion_start_idx,
            "trays": tray_manifest_entries,
        }
        if save_pngs
        else None
    )
    return {
        "order_idx": task["order_idx"],
        "cell_key": (diff.value, qual),
        "lot_rec": lot_rec,
        "flat_rows": flat_rows,
        "manifest": lot_manifest,
    }


def _process_lot_disk_extract(task: Dict) -> Dict:
    """Top-level picklable worker for standalone Module 2 extraction from saved PNGs."""
    lot_meta = task["lot_meta"]
    images_dir = Path(task["images_dir"])
    engine = _WORKER_ENGINE
    img_golden = _WORKER_GOLDEN
    if engine is None:
        raise RuntimeError("Worker was not initialized with the feature extractor.")

    cell_key = (lot_meta["difficulty"], float(lot_meta["camera_quality"]))
    feats_list: List[List[float]] = []
    labels_list: List[int] = []
    flat_rows: List[Dict] = []

    for tray_meta in lot_meta["trays"]:
        img_in = _read_grayscale_image(images_dir / tray_meta["in_file"])
        img_out = _read_grayscale_image(images_dir / tray_meta["out_file"])
        res = engine.analyze_pair(tray_meta["tray_id"], img_in, img_out, golden_img=img_golden)
        vec = res.to_tray_feature_vector()

        feats_list.append([vec[k] for k in FEATURE_NAMES])
        labels_list.append(int(tray_meta["label"]))
        flat_rows.append(
            {
                **vec,
                "tray_id": tray_meta["tray_id"],
                "lot_id": lot_meta["lot_id"],
                "difficulty": lot_meta["difficulty"],
                "camera_quality": float(lot_meta["camera_quality"]),
                "label": int(tray_meta["label"]),
            }
        )

    lot_rec = LotRecord(
        lot_id=lot_meta["lot_id"],
        features=np.array(feats_list, dtype=np.float32),
        labels=np.array(labels_list, dtype=np.int64),
        excursion_start_idx=lot_meta["excursion_start_idx"],
    )
    return {
        "order_idx": task["order_idx"],
        "cell_key": cell_key,
        "lot_rec": lot_rec,
        "flat_rows": flat_rows,
    }

def _resolve_num_workers(total_tasks: int) -> int:
    requested = (os.cpu_count() or 1) if NUM_WORKERS is None else int(NUM_WORKERS)
    return max(1, min(requested, total_tasks))

def _read_grayscale_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return image


# ==============================================================================
# MODULE 1 & MODULE 2: PARALLEL GENERATION + FEATURE EXTRACTION
# ==============================================================================
def run_generation_and_extraction() -> Dict[Tuple[str, float], List[LotRecord]]:
    """
    Handles three execution combinations cleanly:
      1. Mod1=True,  Mod2=True  -> Streams in RAM ("PARTIAL") or saves PNGs + extracts ("FULL")
      2. Mod1=True,  Mod2=False -> Generates & saves PNGs + manifests to disk for later extraction
      3. Mod1=False, Mod2=True  -> Reads saved PNGs + manifests from disk and extracts features
    """
    limits = TrayLimits()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Standalone Module 2: Read previously saved PNGs from disk
    # ------------------------------------------------------------------
    if not RUN_MODULE_1_TRAY_GEN and RUN_MODULE_2_EXTRACTOR:
        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(
                f"Cannot run Module 2 standalone: {MANIFEST_PATH} not found. "
                "Run Module 1 in 'FULL' mode first."
            )
        img_golden = _read_grayscale_image(IMAGES_DIR / "tray_golden.png")
        manifests = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        tasks = [
            {"order_idx": idx, "lot_meta": lot_meta, "images_dir": str(IMAGES_DIR)}
            for idx, lot_meta in enumerate(manifests)
        ]
        n_workers = _resolve_num_workers(len(tasks))
        print(
            f"[Module 2 Standalone] Extracting {len(tasks)} lots from {IMAGES_DIR} "
            f"using {n_workers} worker(s)..."
        )

        results: List[Dict] = []
        if n_workers == 1:
            _init_worker(img_golden, enable_gen=False, enable_extractor=True)
            for t in tasks:
                results.append(_process_lot_disk_extract(t))
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(img_golden, False, True),
            ) as ex:
                futures = [ex.submit(_process_lot_disk_extract, t) for t in tasks]
                for done_idx, fut in enumerate(as_completed(futures), start=1):
                    results.append(fut.result())
                    if done_idx % max(1, len(tasks) // 5) == 0 or done_idx == len(tasks):
                        print(f"  Completed {done_idx}/{len(tasks)} lots")

        results.sort(key=lambda r: r["order_idx"])
        lots_by_cell: Dict[Tuple[str, float], List[LotRecord]] = {}
        flat_rows: List[Dict] = []
        for r in results:
            lots_by_cell.setdefault(r["cell_key"], []).append(r["lot_rec"])
            flat_rows.extend(r["flat_rows"])

        _save_extracted_datasets(lots_by_cell, flat_rows)
        gc.collect()
        return lots_by_cell

    # ------------------------------------------------------------------
    # Module 1 Active (either Standalone or Chained with Module 2)
    # ------------------------------------------------------------------
    save_pngs = (GEN_RUN_MODE.upper() == "FULL") or (not RUN_MODULE_2_EXTRACTOR)
    if not RUN_MODULE_2_EXTRACTOR and GEN_RUN_MODE.upper() == "PARTIAL":
        print(
            "[Notice] Module 1 is running standalone; forcing PNG disk save "
            "so Module 2 can read them later."
        )

    gen = TrayGeneratorPipeline(limits)
    _, img_golden = gen.generate_golden()
    if save_pngs:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGES_DIR / "tray_golden.png"), img_golden)

    # Build deterministic per-lot task list across all (Difficulty, Camera Quality) cells
    tasks: List[Dict] = []
    order_idx = 0
    lot_seed_stride = TRAYS_PER_LOT * 10 + 100

    for diff in DIFFICULTIES:
        for qual in CAMERA_QUALITIES:
            for lot_idx in range(NUM_LOTS_PER_CELL):
                tasks.append(
                    {
                        "order_idx": order_idx,
                        "diff_value": diff.value,
                        "qual": float(qual),
                        "lot_idx": lot_idx,
                        "trays_per_lot": TRAYS_PER_LOT,
                        "base_seed": 1000 + order_idx * lot_seed_stride,
                        "save_pngs": save_pngs,
                        "images_dir": str(IMAGES_DIR),
                    }
                )
                order_idx += 1

    n_workers = _resolve_num_workers(len(tasks))
    print(
        f"\n[Gen/Extract] Dispatching {len(tasks)} lots ({len(tasks) * TRAYS_PER_LOT} tray pairs) "
        f"| mode={GEN_RUN_MODE} | workers={n_workers}..."
    )

    results: List[Dict] = []
    if n_workers == 1:
        _init_worker(img_golden, enable_gen=True, enable_extractor=RUN_MODULE_2_EXTRACTOR)
        for done_idx, t in enumerate(tasks, start=1):
            results.append(_process_lot_gen_extract(t))
            if done_idx % max(1, len(tasks) // 5) == 0 or done_idx == len(tasks):
                print(f"  Completed {done_idx}/{len(tasks)} lots")
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(img_golden, True, RUN_MODULE_2_EXTRACTOR),
        ) as ex:
            futures = [ex.submit(_process_lot_gen_extract, t) for t in tasks]
            for done_idx, fut in enumerate(as_completed(futures), start=1):
                results.append(fut.result())
                if done_idx % max(1, len(tasks) // 5) == 0 or done_idx == len(tasks):
                    print(f"  Completed {done_idx}/{len(tasks)} lots")

    # Restore deterministic lot ordering before saving/splitting
    results.sort(key=lambda r: r["order_idx"])

    lots_by_cell: Dict[Tuple[str, float], List[LotRecord]] = {}
    flat_rows: List[Dict] = []
    manifests: List[Dict] = []

    for r in results:
        if r["manifest"] is not None:
            manifests.append(r["manifest"])
        if r["lot_rec"] is not None:
            lots_by_cell.setdefault(r["cell_key"], []).append(r["lot_rec"])
            flat_rows.extend(r["flat_rows"])

    if save_pngs:
        MANIFEST_PATH.write_text(json.dumps(manifests, indent=2), encoding="utf-8")
        print(f"[Module 1] Saved PNGs and manifest -> {MANIFEST_PATH}")

    if RUN_MODULE_2_EXTRACTOR:
        _save_extracted_datasets(lots_by_cell, flat_rows)

    gc.collect()
    return lots_by_cell


def _save_extracted_datasets(
    lots_by_cell: Dict[Tuple[str, float], List[LotRecord]], flat_rows: List[Dict]
) -> None:
    with open(LOTS_CACHE_PATH, "wb") as f:
        pickle.dump(lots_by_cell, f)
    df = pd.DataFrame(flat_rows)
    df.to_parquet(FEATURES_PARQUET_PATH, index=False)
    print(f"[Module 2] Saved {len(flat_rows)} tray feature rows -> {FEATURES_PARQUET_PATH}")
    print(f"[Module 2] Class distribution:\n{df['label'].value_counts().sort_index().to_string()}")
    print(f"[Module 2] Saved lot sequences cache -> {LOTS_CACHE_PATH}")
    

# ==============================================================================
# MODULE 3: SEQUENCE DECISION ENGINE
# ==============================================================================

def run_decision_engine(
    lots_by_cell: Optional[Dict[Tuple[str, float], List[LotRecord]]] = None
) -> Dict:
    if lots_by_cell is None:
        if not LOTS_CACHE_PATH.exists():
            raise FileNotFoundError(f"Missing {LOTS_CACHE_PATH}. Run Modules 1 & 2 first.")
        with open(LOTS_CACHE_PATH, "rb") as f:
            lots_by_cell = pickle.load(f)

    if not isinstance(lots_by_cell, dict) or not lots_by_cell:
        raise ValueError("Lot data must be a non-empty mapping of cells to lot sequences.")
    if any(len(lots) < 3 for lots in lots_by_cell.values()):
        raise ValueError("Each experiment cell needs at least three lots for train/validation/test splits.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rep_qual = CAMERA_QUALITIES[len(CAMERA_QUALITIES) // 2]
    rep_cell_key = (DIFFICULTIES[0].value, float(rep_qual))

    # Phase 2: Lock hyperparameters once per model type on the representative cell
    tuned_configs: Dict[str, Tuple[ModelConfig, TrainConfig]] = {}
    tuned_params_log: Dict[str, Dict] = {}

    if RUN_OPTUNA_TUNING:
        tuning_lots = lots_by_cell.get(rep_cell_key) or next(iter(lots_by_cell.values()))
        n_tr = max(2, int(0.6 * len(tuning_lots)))
        n_va = max(1, int(0.2 * len(tuning_lots)))
        print(f"\n[Phase 2] Running Optuna ({OPTUNA_TRIALS} trials/model) on cell {rep_cell_key}...")
        for mtype in MODELS_TO_RUN:
            m_cfg, t_cfg, raw_params = tune_hyperparameters(
                mtype, tuning_lots[:n_tr], tuning_lots[n_tr : n_tr + n_va], n_trials=OPTUNA_TRIALS
            )
            tuned_configs[mtype] = (m_cfg, t_cfg)
            tuned_params_log[mtype] = raw_params

        BEST_PARAMS_PATH.write_text(json.dumps(tuned_params_log, indent=2), encoding="utf-8")
        print(f"[Phase 2] Saved best hyperparameters -> {BEST_PARAMS_PATH}")

    # Phase 3: Full Multi-Seed Evaluation Sweep
    sweep_results: List[SweepCellResult] = []
    pr_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    model_reports: Dict[str, object] = {}
    featured_report = None
    featured_lot_id = None
    featured_excursion_start = None

    for (diff_str, qual), lots in lots_by_cell.items():
        n = len(lots)
        n_train = max(2, int(0.6 * n))
        n_val = max(1, int(0.2 * n))
        train_lots = lots[:n_train]
        val_lots = lots[n_train : n_train + n_val]
        test_lots = lots[n_train + n_val :] or val_lots

        for mtype in MODELS_TO_RUN:
            m_cfg, tuned_train_cfg = tuned_configs.get(
                mtype,
                (
                    ModelConfig(model_type=mtype),
                    TrainConfig(epochs=EPOCHS, batch_size=BATCH_SIZE),
                ),
            )
            recalls, fars, f1s, pr_aucs, ttds = [], [], [], [], []
            last_pipe = None
            last_report = None

            for seed in SEEDS:
                pipe = DecisionEnginePipeline(
                    model_cfg=m_cfg,
                    train_cfg=TrainConfig(
                        epochs=tuned_train_cfg.epochs,
                        batch_size=tuned_train_cfg.batch_size,
                        lr=tuned_train_cfg.lr,
                        weight_decay=tuned_train_cfg.weight_decay,
                        patience=tuned_train_cfg.patience,
                        grad_clip=tuned_train_cfg.grad_clip,
                        seed=seed,
                        device=tuned_train_cfg.device,
                    ),
                    harmful_threshold=HARMFUL_THRESHOLD,
                )
                _, rep = pipe.fit_and_evaluate(train_lots, val_lots, test_lots)
                last_pipe = pipe
                last_report = rep
                recalls.append(rep.harmful_recall)
                fars.append(rep.false_alarm_rate)
                f1s.append(rep.harmful_f1)
                pr_aucs.append(rep.pr_auc)
                if rep.avg_ttd_trays is not None:
                    ttds.append(rep.avg_ttd_trays)

            cell_res = SweepCellResult(
                model_type=mtype,
                difficulty=diff_str,
                camera_quality=qual,
                recall_mean=float(np.mean(recalls)),
                recall_std=float(np.std(recalls)),
                far_mean=float(np.mean(fars)),
                far_std=float(np.std(fars)),
                f1_mean=float(np.mean(f1s)),
                pr_auc_mean=float(np.mean(pr_aucs)),
                avg_ttd_trays=float(np.mean(ttds)) if ttds else None,
            )
            sweep_results.append(cell_res)
            print(
                f"[Module 3] {mtype:18s} | {diff_str:6s} q={qual:.2f} | "
                f"Recall={cell_res.recall_mean:.3f} FAR={cell_res.far_mean:.3f} "
                f"PR-AUC={cell_res.pr_auc_mean:.3f} TTD={cell_res.avg_ttd_trays}"
            )

            # Capture PR curve, featured report, and inference checkpoint from the representative cell
            if last_report is not None and qual == rep_qual:
                y_true = np.concatenate([
                    (lot.labels == int(DispositionClass.HARMFUL_EXCURSION)).astype(int)
                    for lot in test_lots
                ])
                y_score = np.concatenate([
                    np.array(last_report.per_lot_scores[lot.lot_id], dtype=np.float32)
                    for lot in test_lots
                ])
                pr_curves[mtype] = (y_true, y_score)
                model_reports[mtype] = last_report

                if mtype == MODELS_TO_RUN[-1] and last_pipe is not None:
                    featured_report = last_report
                    exc_lot = next((l for l in test_lots if l.excursion_start_idx is not None), test_lots[0])
                    featured_lot_id = exc_lot.lot_id
                    featured_excursion_start = exc_lot.excursion_start_idx
                    save_model_checkpoint(last_pipe, CHECKPOINT_PATH)

    eval_payload = {
        "sweep_results": sweep_results,
        "pr_curves": pr_curves,
        "featured_report": featured_report,
        "model_reports": model_reports,
        "featured_lot_id": featured_lot_id,
        "featured_excursion_start": featured_excursion_start,
        "plot_difficulty": DIFFICULTIES[0].value,
    }
    with open(EVAL_CACHE_PATH, "wb") as f:
        pickle.dump(eval_payload, f)
    print(f"[Module 3] Saved evaluation results -> {EVAL_CACHE_PATH}")
    return eval_payload


# ==============================================================================
# MODULE 4: REPORTING & VISUALS
# ==============================================================================
def run_reporting(eval_payload: Optional[Dict] = None) -> None:
    if eval_payload is None:
        if not EVAL_CACHE_PATH.exists():
            raise FileNotFoundError(f"Missing {EVAL_CACHE_PATH}. Run Module 3 first.")
        with open(EVAL_CACHE_PATH, "rb") as f:
            eval_payload = pickle.load(f)

    if not isinstance(eval_payload, dict):
        raise ValueError("Evaluation results must be a mapping.")

    rep = eval_payload["featured_report"]
    lot_id = eval_payload["featured_lot_id"]
    if rep is None or lot_id is None:
        raise ValueError(
            "Evaluation results do not contain a featured report and lot; "
            "run Module 3 with at least one valid model and lot cell first."
        )

    # Older caches only hold the featured model's report
    model_reports = eval_payload.get("model_reports") or {rep.model_type: rep}

    reporter = ReportingPipeline(REPORTS_DIR)
    bundle = reporter.generate_full_report(
        model_name=list(model_reports),
        raw_cm={m: r.confusion_matrix for m, r in model_reports.items()},
        norm_cm={m: r.normalized_cm for m, r in model_reports.items()},
        sample_lot_id=lot_id,
        sample_lot_scores={m: r.per_lot_scores[lot_id] for m, r in model_reports.items()},
        sample_excursion_start=eval_payload["featured_excursion_start"],
        threshold=rep.threshold,
        pr_curves=eval_payload["pr_curves"],
        sweep_results=eval_payload["sweep_results"],
        sweep_plot_difficulty=eval_payload["plot_difficulty"],
    )
    print(f"\n[Module 4] Generated report bundle in {bundle.output_dir}:")
    for k, path in bundle.saved_files.items():
        print(f"  {k:20s} -> {path.name}")


# ==============================================================================
# MASTER ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    lots_data = None
    eval_data = None

    if RUN_MODULE_1_TRAY_GEN or RUN_MODULE_2_EXTRACTOR:
        lots_data = run_generation_and_extraction()

    if RUN_MODULE_3_DECISION:
        eval_data = run_decision_engine(lots_data)

    if RUN_MODULE_4_REPORTING:
        run_reporting(eval_data)