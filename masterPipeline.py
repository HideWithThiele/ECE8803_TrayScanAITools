from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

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
RUN_MODULE_1_TRAY_GEN = True       # Synthetic tray generation
RUN_MODULE_2_EXTRACTOR = True      # Defect separation & 13-feature extraction
RUN_MODULE_3_DECISION = True       # Sequence model training & evaluation
RUN_MODULE_4_REPORTING = True      # 300 DPI plots & CSV/MD/LaTeX tables

# "FULL"    -> Writes golden/incoming/outgoing PNGs + manifests to disk (debug / figures)
# "PARTIAL" -> Streams images in RAM only, discards PNGs immediately after extraction
GEN_RUN_MODE = "PARTIAL"           # "FULL" or "PARTIAL"

# TBD
RUN_OPTUNA_TUNING = True
OPTUNA_TRIALS = 20

# ==============================================================================
# EXPERIMENT CONFIGURATION (Keep small for local smoke tests; scale up on Colab)
# ==============================================================================
NUM_LOTS_PER_CELL = 12             # Lots per (Difficulty, Camera Quality) cell
TRAYS_PER_LOT = 20                 # Sequential trays per lot
DIFFICULTIES = [DifficultyLevel.HARD]   # EASY, MEDIUM, HARD
CAMERA_QUALITIES = [0.9, 0.6, 0.3]
MODELS_TO_RUN = ["mlp_baseline", "gru", "transformer_gru_ae"]

EPOCHS = 15
BATCH_SIZE = 8
SEEDS = [42]                       # Add more seeds (e.g., [42, 43, 44]) for Colab error bars
HARMFUL_THRESHOLD = 0.50

# Paths (all artifacts live under ./run_outputs/)
ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "run_outputs"
IMAGES_DIR = OUTPUT_DIR / "images"
REPORTS_DIR = OUTPUT_DIR / "reports"
MANIFEST_PATH = IMAGES_DIR / "manifests.json"
LOTS_CACHE_PATH = OUTPUT_DIR / "lots_dataset.pkl"
FEATURES_PARQUET_PATH = OUTPUT_DIR / "tray_features.parquet"
EVAL_CACHE_PATH = OUTPUT_DIR / "eval_results.pkl"
BEST_PARAMS_PATH = OUTPUT_DIR / "best_hyperparameters.json"
CHECKPOINT_PATH = OUTPUT_DIR / "trained_model.pt"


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


def _read_grayscale_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return image


# ==============================================================================
# MODULE 1 & MODULE 2: GENERATION + FEATURE EXTRACTION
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
        print(f"[Module 2 Standalone] Loading saved PNGs from {IMAGES_DIR}...")
        engine = DefectSeparationEngine(limits)
        img_golden = _read_grayscale_image(IMAGES_DIR / "tray_golden.png")
        manifests = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        lots_by_cell: Dict[Tuple[str, float], List[LotRecord]] = {}
        flat_rows: List[Dict] = []

        for lot_meta in manifests:
            cell_key = (lot_meta["difficulty"], float(lot_meta["camera_quality"]))
            feats_list, labels_list = [], []

            for tray_meta in lot_meta["trays"]:
                img_in = _read_grayscale_image(IMAGES_DIR / tray_meta["in_file"])
                img_out = _read_grayscale_image(IMAGES_DIR / tray_meta["out_file"])
                res = engine.analyze_pair(tray_meta["tray_id"], img_in, img_out, golden_img=img_golden)
                vec = res.to_tray_feature_vector()

                feats_list.append([vec[k] for k in FEATURE_NAMES])
                labels_list.append(int(tray_meta["label"]))
                flat_rows.append({**vec, "tray_id": tray_meta["tray_id"], "lot_id": lot_meta["lot_id"]})

            lot_rec = LotRecord(
                lot_id=lot_meta["lot_id"],
                features=np.array(feats_list, dtype=np.float32),
                labels=np.array(labels_list, dtype=np.int64),
                excursion_start_idx=lot_meta["excursion_start_idx"],
            )
            lots_by_cell.setdefault(cell_key, []).append(lot_rec)

        _save_extracted_datasets(lots_by_cell, flat_rows)
        return lots_by_cell

    # ------------------------------------------------------------------
    # Module 1 Active (either Standalone or Chained with Module 2)
    # ------------------------------------------------------------------
    save_pngs = (GEN_RUN_MODE.upper() == "FULL") or (not RUN_MODULE_2_EXTRACTOR)
    if not RUN_MODULE_2_EXTRACTOR and GEN_RUN_MODE.upper() == "PARTIAL":
        print("[Notice] Module 1 is running standalone; forcing PNG disk save so Module 2 can read them later.")

    gen = TrayGeneratorPipeline(limits)
    engine = DefectSeparationEngine(limits) if RUN_MODULE_2_EXTRACTOR else None

    _, img_golden = gen.generate_golden()
    if save_pngs:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGES_DIR / "tray_golden.png"), img_golden)

    lots_by_cell: Dict[Tuple[str, float], List[LotRecord]] = {}
    flat_rows: List[Dict] = []
    manifests: List[Dict] = []
    global_seed = 1000

    for diff in DIFFICULTIES:
        for qual in CAMERA_QUALITIES:
            cell_key = (diff.value, float(qual))
            cam_cfg = CameraDegradationConfig.from_quality(qual)
            print(f"\n[Gen/Extract] Cell difficulty={diff.value}, quality={qual:.2f} (mode={GEN_RUN_MODE})")

            for lot_idx in range(NUM_LOTS_PER_CELL):
                lot_id = f"LOT_{diff.value}_q{int(qual*100)}_{lot_idx:03d}"
                rng = np.random.default_rng(global_seed)
                is_excursion_lot = (lot_idx % 2 == 1)
                excursion_start = int(rng.integers(5, max(6, TRAYS_PER_LOT // 2))) if is_excursion_lot else None

                feats_list, labels_list = [], []
                tray_manifest_entries = []

                for t in range(TRAYS_PER_LOT):
                    tray_id = f"{lot_id}_T{t:02d}"
                    media_age = float(t / max(1, TRAYS_PER_LOT - 1))  # Progressive media tackiness wear

                    inc = gen.stage1.generate_incoming(
                        tray_id=tray_id,
                        seed=global_seed,
                        media_age=media_age,
                        difficulty=diff,
                    )
                    if is_excursion_lot and excursion_start is not None and t >= excursion_start:
                        out = gen.stage1.apply_black_box(inc, seed=global_seed + 1, difficulty=diff)
                    else:
                        out = make_healthy_outgoing(inc)

                    img_in = gen.render_tray(inc, degradation=cam_cfg, seed=global_seed + 2)
                    img_out = gen.render_tray(out, degradation=cam_cfg, seed=global_seed + 3)
                    global_seed += 10

                    label = int(label_tray_disposition(inc, out, limits))

                    if save_pngs:
                        in_name = f"{tray_id}_in.png"
                        out_name = f"{tray_id}_out.png"
                        cv2.imwrite(str(IMAGES_DIR / in_name), img_in)
                        cv2.imwrite(str(IMAGES_DIR / out_name), img_out)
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

                if save_pngs:
                    manifests.append(
                        {
                            "lot_id": lot_id,
                            "difficulty": diff.value,
                            "camera_quality": qual,
                            "excursion_start_idx": excursion_start,
                            "trays": tray_manifest_entries,
                        }
                    )

                if engine is not None:
                    lot_rec = LotRecord(
                        lot_id=lot_id,
                        features=np.array(feats_list, dtype=np.float32),
                        labels=np.array(labels_list, dtype=np.int64),
                        excursion_start_idx=excursion_start,
                    )
                    lots_by_cell.setdefault(cell_key, []).append(lot_rec)

    if save_pngs:
        MANIFEST_PATH.write_text(json.dumps(manifests, indent=2), encoding="utf-8")
        print(f"[Module 1] Saved PNGs and manifest -> {MANIFEST_PATH}")

    if engine is not None:
        _save_extracted_datasets(lots_by_cell, flat_rows)

    return lots_by_cell


def _save_extracted_datasets(
    lots_by_cell: Dict[Tuple[str, float], List[LotRecord]], flat_rows: List[Dict]
) -> None:
    with open(LOTS_CACHE_PATH, "wb") as f:
        pickle.dump(lots_by_cell, f)
    pd.DataFrame(flat_rows).to_parquet(FEATURES_PARQUET_PATH, index=False)
    print(f"[Module 2] Saved {len(flat_rows)} tray feature rows -> {FEATURES_PARQUET_PATH}")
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

    reporter = ReportingPipeline(REPORTS_DIR)
    bundle = reporter.generate_full_report(
        model_name=rep.model_type,
        raw_cm=rep.confusion_matrix,
        norm_cm=rep.normalized_cm,
        sample_lot_id=lot_id,
        sample_lot_scores=rep.per_lot_scores[lot_id],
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