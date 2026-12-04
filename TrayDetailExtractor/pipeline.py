from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


from TrayDetailExtractor.schemas import ItemizedDefect, TrayInspectionResult
from TrayDetailExtractor.dataTrayExtract import Stage1Registrar
from TrayDetailExtractor.dataExtractCore import Stage2Detector
from TrayDetailExtractor.dataDefectCCA import Stage3Segmenter
from TrayDetailExtractor.dataCoordZone import Stage4FeatureExtractor
from TrayGenerator.schemas import TrayLimits, DifficultyLevel
from TrayGenerator.pipeline import TrayGeneratorPipeline


class DefectSeparationEngine:
    """Orchestrates Stages 1–4 of the Defect Separation & Itemization Engine."""

    def __init__(
        self,
        limits: Optional[TrayLimits] = None,
        diff_sigma_thresh: float = 5.5,
        incoming_sigma_thresh: float = 6.0,
        min_blob_area: int = 4,
    ) -> None:
        self.limits = limits or TrayLimits()
        self.diff_sigma_thresh = diff_sigma_thresh
        self.incoming_sigma_thresh = incoming_sigma_thresh

        self.stage1 = Stage1Registrar(self.limits)
        self.stage2 = Stage2Detector(self.limits)
        self.stage3 = Stage3Segmenter(min_blob_area=min_blob_area)
        self.stage4 = Stage4FeatureExtractor(self.limits)

    def _mask_gross_die_defects(
        self,
        diff_map: np.ndarray,
        missing_sites: List[Tuple[int, int]],
        shifted_sites: List[Tuple[int, int, float, float]],
        pad_px: int = 12,
    ) -> np.ndarray:
        """Prevents missing/shifted die pockets from polluting surface-defect blob stats."""
        masked = diff_map.copy()
        lim = self.limits
        half = lim.die_size_px // 2 + pad_px
        h, w = masked.shape[:2]

        gross_sites = list(missing_sites) + [(r, c) for r, c, _, _ in shifted_sites]
        for r, c in gross_sites:
            cx = int(round(lim.frame_x_px + lim.street_x_px * (c + 1) + lim.die_size_px * (c + 0.5)))
            cy = int(round(lim.frame_y_px + lim.street_y_px * (r + 1) + lim.die_size_px * (r + 0.5)))
            masked[max(0, cy - half) : min(h, cy + half), max(0, cx - half) : min(w, cx + half)] = 0.0

        return masked

    def analyze_pair(
        self,
        tray_id: str,
        incoming_img: np.ndarray,
        outgoing_img: np.ndarray,
        golden_img: Optional[np.ndarray] = None,
    ) -> TrayInspectionResult:
        inc_gray = self._ensure_gray(incoming_img)
        out_gray = self._ensure_gray(outgoing_img)
        gold_gray = self._ensure_gray(golden_img) if golden_img is not None else None

        # Stage 1: Registration & macro warpage
        reg = self.stage1.run(inc_gray, out_gray)

        # Stage 2: Candidate maps & site-level telemetry
        bump_contrast = self.stage2.estimate_media_bump_contrast(reg.outgoing_aligned)
        inc_golden_aligned = (
            self.stage1.dense_align(gold_gray, reg.incoming_aligned) if gold_gray is not None else None
        )
        diff_map, signed_diff_map, incoming_map, _, _ = self.stage2.run(
            reg.incoming_aligned,
            reg.outgoing_refined if reg.outgoing_refined is not None else reg.outgoing_aligned,
            gold_gray,
            inc_golden_aligned,
        )
        missing_sites, shifted_sites = self.stage2.check_die_sites(
            reg.incoming_aligned, reg.outgoing_aligned
        )
        missing_count = len(missing_sites)

        # Mask gross die defects so Stage 3 only segments FM, burns, and shavings
        clean_diff_map = self._mask_gross_die_defects(diff_map, missing_sites, shifted_sites)

        # Stage 3: Segmentation
        proc_labels, proc_stats, proc_centroids = self.stage3.run(
            clean_diff_map, reg.outgoing_aligned, self.diff_sigma_thresh
        )
        inc_seg = (
            self.stage3.run(incoming_map, reg.incoming_aligned, self.incoming_sigma_thresh, reject_slivers=True)
            if incoming_map is not None
            else None
        )

        # Stage 4: Feature extraction & spatial attachment
        defects: List[ItemizedDefect] = self.stage4.run(
            labels=proc_labels,
            stats=proc_stats,
            centroids=proc_centroids,
            src_img=reg.outgoing_aligned,
            diff_map=diff_map,
            incoming_map=incoming_map,
            macro_warpage=reg.macro_warpage_px,
            origin="process_induced",
            start_id=0,
            signed_diff_map=signed_diff_map,
        )

        if inc_seg is not None:
            inc_labels, inc_stats, inc_centroids = inc_seg
            inc_defects = self.stage4.run(
                labels=inc_labels,
                stats=inc_stats,
                centroids=inc_centroids,
                src_img=reg.incoming_aligned,
                diff_map=diff_map,
                incoming_map=incoming_map,
                macro_warpage=reg.macro_warpage_px,
                origin="incoming",
                start_id=len(defects),
                signed_diff_map=signed_diff_map,
            )
            proc_coords = [(d.x_px, d.y_px) for d in defects]
            for d in inc_defects:
                if all(np.hypot(d.x_px - px, d.y_px - py) > 15.0 for px, py in proc_coords):
                    defects.append(d)

        return TrayInspectionResult(
            tray_id=tray_id,
            mean_warpage_mag=reg.mean_warpage_mag,
            media_bump_contrast=bump_contrast,
            missing_die_count=missing_count,
            shifted_die_sites=shifted_sites,
            defects=defects,
            reg_confidence=reg.reg_confidence,
        )

    @staticmethod
    def _ensure_gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


if __name__ == "__main__":
    GEN_RUN_MODE = "PARTIAL"  # "FULL" = save PNGs to disk + extract features | "PARTIAL" = RAM-only (no PNGs saved)
    NUM_TRAYS = 5          # Set to 1 for quick single-tray debugging
    VERBOSE_FIRST_N = 5     # Print detailed itemized defects for the first N trays

    limits = TrayLimits()
    gen = TrayGeneratorPipeline(limits)
    engine = DefectSeparationEngine(limits)

    out_dir = Path(__file__).resolve().parent.parent / "TrayGenerator" / "output" / "1"
    if GEN_RUN_MODE == "FULL":
        out_dir.mkdir(parents=True, exist_ok=True)

    _, img_golden = gen.generate_golden()
    if GEN_RUN_MODE == "FULL":
        cv2.imwrite(str(out_dir / "tray_golden.png"), img_golden)

    dataset_rows = []

    for i in range(NUM_TRAYS):
        tray_id = f"TRAY_{i + 1:04d}"
        inc, out, img_in, img_out = gen.generate_pair(
            tray_id=tray_id,
            difficulty=DifficultyLevel.HARD,
            camera_quality=0.6,
            seed=i,
        )

        # Only write PNGs to disk in FULL mode; PARTIAL keeps them in RAM and discards after extraction
        if GEN_RUN_MODE == "FULL":
            cv2.imwrite(str(out_dir / f"{tray_id.lower()}_incoming.png"), img_in)
            cv2.imwrite(str(out_dir / f"{tray_id.lower()}_outgoing.png"), img_out)

        # Extract 13-feature vector + itemized defects directly from RAM
        result = engine.analyze_pair(tray_id, img_in, img_out, golden_img=img_golden)

        row: dict[str, float | str] = {
            **result.to_tray_feature_vector(),
            "tray_id": tray_id,
            "gt_incoming_defects": float(len(inc.defects)),
            "gt_process_defects": float(
                sum(1 for d in out.defects if d.origin.value == "process_induced")
            ),
        }
        dataset_rows.append(row)

        if i < VERBOSE_FIRST_N:
            print(f"\n--- {tray_id} ({GEN_RUN_MODE} mode) ---")
            print("Tray Summary Features (for RNN/GRU):")
            for k, v in result.to_tray_feature_vector().items():
                print(f"  {k}: {v:.3f}")
            print(f"Itemized Defects Found: {len(result.defects)}")
            for d in result.defects[:10]:
                print(
                    f"  [{d.estimated_origin}] {d.zone.value} site=({d.row},{d.col}) "
                    f"area={d.area_px} ecc={d.eccentricity:.2f} maxI={d.max_intensity:.0f} "
                    f"contrast={d.local_contrast:+.1f} grad={d.edge_gradient_mean:.1f}"
                )

    print(f"\nCompleted {len(dataset_rows)} trays in {GEN_RUN_MODE} mode.")