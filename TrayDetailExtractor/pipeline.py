from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from schemas import ItemizedDefect, TrayInspectionResult
from dataTrayExtract import Stage1Registrar
from dataExtractCore import Stage2Detector
from dataDefectCCA import Stage3Segmenter
from dataCoordZone import Stage4FeatureExtractor
from TrayGenerator.schemas import TrayLimits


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
        missing_count, shifted_sites = self.stage2.check_die_sites(
            reg.incoming_aligned, reg.outgoing_aligned
        )
        diff_map, incoming_map = self.stage2.run(
            reg.incoming_aligned, reg.outgoing_aligned, gold_gray
        )

        # Stage 3: Segmentation
        proc_labels, proc_stats, proc_centroids = self.stage3.run(
            diff_map, reg.outgoing_aligned, self.diff_sigma_thresh
        )
        inc_seg = (
            self.stage3.run(incoming_map, reg.incoming_aligned, self.incoming_sigma_thresh)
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
        )

    @staticmethod
    def _ensure_gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


if __name__ == "__main__":
    # Adjust path if DefectEngine/ is a sibling folder of TrayGenerator/
    out_dir = Path(__file__).resolve().parent.parent / "TrayGenerator" / "output"
    img_gold = cv2.imread(str(out_dir / "tray_golden.png"), cv2.IMREAD_GRAYSCALE)
    img_in = cv2.imread(str(out_dir / "tray_0001_incoming.png"), cv2.IMREAD_GRAYSCALE)
    img_out = cv2.imread(str(out_dir / "tray_0001_outgoing.png"), cv2.IMREAD_GRAYSCALE)

    if img_in is None or img_out is None:
        print(f"Generate tray images first in {out_dir}")
    else:
        engine = DefectSeparationEngine(TrayLimits())
        result = engine.analyze_pair("TRAY_0001", img_in, img_out, golden_img=img_gold)
        print("Tray Summary Features (for RNN/GRU):")
        for k, v in result.to_tray_feature_vector().items():
            print(f"  {k}: {v:.3f}")
        print(f"\nItemized Defects Found: {len(result.defects)}")
        for d in result.defects[:10]:
            print(
                f"  [{d.estimated_origin}] {d.zone.value} site=({d.row},{d.col}) "
                f"area={d.area_px} ecc={d.eccentricity:.2f} maxI={d.max_intensity:.0f} "
                f"contrast={d.local_contrast:+.1f} grad={d.edge_gradient_mean:.1f}"
            )