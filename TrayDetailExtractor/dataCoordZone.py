from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from TrayDetailExtractor.schemas import ItemizedDefect, TrayZone
from TrayGenerator.schemas import TrayLimits


class Stage4FeatureExtractor:
    """Attaches spatial coordinates/zones and computes morphology & monochrome physics features."""

    def __init__(self, limits: TrayLimits) -> None:
        self.limits = limits

    def run(
        self,
        labels: np.ndarray,
        stats: np.ndarray,
        centroids: np.ndarray,
        src_img: np.ndarray,
        diff_map: np.ndarray,
        incoming_map: Optional[np.ndarray],
        macro_warpage: Tuple[Tuple[float, float], ...],
        origin: str,
        start_id: int = 0,
        signed_diff_map: Optional[np.ndarray] = None,
    ) -> List[ItemizedDefect]:
        src_f = src_img.astype(np.float32)
        gx = cv2.Sobel(src_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(src_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)

        defects: List[ItemizedDefect] = []
        h, w = src_img.shape[:2]

        for lbl in range(1, stats.shape[0]):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

            roi_mask = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8)
            blob_pixels = src_f[y : y + bh, x : x + bw][roi_mask == 1]

            rx0, ry0 = max(0, x - 6), max(0, y - 6)
            rx1, ry1 = min(w, x + bw + 6), min(h, y + bh + 6)
            bg_pixels = src_f[ry0:ry1, rx0:rx1][labels[ry0:ry1, rx0:rx1] != lbl]
            bg_mean = float(np.mean(bg_pixels)) if bg_pixels.size > 0 else float(np.mean(blob_pixels))

            mean_i = float(np.mean(blob_pixels))
            zone, row, col, u_loc, v_loc = self._locate_zone_and_site(cx, cy)

            defects.append(
                ItemizedDefect(
                    defect_id=start_id + len(defects),
                    estimated_origin=origin,
                    zone=zone,
                    row=row,
                    col=col,
                    x_px=cx,
                    y_px=cy,
                    u_local=u_loc,
                    v_local=v_loc,
                    area_px=area,
                    bbox_w=bw,
                    bbox_h=bh,
                    aspect_ratio=float(max(bw, bh) / max(1, min(bw, bh))),
                    eccentricity=self._compute_eccentricity(roi_mask),
                    solidity=self._compute_solidity(roi_mask, area),
                    mean_intensity=mean_i,
                    max_intensity=float(np.max(blob_pixels)),
                    min_intensity=float(np.min(blob_pixels)),
                    std_intensity=float(np.std(blob_pixels)),
                    local_contrast=mean_i - bg_mean,
                    edge_gradient_mean=float(np.mean(grad_mag[y : y + bh, x : x + bw][roi_mask == 1])),
                    diff_score=float(np.mean(diff_map[y : y + bh, x : x + bw][roi_mask == 1])),
                    incoming_score=(
                        float(np.mean(incoming_map[y : y + bh, x : x + bw][roi_mask == 1]))
                        if incoming_map is not None
                        else 0.0
                    ),
                    macro_warpage_at_xy=self._interpolate_warpage(cx, cy, macro_warpage),
                    signed_diff_score=(
                        float(np.mean(signed_diff_map[y : y + bh, x : x + bw][roi_mask == 1]))
                        if signed_diff_map is not None
                        else 0.0
                    ),
                )
            )

        return defects

    def _locate_zone_and_site(
        self, cx: float, cy: float
    ) -> Tuple[TrayZone, Optional[int], Optional[int], float, float]:
        lim = self.limits
        if (
            cx < lim.frame_x_px
            or cx > lim.img_width - lim.frame_x_px
            or cy < lim.frame_y_px
            or cy > lim.img_height - lim.frame_y_px
        ):
            return TrayZone.OUTER_FRAME, None, None, 0.0, 0.0

        half = lim.die_size_px / 2.0
        for r in range(lim.rows):
            for c in range(lim.cols):
                scx = lim.frame_x_px + lim.street_x_px * (c + 1) + lim.die_size_px * (c + 0.5)
                scy = lim.frame_y_px + lim.street_y_px * (r + 1) + lim.die_size_px * (r + 0.5)
                u, v = (cx - scx) / half, (cy - scy) / half
                if abs(u) <= 1.0 and abs(v) <= 1.0:
                    if lim.use_exclusion_zone and (r, c) in lim.exclusion_sites:
                        return TrayZone.EXCLUSION_ZONE, r, c, float(u), float(v)
                    if max(abs(u), abs(v)) >= 0.84:
                        return TrayZone.DIE_EDGE_BOND_PAD, r, c, float(u), float(v)
                    return TrayZone.ACTIVE_DIE, r, c, float(u), float(v)

        return TrayZone.MEDIA_STREET, None, None, 0.0, 0.0

    @staticmethod
    def _compute_eccentricity(mask: np.ndarray) -> float:
        m = cv2.moments(mask, binaryImage=True)
        if m["m00"] <= 0:
            return 0.0
        common = np.sqrt((m["mu20"] - m["mu02"]) ** 2 + 4.0 * m["mu11"] ** 2)
        lam1 = (m["mu20"] + m["mu02"] + common) / 2.0
        lam2 = max(0.0, (m["mu20"] + m["mu02"] - common) / 2.0)
        return float(np.sqrt(max(0.0, 1.0 - lam2 / lam1))) if lam1 > 1e-6 else 0.0

    @staticmethod
    def _compute_solidity(mask: np.ndarray, area: int) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 1.0
        hull_area = cv2.contourArea(cv2.convexHull(contours[0]))
        return float(min(1.0, area / max(hull_area, 1.0)))

    def _interpolate_warpage(
        self, cx: float, cy: float, fw: Tuple[Tuple[float, float], ...]
    ) -> float:
        u = np.clip(cx / self.limits.img_width, 0.0, 1.0)
        v = np.clip(cy / self.limits.img_height, 0.0, 1.0)
        dx = (
            (1 - u) * (1 - v) * fw[0][0]
            + u * (1 - v) * fw[1][0]
            + (1 - u) * v * fw[2][0]
            + u * v * fw[3][0]
        )
        dy = (
            (1 - u) * (1 - v) * fw[0][1]
            + u * (1 - v) * fw[1][1]
            + (1 - u) * v * fw[2][1]
            + u * v * fw[3][1]
        )
        return float(np.hypot(dx, dy))