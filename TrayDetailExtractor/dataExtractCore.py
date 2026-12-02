from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from TrayGenerator.schemas import TrayLimits


class Stage2Detector:
    """Computes illumination-normalized candidate maps, site-level shifts/missing die, and bump contrast."""

    # Raw die-site mean: silicon die sit at ~115-165, empty tacky-media pockets at ~190-232
    DIE_PRESENT_MAX_MEAN = 178.0
    SHIFT_TEMPLATE_MARGIN = 8

    def __init__(self, limits: TrayLimits) -> None:
        self.limits = limits
        self._inner_mask = self._build_inner_media_mask()

    def run(
        self,
        inc_aligned: np.ndarray,
        out_aligned: np.ndarray,
        golden_img: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        inc_norm = self._normalize_illumination(inc_aligned)
        out_norm = self._normalize_illumination(out_aligned)

        signed_diff_map = (out_norm - inc_norm) * self._inner_mask
        diff_map = np.abs(signed_diff_map)

        incoming_map: Optional[np.ndarray] = None
        if golden_img is not None:
            gold_norm = self._normalize_illumination(golden_img)
            incoming_map = np.abs(inc_norm - gold_norm) * self._inner_mask

        return diff_map, signed_diff_map, incoming_map, inc_norm, out_norm

    def check_die_sites(
        self, inc_aligned: np.ndarray, out_aligned: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, float, float]]]:
        """Detects missing/shifted die on raw aligned images (illumination normalization washes out die-vs-pocket
        contrast)."""
        lim = self.limits
        half = lim.die_size_px // 2
        pad = 24
        missing_sites: List[Tuple[int, int]] = []
        shifted_sites: List[Tuple[int, int, float, float]] = []

        for r in range(lim.rows):
            for c in range(lim.cols):
                if lim.use_exclusion_zone and (r, c) in lim.exclusion_sites:
                    continue
                cx = int(round(lim.frame_x_px + lim.street_x_px * (c + 1) + lim.die_size_px * (c + 0.5)))
                cy = int(round(lim.frame_y_px + lim.street_y_px * (r + 1) + lim.die_size_px * (r + 0.5)))

                inc_present = float(np.mean(inc_aligned[cy - half : cy + half, cx - half : cx + half])) < self.DIE_PRESENT_MAX_MEAN
                out_present = float(np.mean(out_aligned[cy - half : cy + half, cx - half : cx + half])) < self.DIE_PRESENT_MAX_MEAN

                if inc_present and not out_present:
                    missing_sites.append((r, c))
                elif inc_present and out_present:
                    # Template includes a street margin so die edges (not just flat die interior) drive the match
                    h = half + self.SHIFT_TEMPLATE_MARGIN
                    inc_patch = inc_aligned[cy - h : cy + h, cx - h : cx + h].astype(np.float32)
                    search = out_aligned[cy - h - pad : cy + h + pad, cx - h - pad : cx + h + pad].astype(np.float32)
                    if inc_patch.shape != (2 * h, 2 * h) or search.shape != (2 * h + 2 * pad, 2 * h + 2 * pad):
                        continue
                    res = cv2.matchTemplate(search, inc_patch, cv2.TM_CCOEFF_NORMED)
                    _, _, _, max_loc = cv2.minMaxLoc(res)
                    dx, dy = float(max_loc[0] - pad), float(max_loc[1] - pad)
                    if np.hypot(dx, dy) >= lim.min_shift_defect_px * 0.75:
                        shifted_sites.append((r, c, dx, dy))

        return missing_sites, shifted_sites

    def estimate_media_bump_contrast(self, img: np.ndarray) -> float:
        """Measures high-frequency bump texture std in exposed vertical streets (proxy for media_age)."""
        lim = self.limits
        y0, y1 = lim.frame_y_px + 40, lim.img_height - lim.frame_y_px - 40
        samples: List[float] = []
        for col_idx in range(lim.cols + 1):
            sx = lim.frame_x_px + col_idx * (lim.die_size_px + lim.street_x_px)
            strip = img[y0:y1, sx + 3 : sx + lim.street_x_px - 3].astype(np.float32)
            if strip.size > 0:
                hp = strip - cv2.GaussianBlur(strip, (0, 0), sigmaX=5.0)
                samples.append(float(np.std(hp)))
        return float(np.mean(samples)) if samples else 0.0

    @staticmethod
    def _normalize_illumination(img: np.ndarray) -> np.ndarray:
        f = img.astype(np.float32)
        bg = cv2.GaussianBlur(f, (0, 0), sigmaX=55.0)
        return f - bg + float(np.mean(bg))

    def _build_inner_media_mask(self) -> np.ndarray:
        lim = self.limits
        mask = np.zeros((lim.img_height, lim.img_width), dtype=np.float32)
        margin = 6
        x0, y0 = lim.frame_x_px + margin, lim.frame_y_px + margin
        x1, y1 = lim.img_width - lim.frame_x_px - margin, lim.img_height - lim.frame_y_px - margin
        mask[y0:y1, x0:x1] = 1.0

        f = lim.fiducial_size_px + 4
        mask[lim.frame_y_px : lim.frame_y_px + f, lim.frame_x_px : lim.frame_x_px + f] = 0.0
        mask[lim.frame_y_px : lim.frame_y_px + f, x1 - f : x1 + margin] = 0.0
        mask[y1 - f : y1 + margin, lim.frame_x_px : lim.frame_x_px + f] = 0.0
        mask[y1 - f : y1 + margin, x1 - f : x1 + margin] = 0.0
        return mask