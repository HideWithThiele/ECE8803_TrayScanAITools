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

    # Incoming-vs-golden comparison: ignore benign die placement/presence variation and media bump texture
    INCOMING_SMOOTH_SIGMA = 2.5
    ILLUM_MATCH_SIGMA = 50.0
    DIE_EDGE_BAND_PX = 16   # Masked inside each die edge
    DIE_EDGE_OUTER_PX = 8   # Masked outside each die edge (covers benign pick-and-place offset)

    def __init__(self, limits: TrayLimits) -> None:
        self.limits = limits
        self._inner_mask = self._build_inner_media_mask()
        self._street_mask = self._build_street_mask()

    def run(
        self,
        inc_aligned: np.ndarray,
        out_aligned: np.ndarray,
        golden_img: Optional[np.ndarray] = None,
        inc_golden_aligned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        inc_norm = self._normalize_illumination(inc_aligned)
        out_norm = self._normalize_illumination(out_aligned)

        signed_diff_map = (out_norm - inc_norm) * self._inner_mask
        diff_map = np.abs(signed_diff_map)

        incoming_map: Optional[np.ndarray] = None
        if golden_img is not None:
            # Incoming is compared to golden in the golden's frame, with illumination matched on bare media
            inc_g = inc_golden_aligned if inc_golden_aligned is not None else inc_aligned
            gold = golden_img.astype(np.float32)
            inc_corr = self._match_illumination(inc_g, gold)
            sigma = self.INCOMING_SMOOTH_SIGMA
            smooth_diff = cv2.GaussianBlur(inc_corr, (0, 0), sigma) - cv2.GaussianBlur(gold, (0, 0), sigma)
            incoming_map = np.abs(smooth_diff) * self._inner_mask * self._incoming_valid_mask(inc_g)

        return diff_map, signed_diff_map, incoming_map, inc_norm, out_norm

    def _match_illumination(self, img: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Divides out the smooth multiplicative illumination ratio estimated on bare media (streets) only."""
        m = self._street_mask
        s = self.ILLUM_MATCH_SIGMA
        num = cv2.GaussianBlur(img.astype(np.float32) * m, (0, 0), s)
        den = cv2.GaussianBlur(ref.astype(np.float32) * m, (0, 0), s)
        ratio = np.clip(num / np.maximum(den, 1e-3), 0.5, 1.5)
        return img.astype(np.float32) / ratio

    def _build_street_mask(self) -> np.ndarray:
        """Bare-media pixels: inside the frame and outside every die footprint (plus placement margin)."""
        lim = self.limits
        mask = self._inner_mask.copy()
        half = lim.die_size_px // 2 + self.DIE_EDGE_OUTER_PX
        for r in range(lim.rows):
            for c in range(lim.cols):
                cx = int(round(lim.frame_x_px + lim.street_x_px * (c + 1) + lim.die_size_px * (c + 0.5)))
                cy = int(round(lim.frame_y_px + lim.street_y_px * (r + 1) + lim.die_size_px * (r + 0.5)))
                mask[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half] = 0.0
        return mask

    def _incoming_valid_mask(self, inc_aligned: np.ndarray) -> np.ndarray:
        """Zeroes unpopulated pockets and die-edge bands, where the golden tray legitimately differs."""
        lim = self.limits
        mask = np.ones(inc_aligned.shape[:2], dtype=np.float32)
        half = lim.die_size_px // 2
        band = self.DIE_EDGE_BAND_PX
        outer = self.DIE_EDGE_OUTER_PX
        h, w = mask.shape

        for r in range(lim.rows):
            for c in range(lim.cols):
                if lim.use_exclusion_zone and (r, c) in lim.exclusion_sites:
                    continue
                cx = int(round(lim.frame_x_px + lim.street_x_px * (c + 1) + lim.die_size_px * (c + 0.5)))
                cy = int(round(lim.frame_y_px + lim.street_y_px * (r + 1) + lim.die_size_px * (r + 0.5)))
                x0, x1 = max(0, cx - half - outer), min(w, cx + half + outer)
                y0, y1 = max(0, cy - half - outer), min(h, cy + half + outer)

                present = float(np.mean(inc_aligned[cy - half : cy + half, cx - half : cx + half])) < self.DIE_PRESENT_MAX_MEAN
                if not present:
                    mask[y0:y1, x0:x1] = 0.0
                    continue

                inner = mask[y0:y1, x0:x1].copy()
                mask[y0:y1, x0:x1] = 0.0
                ix0, ix1 = max(0, cx - half + band), min(w, cx + half - band)
                iy0, iy1 = max(0, cy - half + band), min(h, cy + half - band)
                mask[iy0:iy1, ix0:ix1] = inner[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
        return mask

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