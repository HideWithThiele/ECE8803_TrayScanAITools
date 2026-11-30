from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from TrayDetailExtractor.schemas import RegistrationResult
from TrayGenerator.schemas import TrayLimits


class Stage1Registrar:
    """Locates the 4 corner fiducials, warps trays to canonical coordinates, and logs macro warpage."""

    def __init__(self, limits: TrayLimits) -> None:
        self.limits = limits
        self._fid_template = self._build_fiducial_template()

    def run(self, incoming: np.ndarray, outgoing: np.ndarray) -> RegistrationResult:
        lim = self.limits
        nom_corners = self._nominal_fiducial_centers()

        inc_pts = self._detect_fiducials(incoming, nom_corners)
        out_pts = self._detect_fiducials(outgoing, nom_corners)

        dst = np.array(nom_corners, dtype=np.float32)
        H_inc = cv2.getPerspectiveTransform(np.array(inc_pts, dtype=np.float32), dst)
        H_out = cv2.getPerspectiveTransform(np.array(out_pts, dtype=np.float32), dst)

        inc_aligned = cv2.warpPerspective(
            incoming, H_inc, (lim.img_width, lim.img_height), flags=cv2.INTER_LINEAR
        )
        out_aligned = cv2.warpPerspective(
            outgoing, H_out, (lim.img_width, lim.img_height), flags=cv2.INTER_LINEAR
        )

        warpage = tuple(
            (float(ox - nx), float(oy - ny))
            for (ox, oy), (nx, ny) in zip(out_pts, nom_corners)
        )
        mean_mag = float(np.mean([np.hypot(dx, dy) for dx, dy in warpage]))

        return RegistrationResult(
            incoming_aligned=inc_aligned,
            outgoing_aligned=out_aligned,
            incoming_fiducials_px=inc_pts,
            outgoing_fiducials_px=out_pts,
            macro_warpage_px=warpage,
            mean_warpage_mag=mean_mag,
        )

    def _nominal_fiducial_centers(self) -> Tuple[Tuple[float, float], ...]:
        lim = self.limits
        x0, y0 = lim.frame_x_px, lim.frame_y_px
        x1, y1 = lim.img_width - lim.frame_x_px, lim.img_height - lim.frame_y_px
        half = lim.fiducial_size_px / 2.0
        return (
            (x0 + half, y0 + half),  # TL
            (x1 - half, y0 + half),  # TR
            (x0 + half, y1 - half),  # BL
            (x1 - half, y1 - half),  # BR
        )

    def _build_fiducial_template(self) -> np.ndarray:
        f = self.limits.fiducial_size_px
        pad = 6
        tmpl = np.full((f + 2 * pad, f + 2 * pad), 220.0, dtype=np.float32)
        cv2.rectangle(tmpl, (pad, pad), (pad + f - 1, pad + f - 1), 140.0, -1)
        cv2.rectangle(tmpl, (pad, pad), (pad + f - 1, pad + f - 1), 60.0, 1)
        return tmpl

    def _detect_fiducials(
        self, img: np.ndarray, nom_corners: Tuple[Tuple[float, float], ...]
    ) -> Tuple[Tuple[float, float], ...]:
        h, w = img.shape[:2]
        th, tw = self._fid_template.shape
        search_rad = 45
        detected: List[Tuple[float, float]] = []

        img_f = img.astype(np.float32)
        for nx, ny in nom_corners:
            x0, y0 = max(0, int(nx - search_rad)), max(0, int(ny - search_rad))
            x1, y1 = min(w, int(nx + search_rad)), min(h, int(ny + search_rad))

            roi = img_f[y0:y1, x0:x1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                detected.append((nx, ny))
                continue

            res = cv2.matchTemplate(roi, self._fid_template, cv2.TM_CCOEFF_NORMED)
            _, _, _, max_loc = cv2.minMaxLoc(res)
            detected.append((float(x0 + max_loc[0] + tw / 2.0), float(y0 + max_loc[1] + th / 2.0)))

        return tuple(detected)