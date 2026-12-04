from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from TrayDetailExtractor.schemas import RegistrationResult
from TrayGenerator.schemas import TrayLimits


class Stage1Registrar:
    """Locates the 4 corner fiducials, warps trays to canonical coordinates, and logs macro warpage."""

    DENSE_SCALE = 0.25
    DENSE_PRE_BLUR_SIGMA = 4.0
    DENSE_FLOW_SMOOTH_SIGMA = 6.0  # In downscaled pixels (24 px at full resolution)
    def __init__(self, limits: TrayLimits) -> None:
        self.limits = limits
        self._fid_templates = self._build_fiducial_templates()

    def run(self, incoming: np.ndarray, outgoing: np.ndarray) -> RegistrationResult:
        lim = self.limits
        nom_corners = self._nominal_fiducial_centers()

        inc_pts, inc_conf = self._detect_fiducials(incoming, nom_corners)
        out_pts, out_conf = self._detect_fiducials(outgoing, nom_corners)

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
            reg_confidence=min(inc_conf, out_conf),
            outgoing_refined=self.dense_align(inc_aligned, out_aligned),
        )

    def dense_align(self, ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
        """
        Non-rigid refinement of `mov` onto `ref` using a heavily smoothed optical-flow field.
        Flow runs on a low-resolution, bump-texture-suppressed copy so only tray-scale warpage is
        corrected; single-die shifts and small defects are too local to be absorbed.
        """
        h, w = ref.shape[:2]
        scale = self.DENSE_SCALE

        def prep(img: np.ndarray) -> np.ndarray:
            f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), self.DENSE_PRE_BLUR_SIGMA)
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            f = f - cv2.GaussianBlur(f, (0, 0), 15.0)
            return cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        flow = cv2.calcOpticalFlowFarneback(prep(ref), prep(mov), None, 0.5, 4, 25, 3, 5, 1.1, 0)
        flow = cv2.GaussianBlur(flow, (0, 0), self.DENSE_FLOW_SMOOTH_SIGMA)
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / scale

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(
            mov, grid_x + flow[..., 0], grid_y + flow[..., 1],
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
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

    def _build_fiducial_templates(self) -> Tuple[np.ndarray, ...]:
        """Per-corner templates: the fiducial sits flush in the tray corner, so the dark frame borders two sides."""
        f = self.limits.fiducial_size_px
        pad = 10
        size = f + 2 * pad
        templates: List[np.ndarray] = []
        for left_frame, top_frame in ((True, True), (False, True), (True, False), (False, False)):
            tmpl = np.full((size, size), 190.0, dtype=np.float32)
            if left_frame:
                tmpl[:, :pad] = 34.0
            else:
                tmpl[:, pad + f :] = 34.0
            if top_frame:
                tmpl[:pad, :] = 34.0
            else:
                tmpl[pad + f :, :] = 34.0
            cv2.rectangle(tmpl, (pad, pad), (pad + f, pad + f), 140.0, -1)
            cv2.rectangle(tmpl, (pad, pad), (pad + f, pad + f), 60.0, 1)
            templates.append(tmpl)
        return tuple(templates)

    def _detect_fiducials(
        self, img: np.ndarray, nom_corners: Tuple[Tuple[float, float], ...]
    ) -> Tuple[Tuple[Tuple[float, float], ...], float]:
        h, w = img.shape[:2]
        search_rad = 45
        detected: List[Tuple[float, float]] = []
        confidences: List[float] = []

        img_f = img.astype(np.float32)
        for (nx, ny), tmpl in zip(nom_corners, self._fid_templates):
            th, tw = tmpl.shape
            x0, y0 = max(0, int(nx - search_rad)), max(0, int(ny - search_rad))
            x1, y1 = min(w, int(nx + search_rad)), min(h, int(ny + search_rad))

            roi = img_f[y0:y1, x0:x1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                detected.append((nx, ny))
                confidences.append(0.0)
                continue

            res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, (mx, my) = cv2.minMaxLoc(res)
            confidences.append(float(max_val))

            # 1D parabolic sub-pixel refinement in X and Y
            dx_sub, dy_sub = 0.0, 0.0
            if 0 < mx < res.shape[1] - 1:
                denom = res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1]
                if abs(denom) > 1e-6:
                    dx_sub = float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
            if 0 < my < res.shape[0] - 1:
                denom = res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx]
                if abs(denom) > 1e-6:
                    dy_sub = float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))

            detected.append((float(x0 + mx + dx_sub + tw / 2.0), float(y0 + my + dy_sub + th / 2.0)))

        return tuple(detected), float(min(confidences))