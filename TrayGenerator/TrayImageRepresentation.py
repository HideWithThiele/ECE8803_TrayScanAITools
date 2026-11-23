from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from TrayGenCore import DefectRecord, DefectType, TrayGenerator, TrayState
from TrayLimitsAttributes import CameraDegradationConfig, TrayLimits


class TrayImageGenerator:
    """Renders TrayState objects into synthetic camera images."""

    def __init__(self, limits: Optional[TrayLimits] = None) -> None:
        self.limits = limits or TrayLimits()
        self._base_die_patch = self._build_base_die_patch()
        self._base_bump_tile = self._build_bump_tile()

    def _build_bump_tile(self) -> np.ndarray:
        """Creates a single 10x10 px shaded white tacky media bump."""
        p = self.limits.bump_pitch_px
        y, x = np.mgrid[0:p, 0:p].astype(np.float32)
        c = (p - 1) / 2.0
        r = np.sqrt((x - c) ** 2 + (y - c) ** 2) / (p * 0.5)

        # Base off-white tacky media (~236) with subtle directional shading
        tile = np.full((p, p), 236.0, dtype=np.float32)
        bump_mask = np.clip(1.0 - r, 0.0, 1.0)
        # Top-left highlight, bottom-right soft shadow
        directional = -((x - c) + (y - c)) / (p * 0.7)
        tile += bump_mask * (10.0 * directional + 4.0)
        tile = np.clip(tile, 200, 250)
        return np.repeat(tile[:, :, None], 3, axis=2)

    def _build_base_die_patch(self) -> np.ndarray:
        """Creates a patterned silicon die patch (BGR float32)."""
        s = self.limits.die_size_px
        # Metallic blue-grey silicon base (BGR)
        patch = np.zeros((s, s, 3), dtype=np.float32)
        patch[:, :, 0] = 175.0  # B
        patch[:, :, 1] = 152.0  # G
        patch[:, :, 2] = 135.0  # R

        # Subtle lithographic micro-grid patterning
        for i in range(12, s - 12, 12):
            patch[i, 10 : s - 10, :] -= 8.0
            patch[10 : s - 10, i, :] -= 6.0

        # Faint metallic bond-pad ring near die perimeter
        pad_margin = 6
        patch[pad_margin : pad_margin + 3, pad_margin : s - pad_margin] += 18.0
        patch[s - pad_margin - 3 : s - pad_margin, pad_margin : s - pad_margin] += 18.0
        patch[pad_margin : s - pad_margin, pad_margin : pad_margin + 3] += 18.0
        patch[pad_margin : s - pad_margin, s - pad_margin - 3 : s - pad_margin] += 18.0

        # Crisp dark silicon edge bevel
        cv2.rectangle(patch, (0, 0), (s - 1, s - 1), (85.0, 75.0, 68.0), 2)
        return np.clip(patch, 0, 255)

    def render(
        self,
        tray: TrayState,
        degradation: Optional[CameraDegradationConfig] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        lim = self.limits
        deg = degradation or CameraDegradationConfig()

        # 1. Extruded black plastic outer tray frame
        canvas = np.full((lim.img_height, lim.img_width, 3), 34.0, dtype=np.float32)

        # 2. Inner white tacky media filled with 10x10 bump pattern
        x0, y0 = lim.frame_x_px, lim.frame_y_px
        x1, y1 = lim.img_width - lim.frame_x_px, lim.img_height - lim.frame_y_px
        media_w, media_h = x1 - x0, y1 - y0

        reps_y = int(np.ceil(media_h / lim.bump_pitch_px))
        reps_x = int(np.ceil(media_w / lim.bump_pitch_px))
        tiled_media = np.tile(self._base_bump_tile, (reps_y, reps_x, 1))
        canvas[y0:y1, x0:x1] = tiled_media[:media_h, :media_w]

        # Subtle inner border between plastic frame and tacky media
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (70.0, 70.0, 70.0), 2)

        # 3. Four grey alignment fiducials at the corners of the inner white rect
        f = lim.fiducial_size_px
        fid_corners = [
            (x0, y0),
            (x1 - f, y0),
            (x0, y1 - f),
            (x1 - f, y1 - f),
        ]
        for fx, fy in fid_corners:
            cv2.rectangle(canvas, (fx, fy), (fx + f, fy + f), (140.0, 140.0, 140.0), -1)
            cv2.rectangle(canvas, (fx, fy), (fx + f, fy + f), (60.0, 60.0, 60.0), 1)

        # 4. Composite all present silicon die with benign or shifted transforms
        for r in range(lim.rows):
            for c in range(lim.cols):
                site = tray.sites[r][c]
                if not site.present:
                    continue
                cx, cy = tray.nominal_site_center(r, c)
                self._paste_rotated_die(
                    canvas,
                    cx + site.dx_px,
                    cy + site.dy_px,
                    site.dtheta_deg,
                )

        # 5. Render surface burns and foreign material defects
        for defect in tray.defects:
            if defect.defect_type == DefectType.BURN:
                self._draw_burn(canvas, defect, rng)
            elif defect.defect_type == DefectType.FOREIGN_MATERIAL:
                self._draw_fm(canvas, defect, rng)

        # 6. Apply Camera / Signal-Processing Degradation
        canvas = self._apply_degradation(canvas, deg, rng)
        return np.clip(canvas, 0, 255).astype(np.uint8)

    def _paste_rotated_die(
        self, canvas: np.ndarray, cx: float, cy: float, angle_deg: float
    ) -> None:
        s = self.limits.die_size_px
        pad = 30
        box = s + 2 * pad
        padded = np.zeros((box, box, 3), dtype=np.float32)
        mask = np.zeros((box, box), dtype=np.float32)

        padded[pad : pad + s, pad : pad + s] = self._base_die_patch
        mask[pad : pad + s, pad : pad + s] = 1.0

        M = cv2.getRotationMatrix2D((box / 2.0, box / 2.0), angle_deg, 1.0)
        rot_die = cv2.warpAffine(padded, M, (box, box), flags=cv2.INTER_LINEAR)
        rot_mask = cv2.warpAffine(mask, M, (box, box), flags=cv2.INTER_LINEAR)

        x_start = int(round(cx - box / 2.0))
        y_start = int(round(cy - box / 2.0))
        x_end, y_end = x_start + box, y_start + box

        # Clip to canvas bounds safely
        cx0, cy0 = max(0, x_start), max(0, y_start)
        cx1 = min(canvas.shape[1], x_end)
        cy1 = min(canvas.shape[0], y_end)

        px0, py0 = cx0 - x_start, cy0 - y_start
        px1, py1 = px0 + (cx1 - cx0), py0 + (cy1 - cy0)

        alpha = rot_mask[py0:py1, px0:px1, None]
        canvas[cy0:cy1, cx0:cx1] = (
            alpha * rot_die[py0:py1, px0:px1] + (1.0 - alpha) * canvas[cy0:cy1, cx0:cx1]
        )

    def _draw_burn(
        self, canvas: np.ndarray, defect: DefectRecord, rng: np.random.Generator
    ) -> None:
        """Multiplicative organic burn mark with charred center and brownish halo."""
        rad = max(6, int(defect.radius_px))
        size = rad * 4 + 1
        y, x = np.mgrid[0:size, 0:size].astype(np.float32) - (size // 2)
        dist = np.sqrt(x**2 + y**2) / rad

        # Organic noise perturbation
        noise = rng.normal(1.0, 0.25, (size // 4 + 1, size // 4 + 1)).astype(np.float32)
        noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        falloff = np.exp(-1.4 * (dist * np.clip(noise, 0.5, 1.6)) ** 2) * defect.severity

        # Multiplicative darkening (stronger in B/G channels to leave a warm scorch halo)
        cx, cy = int(round(defect.x_px)), int(round(defect.y_px))
        x0, y0 = max(0, cx - size // 2), max(0, cy - size // 2)
        x1, y1 = min(canvas.shape[1], cx + size // 2 + 1), min(canvas.shape[0], cy + size // 2 + 1)

        fx0, fy0 = x0 - (cx - size // 2), y0 - (cy - size // 2)
        f_crop = falloff[fy0 : fy0 + (y1 - y0), fx0 : fx0 + (x1 - x0)]

        canvas[y0:y1, x0:x1, 0] *= 1.0 - 0.85 * f_crop  # B
        canvas[y0:y1, x0:x1, 1] *= 1.0 - 0.78 * f_crop  # G
        canvas[y0:y1, x0:x1, 2] *= 1.0 - 0.65 * f_crop  # R

    def _draw_fm(
        self, canvas: np.ndarray, defect: DefectRecord, rng: np.random.Generator
    ) -> None:
        """Irregular foreign material particle or fiber."""
        cx, cy = int(round(defect.x_px)), int(round(defect.y_px))
        rad = max(3, int(defect.radius_px))
        num_pts = int(rng.integers(5, 10))
        angles = np.sort(rng.uniform(0, 2 * np.pi, num_pts))
        radii = rng.uniform(0.45 * rad, 1.15 * rad, num_pts)

        pts = np.stack(
            [cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1
        ).astype(np.int32)

        # Dark metallic/organic particle color
        shade = float(rng.uniform(25.0, 95.0))
        cv2.fillPoly(canvas, [pts], (shade, shade * 0.95, shade * 0.9))

    def _apply_degradation(
        self,
        img: np.ndarray,
        deg: CameraDegradationConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        h, w = img.shape[:2]

        # 1. Low-frequency X-Y tray warpage
        if deg.warpage_px > 0:
            grid_h, grid_w = 12, 6
            dx_low = rng.uniform(-deg.warpage_px, deg.warpage_px, (grid_h, grid_w)).astype(np.float32)
            dy_low = rng.uniform(-deg.warpage_px, deg.warpage_px, (grid_h, grid_w)).astype(np.float32)
            dx = cv2.resize(dx_low, (w, h), interpolation=cv2.INTER_CUBIC)
            dy = cv2.resize(dy_low, (w, h), interpolation=cv2.INTER_CUBIC)

            map_x, map_y = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
            img = cv2.remap(
                img,
                map_x + dx,
                map_y + dy,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 2. Optical PSF blur
        if deg.blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=deg.blur_sigma)

        # 3. Vignetting + linear illumination gradient
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w / 2.0) / (w / 2.0)
        ny = (yy - h / 2.0) / (h / 2.0)
        r2 = np.clip(nx**2 + ny**2, 0.0, 2.0)
        vignette = 1.0 - deg.vignette_strength * (r2 / 2.0)
        grad = 1.0 + deg.illum_gradient * (0.6 * nx + 0.4 * ny)
        img *= (vignette * grad)[:, :, None]

        # 4. Photon shot noise (Poisson) + sensor read noise (Gaussian)
        img = np.clip(img, 0, 255)
        if deg.shot_noise_scale > 0:
            scaled = img / 255.0 * deg.shot_noise_scale
            img = rng.poisson(scaled).astype(np.float32) / deg.shot_noise_scale * 255.0
        if deg.read_noise_sigma > 0:
            img += rng.normal(0.0, deg.read_noise_sigma, img.shape).astype(np.float32)

        return img


if __name__ == "__main__":
    limits = TrayLimits()
    gen = TrayGenerator(limits)
    renderer = TrayImageGenerator(limits)

    incoming = gen.generate_incoming_tray("TRAY_0001", seed=42)
    outgoing = gen.apply_black_box_process(incoming, seed=99, process_defect_rate=0.08)

    cam_cfg = CameraDegradationConfig.from_quality(0.75)
    img_in = renderer.render(incoming, degradation=cam_cfg, seed=101)
    img_out = renderer.render(outgoing, degradation=cam_cfg, seed=102)

    cv2.imwrite("tray_0001_incoming.png", img_in)
    cv2.imwrite("tray_0001_outgoing.png", img_out)
    print(f"Saved tray_0001_incoming.png ({len(incoming.defects)} incoming defects)")
    print(f"Saved tray_0001_outgoing.png ({len(outgoing.defects)} total defects)")