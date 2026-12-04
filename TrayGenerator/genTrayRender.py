from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from TrayGenerator.schemas import (
    CameraDegradationConfig,
    DefectRecord,
    DefectType,
    TrayLimits,
    TrayState,
)


class Stage2TrayRenderer:
    """Renders a TrayState into a clean float32 monochrome canvas prior to optical degradation."""

    def __init__(self, limits: Optional[TrayLimits] = None) -> None:
        self.limits = limits or TrayLimits()
        self._base_die_patch = self._build_base_die_patch()

    def run(
        self,
        tray: TrayState,
        deg: CameraDegradationConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        lim = self.limits

        # 1. Black extruded plastic outer frame
        canvas = np.full((lim.img_height, lim.img_width), 34.0, dtype=np.float32)

        # 2. Inner white tacky media from hidden Z(x, y) topography
        x0, y0 = lim.frame_x_px, lim.frame_y_px
        x1, y1 = lim.img_width - lim.frame_x_px, lim.img_height - lim.frame_y_px
        # Media topography comes from the tray's own seed (shared by incoming/outgoing); camera noise stays per-scan
        media_rng = np.random.default_rng(tray.media_seed) if tray.media_seed is not None else rng
        canvas[y0:y1, x0:x1] = self._render_bump_media(
            y1 - y0, x1 - x0, deg, media_rng, tray.media_age
        )
        cv2.rectangle(canvas, (x0, y0), (x1, y1), 70.0, 2)

        # 3. Four grey alignment fiducials
        f = lim.fiducial_size_px
        for fx, fy in [(x0, y0), (x1 - f, y0), (x0, y1 - f), (x1 - f, y1 - f)]:
            cv2.rectangle(canvas, (fx, fy), (fx + f, fy + f), 140.0, -1)
            cv2.rectangle(canvas, (fx, fy), (fx + f, fy + f), 60.0, 1)

        # 4. Composite all present silicon die
        for r in range(lim.rows):
            for c in range(lim.cols):
                site = tray.sites[r][c]
                if not site.present:
                    continue
                cx, cy = tray.nominal_site_center(r, c)
                self._paste_rotated_die(canvas, cx + site.dx_px, cy + site.dy_px, site.dtheta_deg)

        # 5. Render defects
        for defect in tray.defects:
            if defect.defect_type == DefectType.BURN:
                self._draw_burn(canvas, defect, rng)
            elif defect.defect_type == DefectType.FOREIGN_MATERIAL:
                self._draw_fm(canvas, defect, rng)
            elif defect.defect_type == DefectType.FM_UNDER_DIE:
                self._draw_fm_under_die(canvas, defect)
            elif defect.defect_type == DefectType.METAL_SHAVING:
                self._draw_metal_shaving(canvas, defect, rng)

        return canvas

    def _build_base_die_patch(self) -> np.ndarray:
        s = self.limits.die_size_px
        patch = np.full((s, s), 152.0, dtype=np.float32)

        for i in range(12, s - 12, 12):
            patch[i, 10 : s - 10] -= 8.0
            patch[10 : s - 10, i] -= 6.0

        pad = 6
        patch[pad : pad + 3, pad : s - pad] += 18.0
        patch[s - pad - 3 : s - pad, pad : s - pad] += 18.0
        patch[pad : s - pad, pad : pad + 3] += 18.0
        patch[pad : s - pad, s - pad - 3 : s - pad] += 18.0

        cv2.rectangle(patch, (0, 0), (s - 1, s - 1), 75.0, 2)
        return np.clip(patch, 0, 255)

    def _render_bump_media(
        self,
        media_h: int,
        media_w: int,
        deg: CameraDegradationConfig,
        rng: np.random.Generator,
        media_age: float,
    ) -> np.ndarray:
        p = self.limits.bump_pitch_px
        n_rows = int(np.ceil(media_h / p))
        n_cols = int(np.ceil(media_w / p))
        age_factor = 1.0 - 0.55 * float(np.clip(media_age, 0.0, 1.0))

        y, x = np.mgrid[0:p, 0:p].astype(np.float32)
        c = (p - 1) / 2.0
        r = np.sqrt((x - c) ** 2 + (y - c) ** 2) / (p * 0.5)
        dome = np.clip(1.0 - r**2, 0.0, 1.0)
        z_bumps = np.tile(dome, (n_rows, n_cols))[:media_h, :media_w] * age_factor

        if deg.bump_height_std > 0:
            bump_scales = np.clip(
                rng.normal(1.0, deg.bump_height_std, (n_rows, n_cols)), 0.15, 1.6
            ).astype(np.float32)
            scale_map = np.repeat(np.repeat(bump_scales, p, axis=0), p, axis=1)
            z_bumps *= scale_map[:media_h, :media_w]

        if deg.topography_wave_amp > 0:
            wave_low = rng.uniform(
                -deg.topography_wave_amp, deg.topography_wave_amp, (10, 5)
            ).astype(np.float32)
            z_wave = cv2.resize(wave_low, (media_w, media_h), interpolation=cv2.INTER_CUBIC)
        else:
            z_wave = np.zeros((media_h, media_w), dtype=np.float32)

        dz_dy, dz_dx = np.gradient(z_bumps + z_wave)
        media = np.clip(234.0 - 28.0 * (0.7 * dz_dx + 0.7 * dz_dy), 190.0, 252.0)

        if deg.dof_blur_sigma > 0 and deg.topography_wave_amp > 0:
            blurred = cv2.GaussianBlur(media, (0, 0), sigmaX=deg.dof_blur_sigma)
            defocus_weight = np.clip(np.abs(z_wave) / max(deg.topography_wave_amp, 1e-5), 0.0, 1.0)
            media = (1.0 - defocus_weight) * media + defocus_weight * blurred

        return media

    def _paste_rotated_die(
        self, canvas: np.ndarray, cx: float, cy: float, angle_deg: float
    ) -> None:
        s = self.limits.die_size_px
        pad = 30
        box = s + 2 * pad
        padded = np.zeros((box, box), dtype=np.float32)
        mask = np.zeros((box, box), dtype=np.float32)

        padded[pad : pad + s, pad : pad + s] = self._base_die_patch
        mask[pad : pad + s, pad : pad + s] = 1.0

        M = cv2.getRotationMatrix2D((box / 2.0, box / 2.0), angle_deg, 1.0)
        rot_die = cv2.warpAffine(padded, M, (box, box), flags=cv2.INTER_LINEAR)
        rot_mask = cv2.warpAffine(mask, M, (box, box), flags=cv2.INTER_LINEAR)

        x_start, y_start = int(round(cx - box / 2.0)), int(round(cy - box / 2.0))
        cx0, cy0 = max(0, x_start), max(0, y_start)
        cx1, cy1 = min(canvas.shape[1], x_start + box), min(canvas.shape[0], y_start + box)

        px0, py0 = cx0 - x_start, cy0 - y_start
        px1, py1 = px0 + (cx1 - cx0), py0 + (cy1 - cy0)

        alpha = rot_mask[py0:py1, px0:px1]
        canvas[cy0:cy1, cx0:cx1] = (
            alpha * rot_die[py0:py1, px0:px1] + (1.0 - alpha) * canvas[cy0:cy1, cx0:cx1]
        )

    def _draw_burn(
        self, canvas: np.ndarray, defect: DefectRecord, rng: np.random.Generator
    ) -> None:
        rad = max(6, int(defect.radius_px))
        size = rad * 4 + 1
        y, x = np.mgrid[0:size, 0:size].astype(np.float32) - (size // 2)
        dist = np.sqrt(x**2 + y**2) / rad

        noise = rng.normal(1.0, 0.25, (size // 4 + 1, size // 4 + 1)).astype(np.float32)
        noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        falloff = np.exp(-1.4 * (dist * np.clip(noise, 0.5, 1.6)) ** 2) * defect.severity

        cx, cy = int(round(defect.x_px)), int(round(defect.y_px))
        x0, y0 = max(0, cx - size // 2), max(0, cy - size // 2)
        x1, y1 = min(canvas.shape[1], cx + size // 2 + 1), min(canvas.shape[0], cy + size // 2 + 1)
        fx0, fy0 = x0 - (cx - size // 2), y0 - (cy - size // 2)

        canvas[y0:y1, x0:x1] *= 1.0 - 0.78 * falloff[fy0 : fy0 + (y1 - y0), fx0 : fx0 + (x1 - x0)]

    def _draw_fm(
        self, canvas: np.ndarray, defect: DefectRecord, rng: np.random.Generator
    ) -> None:
        cx, cy = int(round(defect.x_px)), int(round(defect.y_px))
        rad = max(3, int(defect.radius_px))
        num_pts = int(rng.integers(5, 10))
        angles = np.sort(rng.uniform(0, 2 * np.pi, num_pts))
        radii = rng.uniform(0.45 * rad, 1.15 * rad, num_pts)
        pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1).astype(np.int32)
        cv2.fillPoly(canvas, [pts], float(rng.uniform(25.0, 95.0)))

    def _draw_fm_under_die(self, canvas: np.ndarray, defect: DefectRecord) -> None:
        rad = max(12, int(defect.radius_px * 1.8))
        cx, cy = int(round(defect.x_px)), int(round(defect.y_px))
        x0, y0 = max(0, cx - rad), max(0, cy - rad)
        x1, y1 = min(canvas.shape[1], cx + rad), min(canvas.shape[0], cy + rad)
        if x1 <= x0 or y1 <= y0:
            return

        patch = canvas[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = (xx - cx) / rad, (yy - cy) / rad
        dome = np.exp(-2.2 * (dx**2 + dy**2)) * defect.severity

        blurred = cv2.GaussianBlur(patch, (0, 0), sigmaX=1.8)
        shaded = (1.0 - 0.65 * dome) * patch + (0.65 * dome) * blurred - 14.0 * dome * (dx + dy)
        canvas[y0:y1, x0:x1] = np.clip(shaded, 0, 255)

    def _draw_metal_shaving(
        self, canvas: np.ndarray, defect: DefectRecord, rng: np.random.Generator
    ) -> None:
        cx, cy = defect.x_px, defect.y_px
        length = max(4.0, defect.radius_px * 1.4)
        angle = float(rng.uniform(0, 2 * np.pi))
        bend = float(rng.uniform(-0.35, 0.35)) * length

        p0 = (int(cx - 0.5 * length * np.cos(angle)), int(cy - 0.5 * length * np.sin(angle)))
        p1 = (int(cx - bend * np.sin(angle)), int(cy + bend * np.cos(angle)))
        p2 = (int(cx + 0.5 * length * np.cos(angle)), int(cy + 0.5 * length * np.sin(angle)))
        pts = np.array([p0, p1, p2], dtype=np.int32).reshape((-1, 1, 2))
        brightness = float(225.0 + 30.0 * defect.severity)
        cv2.polylines(canvas, [pts], isClosed=False, color=brightness, thickness=1, lineType=cv2.LINE_AA)