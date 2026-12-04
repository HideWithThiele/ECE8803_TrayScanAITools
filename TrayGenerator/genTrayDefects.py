from __future__ import annotations

import cv2
import numpy as np

from TrayGenerator.schemas import CameraDegradationConfig, TrayState


class Stage3CameraDegrader:
    """Applies independent fiducial macro warpage and camera/DSP degradation."""

    def run(
        self,
        canvas: np.ndarray,
        tray: TrayState,
        deg: CameraDegradationConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        img = self._apply_fiducial_macro_warpage(canvas, tray)
        img = self._apply_camera_dsp(img, tray, deg, rng)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _apply_fiducial_macro_warpage(
        self, img: np.ndarray, tray: TrayState
    ) -> np.ndarray:
        fw = tray.fiducial_warpage_px
        if all(dx == 0.0 and dy == 0.0 for dx, dy in fw):
            return img

        h, w = img.shape[:2]
        u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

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

        map_x, map_y = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        warped = cv2.remap(
            img, map_x + dx, map_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        mag = np.sqrt(dx**2 + dy**2)
        if np.max(mag) > 0.5:
            soft = cv2.GaussianBlur(warped, (0, 0), sigmaX=1.0)
            w_blur = np.clip(mag / 10.0, 0.0, 0.65)
            warped = (1.0 - w_blur) * warped + w_blur * soft

        return warped

    def _apply_camera_dsp(
        self,
        img: np.ndarray,
        tray: TrayState,
        deg: CameraDegradationConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        h, w = img.shape[:2]

        # 1. Low-frequency X-Y tray warpage: a shared per-tray field plus a small per-scan perturbation
        if deg.warpage_px > 0:
            amp = deg.warpage_px
            if tray.warp_seed is not None:
                tray_rng = np.random.default_rng(tray.warp_seed)
                jit = amp * deg.scan_warp_jitter
                dx_low = tray_rng.uniform(-amp, amp, (12, 6)) + rng.uniform(-jit, jit, (12, 6))
                dy_low = tray_rng.uniform(-amp, amp, (12, 6)) + rng.uniform(-jit, jit, (12, 6))
            else:
                dx_low = rng.uniform(-amp, amp, (12, 6))
                dy_low = rng.uniform(-amp, amp, (12, 6))
            dx_low = dx_low.astype(np.float32)
            dy_low = dy_low.astype(np.float32)
            dx = cv2.resize(dx_low, (w, h), interpolation=cv2.INTER_CUBIC)
            dy = cv2.resize(dy_low, (w, h), interpolation=cv2.INTER_CUBIC)
            map_x, map_y = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
            img = cv2.remap(
                img, map_x + dx, map_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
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
        img *= vignette * grad

        # 4. Photon shot noise (Poisson) + sensor read noise (Gaussian)
        img = np.clip(img, 0, 255)
        if deg.shot_noise_scale > 0:
            scaled = img / 255.0 * deg.shot_noise_scale
            img = rng.poisson(scaled).astype(np.float32) / deg.shot_noise_scale * 255.0
        if deg.read_noise_sigma > 0:
            img += rng.normal(0.0, deg.read_noise_sigma, img.shape).astype(np.float32)

        return img