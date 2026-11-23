from dataclasses import dataclass


@dataclass(frozen=True)
class TrayLimits:
    """Physical geometry and tolerance limits for the pseudo-tray model."""

    # Canvas resolution (Width x Height in pixels)
    img_width: int = 1000
    img_height: int = 2000

    # Grid layout (10 rows x 5 cols)
    rows: int = 10
    cols: int = 5

    # Die & bump geometry (30x30 die, 2x2 bump -> 15 bumps per die width)
    die_size_px: int = 150
    bump_pitch_px: int = 10  # 150 / 15 = 10 px per bump
    street_x_px: int = 20
    street_y_px: int = 25

    # Inner white media margins (computed to center the grid cleanly)
    # Grid W = 5*150 + 6*20 = 870 px -> 65 px black plastic frame left/right
    # Grid H = 10*150 + 11*25 = 1775 px -> 112/113 px black plastic frame top/bottom
    frame_x_px: int = 65
    frame_y_px: int = 112

    # Corner fiducial size (placed at the 4 corners of the inner white media)
    fiducial_size_px: int = 26

    # Benign pick-and-place tolerances (normal variance, NOT a defect)
    max_benign_dx_px: float = 3.0
    max_benign_dy_px: float = 3.0
    max_benign_dtheta_deg: float = 1.5

    # Out-of-spec shift defect bounds
    min_shift_defect_px: float = 10.0
    max_shift_defect_px: float = 22.0
    min_tilt_defect_deg: float = 6.0
    max_tilt_defect_deg: float = 18.0


@dataclass(frozen=True)
class CameraDegradationConfig:
    """Adjustable signal-processing and optical degradation parameters."""

    warpage_px: float = 3.5          # Max low-frequency X-Y tray bow displacement
    blur_sigma: float = 0.8          # Optical PSF Gaussian blur sigma
    vignette_strength: float = 0.18  # Radial corner illumination falloff (0.0 - 1.0)
    illum_gradient: float = 0.08     # Linear directional lighting gradient
    shot_noise_scale: float = 40.0   # Higher = cleaner Poisson photon shot noise (0 disables)
    read_noise_sigma: float = 2.5    # Additive Gaussian sensor read noise (0 - 255 scale)

    @classmethod
    def from_quality(cls, quality: float) -> "CameraDegradationConfig":
        """
        Convenience factory using a single quality dial in [0.0, 1.0].
        1.0 = near-ideal lab optics; 0.0 = heavily degraded noisy camera.
        """
        q = max(0.0, min(1.0, quality))
        inv = 1.0 - q
        return cls(
            warpage_px=round(0.5 + 8.0 * inv, 2),
            blur_sigma=round(0.2 + 2.0 * inv, 2),
            vignette_strength=round(0.05 + 0.30 * inv, 2),
            illum_gradient=round(0.02 + 0.14 * inv, 2),
            shot_noise_scale=round(120.0 * q + 10.0, 1),
            read_noise_sigma=round(0.5 + 9.0 * inv, 2),
        )