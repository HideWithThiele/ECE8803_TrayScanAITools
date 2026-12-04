from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class DifficultyLevel(str, Enum):
    EASY = "easy"      # Large, frequent defects (obvious process excursions)
    MEDIUM = "medium"  # Moderate size and frequency
    HARD = "hard"      # Subtle, sparse marginality (e.g., occasional tiny shavings)


class DefectType(str, Enum):
    MISSING_DIE = "missing_die"
    SHIFTED_DIE = "shifted_die"
    BURN = "burn"
    FOREIGN_MATERIAL = "foreign_material"
    TOPOGRAPHY_COLLAPSE = "topography_collapse"
    FM_UNDER_DIE = "fm_under_die"
    METAL_SHAVING = "metal_shaving"


class DefectOrigin(str, Enum):
    INCOMING = "incoming"
    PROCESS_INDUCED = "process_induced"


@dataclass(frozen=True)
class TrayLimits:
    """Physical geometry and tolerance limits for the pseudo-tray model."""

    img_width: int = 1000
    img_height: int = 2000
    rows: int = 10
    cols: int = 5

    # Die & bump geometry (30x30 die, 2x2 bump -> 15 bumps per die width)
    die_size_px: int = 150
    bump_pitch_px: int = 10
    street_x_px: int = 20
    street_y_px: int = 25

    frame_x_px: int = 65
    frame_y_px: int = 112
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

    # Exclusion zone (0-based (row, col) tuples)
    use_exclusion_zone: bool = True
    exclusion_sites: Tuple[Tuple[int, int], ...] = (
        (4, 2),
        (5, 2),
        (0, 4),
        (1, 4),
    )


@dataclass(frozen=True)
class CameraDegradationConfig:
    """Adjustable signal-processing, optical, and media topography parameters."""

    warpage_px: float = 3.5
    blur_sigma: float = 0.8
    vignette_strength: float = 0.18
    illum_gradient: float = 0.08
    shot_noise_scale: float = 40.0
    read_noise_sigma: float = 2.5

    # Media topography & bump-height consistency
    bump_height_std: float = 0.15
    topography_wave_amp: float = 0.20
    dof_blur_sigma: float = 1.2

    # Fraction of warpage_px that is re-drawn per scan; the rest is the tray's own (shared) warp
    scan_warp_jitter: float = 0.10

    @classmethod
    def from_quality(cls, quality: float) -> "CameraDegradationConfig":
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

    @classmethod
    def ideal(cls) -> "CameraDegradationConfig":
        return cls(
            warpage_px=0.0,
            blur_sigma=0.0,
            vignette_strength=0.0,
            illum_gradient=0.0,
            shot_noise_scale=0.0,
            read_noise_sigma=0.0,
            bump_height_std=0.0,
            topography_wave_amp=0.0,
            dof_blur_sigma=0.0,
        )


@dataclass(frozen=True)
class DefectProfile:
    """Controls defect frequency and physical scale per difficulty tier."""

    base_defect_rate: float
    size_scale: float
    shift_scale: float
    shaving_tray_prob: float
    shaving_count_max: int

    @classmethod
    def from_level(cls, level: DifficultyLevel) -> "DefectProfile":
        if level == DifficultyLevel.EASY:
            return cls(0.10, 1.35, 1.30, shaving_tray_prob=0.85, shaving_count_max=4)
        if level == DifficultyLevel.HARD:
            return cls(0.015, 0.50, 0.65, shaving_tray_prob=0.25, shaving_count_max=1)
        return cls(0.05, 1.0, 1.0, shaving_tray_prob=0.55, shaving_count_max=2)


@dataclass
class DefectRecord:
    defect_type: DefectType
    origin: DefectOrigin
    row: Optional[int] = None
    col: Optional[int] = None
    x_px: float = 0.0
    y_px: float = 0.0
    radius_px: float = 0.0
    severity: float = 0.5


@dataclass
class DieSite:
    row: int
    col: int
    present: bool = True
    dx_px: float = 0.0
    dy_px: float = 0.0
    dtheta_deg: float = 0.0


@dataclass
class TrayState:
    tray_id: str
    stage: str
    limits: TrayLimits
    sites: List[List[DieSite]]
    defects: List[DefectRecord] = field(default_factory=list)
    media_age: float = 0.0
    fiducial_warpage_px: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    )
    # Shared by incoming/outgoing so both scans render the same physical media topography
    media_seed: Optional[int] = None
    # Shared by incoming/outgoing so both scans see the same low-frequency tray warpage
    warp_seed: Optional[int] = None

    def nominal_site_center(self, row: int, col: int) -> Tuple[float, float]:
        lim = self.limits
        cx = lim.frame_x_px + lim.street_x_px * (col + 1) + lim.die_size_px * (col + 0.5)
        cy = lim.frame_y_px + lim.street_y_px * (row + 1) + lim.die_size_px * (row + 0.5)
        return cx, cy

    def to_manifest(self) -> Dict:
        return {
            "tray_id": self.tray_id,
            "stage": self.stage,
            "rows": self.limits.rows,
            "cols": self.limits.cols,
            "media_age": self.media_age,
            "fiducial_warpage_px": self.fiducial_warpage_px,
            "populated_count": sum(1 for r in self.sites for s in r if s.present),
            "defects": [
                {
                    **asdict(d),
                    "defect_type": d.defect_type.value,
                    "origin": d.origin.value,
                }
                for d in self.defects
            ],
        }