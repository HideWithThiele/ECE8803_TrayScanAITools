from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class TrayZone(str, Enum):
    ACTIVE_DIE = "active_die"
    DIE_EDGE_BOND_PAD = "die_edge_bond_pad"
    MEDIA_STREET = "media_street"
    EXCLUSION_ZONE = "exclusion_zone"
    OUTER_FRAME = "outer_frame"


@dataclass
class RegistrationResult:
    incoming_aligned: np.ndarray
    outgoing_aligned: np.ndarray
    incoming_fiducials_px: Tuple[Tuple[float, float], ...]
    outgoing_fiducials_px: Tuple[Tuple[float, float], ...]
    macro_warpage_px: Tuple[Tuple[float, float], ...]
    mean_warpage_mag: float


@dataclass
class ItemizedDefect:
    defect_id: int
    estimated_origin: str
    zone: TrayZone
    row: Optional[int]
    col: Optional[int]
    x_px: float
    y_px: float
    u_local: float
    v_local: float
    area_px: int
    bbox_w: int
    bbox_h: int
    aspect_ratio: float
    eccentricity: float
    solidity: float
    mean_intensity: float
    max_intensity: float
    min_intensity: float
    std_intensity: float
    local_contrast: float
    edge_gradient_mean: float
    diff_score: float
    incoming_score: float
    macro_warpage_at_xy: float


@dataclass
class TrayInspectionResult:
    tray_id: str
    mean_warpage_mag: float
    media_bump_contrast: float
    missing_die_count: int
    shifted_die_sites: List[Tuple[int, int, float, float]]
    defects: List[ItemizedDefect] = field(default_factory=list)

    def to_tray_feature_vector(self) -> Dict[str, float]:
        """Aggregates itemized defects into a fixed-length vector for the RNN/GRU."""
        proc = [d for d in self.defects if d.estimated_origin == "process_induced"]
        inc = [d for d in self.defects if d.estimated_origin == "incoming"]

        active_proc = [
            d for d in proc
            if d.zone in (TrayZone.ACTIVE_DIE, TrayZone.DIE_EDGE_BOND_PAD)
        ]
        street_proc = [d for d in proc if d.zone == TrayZone.MEDIA_STREET]

        return {
            "mean_warpage_mag": self.mean_warpage_mag,
            "media_bump_contrast": self.media_bump_contrast,
            "missing_die_count": float(self.missing_die_count),
            "shifted_die_count": float(len(self.shifted_die_sites)),
            "max_die_shift_px": float(
                max((np.hypot(dx, dy) for _, _, dx, dy in self.shifted_die_sites), default=0.0)
            ),
            "incoming_defect_count": float(len(inc)),
            "process_active_defect_count": float(len(active_proc)),
            "process_street_defect_count": float(len(street_proc)),
            "process_active_total_area": float(sum(d.area_px for d in active_proc)),
            "process_active_max_eccentricity": float(
                max((d.eccentricity for d in active_proc), default=0.0)
            ),
            "process_active_max_intensity": float(
                max((d.max_intensity for d in active_proc), default=0.0)
            ),
            "process_active_max_contrast": float(
                max((abs(d.local_contrast) for d in active_proc), default=0.0)
            ),
            "process_active_mean_gradient": (
                float(np.mean([d.edge_gradient_mean for d in active_proc])) if active_proc else 0.0
            ),
        }

    def to_dict(self) -> Dict:
        return {
            "tray_id": self.tray_id,
            "summary_features": self.to_tray_feature_vector(),
            "shifted_die_sites": self.shifted_die_sites,
            "defects": [{**asdict(d), "zone": d.zone.value} for d in self.defects],
        }