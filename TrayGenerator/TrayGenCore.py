from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from TrayLimitsAttributes import TrayLimits


class DefectType(str, Enum):
    MISSING_DIE = "missing_die"
    SHIFTED_DIE = "shifted_die"
    BURN = "burn"
    FOREIGN_MATERIAL = "foreign_material"


class DefectOrigin(str, Enum):
    INCOMING = "incoming"
    PROCESS_INDUCED = "process_induced"


@dataclass
class DefectRecord:
    defect_type: DefectType
    origin: DefectOrigin
    row: Optional[int] = None           # None if FM is on open street/media
    col: Optional[int] = None
    x_px: float = 0.0                   # Canonical pixel center X
    y_px: float = 0.0                   # Canonical pixel center Y
    radius_px: float = 0.0              # Approximate defect footprint radius
    severity: float = 0.5               # Normalized intensity [0.0, 1.0]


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
    stage: str                          # "incoming" or "outgoing"
    limits: TrayLimits
    sites: List[List[DieSite]]          # [row][col]
    defects: List[DefectRecord] = field(default_factory=list)

    def nominal_site_center(self, row: int, col: int) -> Tuple[float, float]:
        """Returns the ideal (cx, cy) pixel coordinate for die (row, col)."""
        lim = self.limits
        cx = (
            lim.frame_x_px
            + lim.street_x_px * (col + 1)
            + lim.die_size_px * (col + 0.5)
        )
        cy = (
            lim.frame_y_px
            + lim.street_y_px * (row + 1)
            + lim.die_size_px * (row + 0.5)
        )
        return cx, cy

    def to_manifest(self) -> Dict:
        """Exports JSON-serializable ground truth for ML training and reporting."""
        return {
            "tray_id": self.tray_id,
            "stage": self.stage,
            "rows": self.limits.rows,
            "cols": self.limits.cols,
            "populated_count": sum(
                1 for r in self.sites for s in r if s.present
            ),
            "defects": [
                {
                    **asdict(d),
                    "defect_type": d.defect_type.value,
                    "origin": d.origin.value,
                }
                for d in self.defects
            ],
        }


class TrayGenerator:
    """Generates incoming tray states and simulates a black-box process run."""

    def __init__(self, limits: Optional[TrayLimits] = None) -> None:
        self.limits = limits or TrayLimits()

    def generate_incoming_tray(
        self,
        tray_id: str,
        seed: Optional[int] = None,
        populate_prob: float = 0.92,
        incoming_defect_rate: float = 0.04,
    ) -> TrayState:
        rng = np.random.default_rng(seed)
        lim = self.limits
        sites: List[List[DieSite]] = []

        for r in range(lim.rows):
            row_sites: List[DieSite] = []
            for c in range(lim.cols):
                present = bool(rng.random() < populate_prob)
                dx = float(rng.uniform(-lim.max_benign_dx_px, lim.max_benign_dx_px))
                dy = float(rng.uniform(-lim.max_benign_dy_px, lim.max_benign_dy_px))
                dtheta = float(
                    rng.uniform(-lim.max_benign_dtheta_deg, lim.max_benign_dtheta_deg)
                )
                row_sites.append(DieSite(r, c, present, dx, dy, dtheta))
            sites.append(row_sites)

        tray = TrayState(
            tray_id=tray_id,
            stage="incoming",
            limits=lim,
            sites=sites,
        )

        # Inject baseline incoming defects (burns, FM, or pre-shifted die)
        self._inject_defects(
            tray=tray,
            rng=rng,
            origin=DefectOrigin.INCOMING,
            defect_rate=incoming_defect_rate,
            allow_missing=False,  # Empty incoming sites are unpopulated, not lost
        )
        return tray

    def apply_black_box_process(
        self,
        incoming_tray: TrayState,
        seed: Optional[int] = None,
        process_defect_rate: float = 0.06,
    ) -> TrayState:
        """
        Clones the incoming tray and stochastically injects process-induced
        defects (missing die, shifted die, burns, foreign material).
        """
        rng = np.random.default_rng(seed)
        outgoing = copy.deepcopy(incoming_tray)
        outgoing.stage = "outgoing"

        self._inject_defects(
            tray=outgoing,
            rng=rng,
            origin=DefectOrigin.PROCESS_INDUCED,
            defect_rate=process_defect_rate,
            allow_missing=True,
        )
        return outgoing

    def _inject_defects(
        self,
        tray: TrayState,
        rng: np.random.Generator,
        origin: DefectOrigin,
        defect_rate: float,
        allow_missing: bool,
    ) -> None:
        lim = self.limits
        choices = [DefectType.BURN, DefectType.FOREIGN_MATERIAL, DefectType.SHIFTED_DIE]
        if allow_missing:
            choices.append(DefectType.MISSING_DIE)

        for r in range(lim.rows):
            for c in range(lim.cols):
                site = tray.sites[r][c]
                if not site.present:
                    continue
                if rng.random() >= defect_rate:
                    continue

                dtype = choices[int(rng.integers(0, len(choices)))]
                cx, cy = tray.nominal_site_center(r, c)

                if dtype == DefectType.MISSING_DIE:
                    site.present = False
                    tray.defects.append(
                        DefectRecord(
                            defect_type=dtype,
                            origin=origin,
                            row=r,
                            col=c,
                            x_px=cx,
                            y_px=cy,
                            radius_px=lim.die_size_px * 0.5,
                            severity=1.0,
                        )
                    )
                elif dtype == DefectType.SHIFTED_DIE:
                    sign_x = -1.0 if rng.random() < 0.5 else 1.0
                    sign_y = -1.0 if rng.random() < 0.5 else 1.0
                    site.dx_px = sign_x * float(
                        rng.uniform(lim.min_shift_defect_px, lim.max_shift_defect_px)
                    )
                    site.dy_px = sign_y * float(
                        rng.uniform(lim.min_shift_defect_px, lim.max_shift_defect_px)
                    )
                    site.dtheta_deg = float(
                        rng.choice([-1.0, 1.0])
                        * rng.uniform(lim.min_tilt_defect_deg, lim.max_tilt_defect_deg)
                    )
                    tray.defects.append(
                        DefectRecord(
                            defect_type=dtype,
                            origin=origin,
                            row=r,
                            col=c,
                            x_px=cx + site.dx_px,
                            y_px=cy + site.dy_px,
                            radius_px=lim.die_size_px * 0.5,
                            severity=float(rng.uniform(0.5, 1.0)),
                        )
                    )
                elif dtype == DefectType.BURN:
                    offset_x = float(rng.uniform(-0.35, 0.35) * lim.die_size_px)
                    offset_y = float(rng.uniform(-0.35, 0.35) * lim.die_size_px)
                    tray.defects.append(
                        DefectRecord(
                            defect_type=dtype,
                            origin=origin,
                            row=r,
                            col=c,
                            x_px=cx + site.dx_px + offset_x,
                            y_px=cy + site.dy_px + offset_y,
                            radius_px=float(rng.uniform(10.0, 26.0)),
                            severity=float(rng.uniform(0.45, 0.95)),
                        )
                    )
                elif dtype == DefectType.FOREIGN_MATERIAL:
                    # FM can land on the die or nearby street
                    offset_x = float(rng.uniform(-0.6, 0.6) * lim.die_size_px)
                    offset_y = float(rng.uniform(-0.6, 0.6) * lim.die_size_px)
                    tray.defects.append(
                        DefectRecord(
                            defect_type=dtype,
                            origin=origin,
                            row=r,
                            col=c,
                            x_px=cx + offset_x,
                            y_px=cy + offset_y,
                            radius_px=float(rng.uniform(4.0, 14.0)),
                            severity=float(rng.uniform(0.4, 1.0)),
                        )
                    )