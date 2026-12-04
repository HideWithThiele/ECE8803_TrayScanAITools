from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np

from .schemas import (
    DefectOrigin,
    DefectProfile,
    DefectRecord,
    DefectType,
    DieSite,
    DifficultyLevel,
    TrayLimits,
    TrayState,
    )


class Stage1StateGenerator:
    """Generates golden/incoming tray states and applies the black-box process."""

    def __init__(self, limits: Optional[TrayLimits] = None) -> None:
        self.limits = limits or TrayLimits()

    def generate_golden(self, tray_id: str = "GOLDEN_TRAY") -> TrayState:
        lim = self.limits
        sites = [
            [
                DieSite(
                    row=r,
                    col=c,
                    present=not (lim.use_exclusion_zone and (r, c) in lim.exclusion_sites),
                )
                for c in range(lim.cols)
            ]
            for r in range(lim.rows)
        ]
        return TrayState(tray_id=tray_id, stage="golden", limits=lim, sites=sites)

    def generate_incoming(
        self,
        tray_id: str,
        seed: Optional[int] = None,
        populate_prob: float = 0.92,
        incoming_defect_rate: float = 0.04,
        media_age: float = 0.0,
        difficulty: DifficultyLevel = DifficultyLevel.MEDIUM,
        macro_warp_px: float = 4.0,
    ) -> TrayState:
        rng = np.random.default_rng(seed)
        lim = self.limits
        tack_drift_mult = 1.0 + 1.5 * float(np.clip(media_age, 0.0, 1.0))

        fid_warp = tuple(
            (
                float(rng.uniform(-macro_warp_px, macro_warp_px)),
                float(rng.uniform(-macro_warp_px, macro_warp_px)),
            )
            for _ in range(4)
        )

        sites: List[List[DieSite]] = []
        for r in range(lim.rows):
            row_sites: List[DieSite] = []
            for c in range(lim.cols):
                is_excluded = lim.use_exclusion_zone and (r, c) in lim.exclusion_sites
                present = False if is_excluded else bool(rng.random() < populate_prob)
                dx = float(rng.uniform(-lim.max_benign_dx_px, lim.max_benign_dx_px) * tack_drift_mult)
                dy = float(rng.uniform(-lim.max_benign_dy_px, lim.max_benign_dy_px) * tack_drift_mult)
                dtheta = float(
                    rng.uniform(-lim.max_benign_dtheta_deg, lim.max_benign_dtheta_deg) * tack_drift_mult
                )
                row_sites.append(DieSite(r, c, present, dx, dy, dtheta))
            sites.append(row_sites)

        tray = TrayState(
            tray_id=tray_id,
            stage="incoming",
            limits=lim,
            sites=sites,
            media_age=media_age,
            fiducial_warpage_px=fid_warp,
        )

        self._inject_defects(
            tray=tray,
            rng=rng,
            origin=DefectOrigin.INCOMING,
            profile=DefectProfile.from_level(difficulty),
            allow_missing=False,
            defect_rate=incoming_defect_rate,
        )
        # Drawn after defects so existing seeded tray layouts are unchanged
        tray.media_seed = int(rng.integers(0, 2**31 - 1))
        tray.warp_seed = int(rng.integers(0, 2**31 - 1))
        return tray

    def apply_black_box(
        self,
        incoming_tray: TrayState,
        seed: Optional[int] = None,
        difficulty: DifficultyLevel = DifficultyLevel.MEDIUM,
        process_defect_rate: Optional[float] = None,
    ) -> TrayState:
        rng = np.random.default_rng(seed)
        profile = DefectProfile.from_level(difficulty)

        outgoing = copy.deepcopy(incoming_tray)
        outgoing.stage = "outgoing"

        self._inject_defects(
            tray=outgoing,
            rng=rng,
            origin=DefectOrigin.PROCESS_INDUCED,
            profile=profile,
            allow_missing=True,
            defect_rate=process_defect_rate,
        )

        # Sparse tray-level metal shavings
        if rng.random() < profile.shaving_tray_prob:
            populated = [
                (r, c)
                for r in range(self.limits.rows)
                for c in range(self.limits.cols)
                if outgoing.sites[r][c].present
            ]
            if populated:
                n_shavings = int(rng.integers(1, profile.shaving_count_max + 1))
                for _ in range(n_shavings):
                    r, c = populated[int(rng.integers(0, len(populated)))]
                    cx, cy = outgoing.nominal_site_center(r, c)
                    site = outgoing.sites[r][c]
                    outgoing.defects.append(
                        DefectRecord(
                            defect_type=DefectType.METAL_SHAVING,
                            origin=DefectOrigin.PROCESS_INDUCED,
                            row=r,
                            col=c,
                            x_px=cx + site.dx_px + float(rng.uniform(-45, 45)),
                            y_px=cy + site.dy_px + float(rng.uniform(-45, 45)),
                            radius_px=float(rng.uniform(6.0, 16.0) * profile.size_scale),
                            severity=float(rng.uniform(0.5, 1.0)),
                        )
                    )

        return outgoing

    def _inject_defects(
        self,
        tray: TrayState,
        rng: np.random.Generator,
        origin: DefectOrigin,
        profile: DefectProfile,
        allow_missing: bool,
        defect_rate: Optional[float] = None,
    ) -> None:
        lim = self.limits
        choices = [
            DefectType.BURN,
            DefectType.FOREIGN_MATERIAL,
            DefectType.SHIFTED_DIE,
            DefectType.FM_UNDER_DIE,
        ]
        if allow_missing:
            choices.append(DefectType.MISSING_DIE)

        effective_rate = profile.base_defect_rate if defect_rate is None else defect_rate

        for r in range(lim.rows):
            for c in range(lim.cols):
                site = tray.sites[r][c]
                if not site.present or rng.random() >= effective_rate:
                    continue

                dtype = choices[int(rng.integers(0, len(choices)))]
                cx, cy = tray.nominal_site_center(r, c)

                if dtype == DefectType.MISSING_DIE:
                    site.present = False
                    tray.defects.append(
                        DefectRecord(dtype, origin, r, c, cx, cy, lim.die_size_px * 0.5, 1.0)
                    )
                elif dtype == DefectType.SHIFTED_DIE:
                    site.dx_px = float(
                        rng.choice([-1.0, 1.0])
                        * rng.uniform(lim.min_shift_defect_px, lim.max_shift_defect_px)
                        * profile.shift_scale
                    )
                    site.dy_px = float(
                        rng.choice([-1.0, 1.0])
                        * rng.uniform(lim.min_shift_defect_px, lim.max_shift_defect_px)
                        * profile.shift_scale
                    )
                    site.dtheta_deg = float(
                        rng.choice([-1.0, 1.0])
                        * rng.uniform(lim.min_tilt_defect_deg, lim.max_tilt_defect_deg)
                        * profile.shift_scale
                    )
                    tray.defects.append(
                        DefectRecord(
                            dtype, origin, r, c, cx + site.dx_px, cy + site.dy_px,
                            lim.die_size_px * 0.5, float(rng.uniform(0.5, 1.0)),
                        )
                    )
                elif dtype == DefectType.BURN:
                    ox = float(rng.uniform(-0.35, 0.35) * lim.die_size_px)
                    oy = float(rng.uniform(-0.35, 0.35) * lim.die_size_px)
                    tray.defects.append(
                        DefectRecord(
                            dtype, origin, r, c, cx + site.dx_px + ox, cy + site.dy_px + oy,
                            float(rng.uniform(10.0, 26.0) * profile.size_scale),
                            float(rng.uniform(0.45, 0.95)),
                        )
                    )
                elif dtype == DefectType.FOREIGN_MATERIAL:
                    ox = float(rng.uniform(-0.6, 0.6) * lim.die_size_px)
                    oy = float(rng.uniform(-0.6, 0.6) * lim.die_size_px)
                    tray.defects.append(
                        DefectRecord(
                            dtype, origin, r, c, cx + ox, cy + oy,
                            float(rng.uniform(4.0, 14.0) * profile.size_scale),
                            float(rng.uniform(0.4, 1.0)),
                        )
                    )
                elif dtype == DefectType.FM_UNDER_DIE:
                    ox = float(rng.uniform(-0.3, 0.3) * lim.die_size_px)
                    oy = float(rng.uniform(-0.3, 0.3) * lim.die_size_px)
                    tray.defects.append(
                        DefectRecord(
                            dtype, origin, r, c, cx + site.dx_px + ox, cy + site.dy_px + oy,
                            float(rng.uniform(8.0, 18.0) * profile.size_scale),
                            float(rng.uniform(0.4, 0.9)),
                        )
                    )