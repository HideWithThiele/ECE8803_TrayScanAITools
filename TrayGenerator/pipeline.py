from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from TrayGenerator.schemas import CameraDegradationConfig, DifficultyLevel, TrayLimits, TrayState
from TrayGenerator.genTrayInitState import Stage1StateGenerator
from TrayGenerator.genTrayRender import Stage2TrayRenderer
from TrayGenerator.genTrayDefects import Stage3CameraDegrader


class TrayGeneratorPipeline:
    """Orchestrates Stages 1–3 of the synthetic TrayGenerator."""

    def __init__(self, limits: Optional[TrayLimits] = None) -> None:
        self.limits = limits or TrayLimits()
        self.stage1 = Stage1StateGenerator(self.limits)
        self.stage2 = Stage2TrayRenderer(self.limits)
        self.stage3 = Stage3CameraDegrader()

    def render_tray(
        self,
        tray: TrayState,
        degradation: Optional[CameraDegradationConfig] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        deg = degradation or CameraDegradationConfig()
        clean_canvas = self.stage2.run(tray, deg, rng)
        return self.stage3.run(clean_canvas, tray, deg, rng)

    def generate_golden(self) -> Tuple[TrayState, np.ndarray]:
        golden = self.stage1.generate_golden()
        img = self.render_tray(golden, degradation=CameraDegradationConfig.ideal(), seed=0)
        return golden, img

    def generate_pair(
        self,
        tray_id: str,
        difficulty: DifficultyLevel = DifficultyLevel.MEDIUM,
        camera_quality: float = 0.75,
        media_age: float = 0.0,
        seed: int = 42,
    ) -> Tuple[TrayState, TrayState, np.ndarray, np.ndarray]:
        incoming = self.stage1.generate_incoming(
            tray_id=tray_id,
            seed=seed,
            media_age=media_age,
            difficulty=difficulty,
        )
        outgoing = self.stage1.apply_black_box(
            incoming_tray=incoming,
            seed=seed + 1000,
            difficulty=difficulty,
        )
        cam_cfg = CameraDegradationConfig.from_quality(camera_quality)
        img_in = self.render_tray(incoming, degradation=cam_cfg, seed=seed + 2000)
        img_out = self.render_tray(outgoing, degradation=cam_cfg, seed=seed + 3000)
        return incoming, outgoing, img_in, img_out


if __name__ == "__main__":
    pipe = TrayGeneratorPipeline(TrayLimits())
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, img_golden = pipe.generate_golden()
    incoming, outgoing, img_in, img_out = pipe.generate_pair(
        tray_id="TRAY_0001",
        difficulty=DifficultyLevel.MEDIUM,
        camera_quality=0.75,
        media_age=0.2,
        seed=42,
    )

    cv2.imwrite(str(out_dir / "tray_golden.png"), img_golden)
    cv2.imwrite(str(out_dir / "tray_0001_incoming.png"), img_in)
    cv2.imwrite(str(out_dir / "tray_0001_outgoing.png"), img_out)
    print(f"Saved to {out_dir}")
    print(f"  Incoming defects: {len(incoming.defects)}")
    print(f"  Outgoing total defects: {len(outgoing.defects)}")