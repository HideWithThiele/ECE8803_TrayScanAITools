from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from pipelineReport.schemas import PlotStyleConfig
from TrayDetailExtractor.pipeline import DefectSeparationEngine
from TrayGenerator.pipeline import TrayGeneratorPipeline
from TrayGenerator.schemas import (
    CameraDegradationConfig,
    DefectOrigin,
    DefectRecord,
    DefectType,
    DifficultyLevel,
    TrayLimits,
)


def render_compact_fm_example(
    save_path: Path,
    camera_quality: float = 0.4,
    style: Optional[PlotStyleConfig] = None,
    seed: int = 4242,
    fm_radius_px: float = 6.0,
) -> Path:
    """
    Renders one tray with a single small, compact (low aspect ratio) foreign-material particle on a die and shows
    the incoming scan, the outgoing scan with the extractor's detection, and the registered difference map.
    """
    style = style or PlotStyleConfig()
    lim = TrayLimits()
    gen = TrayGeneratorPipeline(lim)
    engine = DefectSeparationEngine(lim)
    _, golden = gen.generate_golden()

    incoming = gen.stage1.generate_incoming(
        "EXAMPLE", seed=seed, media_age=0.5, difficulty=DifficultyLevel.HARD, incoming_defect_rate=0.0
    )
    row, col = next(
        (r, c)
        for r in range(3, lim.rows)
        for c in range(lim.cols)
        if incoming.sites[r][c].present and (r, c) not in lim.exclusion_sites
    )
    site = incoming.sites[row][col]
    cx, cy = incoming.nominal_site_center(row, col)
    fx, fy = cx + site.dx_px + 14.0, cy + site.dy_px - 10.0

    outgoing = copy.deepcopy(incoming)
    outgoing.stage = "outgoing"
    outgoing.defects.append(
        DefectRecord(DefectType.FOREIGN_MATERIAL, DefectOrigin.PROCESS_INDUCED, row, col, fx, fy, fm_radius_px, 0.8)
    )

    cam = CameraDegradationConfig.from_quality(camera_quality)
    img_in = gen.render_tray(incoming, degradation=cam, seed=seed + 2)
    img_out = gen.render_tray(outgoing, degradation=cam, seed=seed + 3)

    result = engine.analyze_pair("EXAMPLE", img_in, img_out, golden_img=golden)
    reg = engine.stage1.run(img_in, img_out)
    diff_map = engine.stage2.run(reg.incoming_aligned, reg.outgoing_refined, golden)[0]

    hits = [
        d for d in result.defects
        if d.estimated_origin == "process_induced" and np.hypot(d.x_px - fx, d.y_px - fy) <= 25.0
    ]
    hit = max(hits, key=lambda d: d.area_px) if hits else None

    half = 110
    x0, x1 = int(cx - half), int(cx + half)
    y0, y1 = int(cy - half), int(cy + half)
    panels = [
        ("Incoming scan", reg.incoming_aligned[y0:y1, x0:x1], "gray", None),
        ("Outgoing scan", reg.outgoing_aligned[y0:y1, x0:x1], "gray", None),
        ("Registered difference map", diff_map[y0:y1, x0:x1], "magma", (0.0, max(30.0, float(diff_map[y0:y1, x0:x1].max())))),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, (title, crop, cmap, lim_v) in zip(axes, panels):
        kw = {"vmin": lim_v[0], "vmax": lim_v[1]} if lim_v else {"vmin": 0, "vmax": 255}
        ax.imshow(crop, cmap=cmap, **kw)
        ax.set_title(title, fontsize=style.font_size + 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(Circle((fx - x0, fy - y0), fm_radius_px + 10, fill=False, ec="#00e5ff", ls="--", lw=1.4))
        if hit is not None and title != "Incoming scan":
            ax.add_patch(
                Rectangle(
                    (hit.x_px - x0 - hit.bbox_w / 2 - 3, hit.y_px - y0 - hit.bbox_h / 2 - 3),
                    hit.bbox_w + 6, hit.bbox_h + 6, fill=False, ec="#ffeb3b", lw=1.8,
                )
            )

    verdict = (
        f"Detected: area {hit.area_px} px, aspect ratio {hit.aspect_ratio:.2f}, zone {hit.zone.value}"
        if hit is not None else "Not detected by the extractor"
    )
    fig.suptitle(
        f"Subtle Compact Foreign Material on Die (radius ~{fm_radius_px:.0f} px, camera quality {camera_quality:.2f})"
        f"\n{verdict}   [cyan dashed = ground-truth location, yellow box = detection]",
        fontsize=style.font_size + 1,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    plt.close(fig)
    return save_path
