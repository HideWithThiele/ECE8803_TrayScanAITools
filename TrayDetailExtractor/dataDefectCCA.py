from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class Stage3Segmenter:
    """Shaving-safe MAD thresholding and connected-component itemization."""

    def __init__(self, min_blob_area: int = 4, specular_shaving_thresh: float = 220.0) -> None:
        self.min_blob_area = min_blob_area
        self.specular_shaving_thresh = specular_shaving_thresh

    def run(
        self,
        anomaly_map: np.ndarray,
        src_img: np.ndarray,
        sigma_thresh: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonzero = anomaly_map[anomaly_map > 0]
        if nonzero.size == 0:
            empty = np.zeros(anomaly_map.shape, dtype=np.int32)
            return empty, np.zeros((1, 5), dtype=np.int32), np.zeros((1, 2), dtype=np.float64)

        med = float(np.median(nonzero))
        mad = float(np.median(np.abs(nonzero - med))) + 1e-5
        thresh = max(14.0, med + sigma_thresh * 1.4826 * mad)

        binary = (anomaly_map >= thresh).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        keep_mask = np.zeros_like(binary)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= self.min_blob_area:
                keep_mask[labels == lbl] = 1
            elif area >= 2 and float(np.max(src_img[labels == lbl])) >= self.specular_shaving_thresh:
                keep_mask[labels == lbl] = 1

        _, clean_labels, clean_stats, clean_centroids = cv2.connectedComponentsWithStats(
            keep_mask, connectivity=8
        )
        return clean_labels, clean_stats, clean_centroids