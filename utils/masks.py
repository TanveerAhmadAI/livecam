from __future__ import annotations

import numpy as np


def feather_mask(mask: np.ndarray, radius: int = 7) -> np.ndarray:
    import cv2

    m = mask.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    k = max(1, int(radius) * 2 + 1)
    return cv2.GaussianBlur(m, (k, k), sigmaX=0)


def morphology_refine(mask: np.ndarray, kernel: int = 3) -> np.ndarray:
    import cv2

    m = (mask > 0.5).astype(np.uint8)
    k = np.ones((kernel, kernel), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(np.float32)
