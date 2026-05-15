from __future__ import annotations

import numpy as np


def lab_color_transfer(source_bgr: np.ndarray, target_bgr: np.ndarray) -> np.ndarray:
    import cv2

    src = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        s_mean, s_std = src[..., c].mean(), np.maximum(src[..., c].std(), 1e-6)
        t_mean, t_std = tgt[..., c].mean(), np.maximum(tgt[..., c].std(), 1e-6)
        tgt[..., c] = ((tgt[..., c] - t_mean) * (s_std / t_std)) + s_mean
    out = np.clip(tgt, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
