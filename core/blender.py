from __future__ import annotations

import numpy as np

from utils.masks import feather_mask


class LaplacianBlender:
    def __init__(self, levels: int = 4) -> None:
        self.levels = levels

    def blend(self, base_bgr: np.ndarray, overlay_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import cv2

        m = feather_mask(mask, radius=max(3, min(base_bgr.shape[:2]) // 80))
        if m.ndim == 2:
            m = m[..., None]
        gp_base = [base_bgr.astype(np.float32)]
        gp_overlay = [overlay_bgr.astype(np.float32)]
        gp_mask = [m.astype(np.float32)]
        for _ in range(self.levels):
            gp_base.append(cv2.pyrDown(gp_base[-1]))
            gp_overlay.append(cv2.pyrDown(gp_overlay[-1]))
            gp_mask.append(cv2.pyrDown(gp_mask[-1]))

        lp_base = [gp_base[-1]]
        lp_overlay = [gp_overlay[-1]]
        for i in range(self.levels, 0, -1):
            size = (gp_base[i - 1].shape[1], gp_base[i - 1].shape[0])
            lp_base.append(gp_base[i - 1] - cv2.resize(cv2.pyrUp(gp_base[i]), size))
            lp_overlay.append(gp_overlay[i - 1] - cv2.resize(cv2.pyrUp(gp_overlay[i]), size))

        blended_pyr = []
        for b, o, mm in zip(lp_base, lp_overlay, reversed(gp_mask)):
            if mm.ndim == 2:
                mm = mm[..., None]
            blended_pyr.append(o * mm + b * (1.0 - mm))

        out = blended_pyr[0]
        for layer in blended_pyr[1:]:
            size = (layer.shape[1], layer.shape[0])
            out = cv2.resize(cv2.pyrUp(out), size) + layer

        return np.clip(out, 0, 255).astype(np.uint8)


def poisson_blend_stub(*_args, **_kwargs):
    raise NotImplementedError("TODO: optional poisson blending hook.")
