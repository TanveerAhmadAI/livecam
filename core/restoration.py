from __future__ import annotations

import numpy as np


class RestorationRouter:
    def __init__(self, enabled: bool = False, min_face_size: int = 96) -> None:
        self.enabled = enabled
        self.min_face_size = min_face_size

    def restore(self, face_bgr: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return face_bgr
        h, w = face_bgr.shape[:2]
        if min(h, w) < self.min_face_size:
            return face_bgr
        # TODO: route GFPGAN/CodeFormer based on quality and identity preservation.
        return face_bgr
