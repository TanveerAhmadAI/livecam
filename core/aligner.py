from __future__ import annotations

import numpy as np

from core.types import FacePacket


class FaceAligner:
    def align(self, frame_bgr: np.ndarray, face: FacePacket) -> np.ndarray:
        x1, y1, x2, y2 = face.bbox
        crop = frame_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        if crop.size == 0:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        # Stage-1: bbox crop to canonical size.
        stage1 = self._resize(crop, 256, 256)
        # Stage-2: TODO use kps68/kps106 for refinement warp.
        return stage1

    @staticmethod
    def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
        import cv2

        return cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
