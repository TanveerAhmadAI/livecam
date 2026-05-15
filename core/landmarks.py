from __future__ import annotations

import numpy as np

from core.types import FacePacket


class LandmarkEstimator:
    def estimate(self, frame_bgr: np.ndarray, face: FacePacket) -> FacePacket:
        x1, y1, x2, y2 = face.bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        kps5 = np.array(
            [
                [x1 + 0.3 * w, y1 + 0.35 * h],
                [x1 + 0.7 * w, y1 + 0.35 * h],
                [x1 + 0.5 * w, y1 + 0.5 * h],
                [x1 + 0.35 * w, y1 + 0.72 * h],
                [x1 + 0.65 * w, y1 + 0.72 * h],
            ],
            dtype=np.float32,
        )
        face.kps5 = kps5
        face.landmarks = kps5
        face.yaw_pitch_roll = (0.0, 0.0, 0.0)  # TODO: Replace with proper pose estimation.
        return face
