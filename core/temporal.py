from __future__ import annotations

import numpy as np

from core.types import TemporalState


class TemporalSmoother:
    def __init__(self, embedding_alpha: float = 0.7, landmarks_alpha: float = 0.8, mask_alpha: float = 0.85) -> None:
        self.embedding_alpha = embedding_alpha
        self.landmarks_alpha = landmarks_alpha
        self.mask_alpha = mask_alpha

    def smooth_embedding(self, state: TemporalState, current: np.ndarray | None) -> np.ndarray | None:
        if current is None:
            return state.embedding_ema
        if state.embedding_ema is None:
            state.embedding_ema = current
        else:
            state.embedding_ema = self.embedding_alpha * state.embedding_ema + (1 - self.embedding_alpha) * current
            norm = np.linalg.norm(state.embedding_ema) + 1e-6
            state.embedding_ema = state.embedding_ema / norm
        return state.embedding_ema

    def smooth_landmarks(self, state: TemporalState, current: np.ndarray | None) -> np.ndarray | None:
        if current is None:
            return state.landmarks_ema
        if state.landmarks_ema is None:
            state.landmarks_ema = current
        else:
            state.landmarks_ema = self.landmarks_alpha * state.landmarks_ema + (1 - self.landmarks_alpha) * current
        return state.landmarks_ema

    def smooth_mask(self, state: TemporalState, current: np.ndarray | None) -> np.ndarray | None:
        if current is None:
            return state.mask_ema
        # TODO: optional optical-flow-based warping of previous mask before EMA.
        if state.mask_ema is None:
            state.mask_ema = current
        else:
            state.mask_ema = self.mask_alpha * state.mask_ema + (1 - self.mask_alpha) * current
        return state.mask_ema
