from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from core.aligner import FaceAligner
from core.blender import LaplacianBlender
from core.detector import SCRFDDetector
from core.embedder import ArcFaceEmbedder
from core.landmarks import LandmarkEstimator
from core.parser import FaceParser
from core.restoration import RestorationRouter
from core.swapper import BaseSwapper, SwapRouter
from core.temporal import TemporalSmoother
from core.types import TemporalState
from core.upscaler import RealESRGANUpscaler
from utils.color import lab_color_transfer
from utils.masks import morphology_refine
from utils.video import make_video_writer, open_video_capture


@dataclass
class PipelineOptions:
    device: str = "cpu"
    enable_parsing: bool = True
    enable_restoration: bool = False
    enable_upscaling: bool = False
    enable_color_match: bool = False
    yaw_threshold: float = 25.0
    embedding_alpha: float = 0.7
    landmarks_alpha: float = 0.8
    mask_alpha: float = 0.85


class FaceSwapPipeline:
    def __init__(self, model_root: str | Path, options: PipelineOptions) -> None:
        self.model_root = Path(model_root)
        self.options = options
        device = options.device
        self.detector = SCRFDDetector(self.model_root / "insightface" / "scrfd.onnx", device=device)
        self.embedder = ArcFaceEmbedder(self.model_root / "insightface" / "arcface.onnx", device=device)
        self.landmarks = LandmarkEstimator()
        self.aligner = FaceAligner()
        self.parser = FaceParser(self.model_root / "insightface" / "face_parser.onnx", device=device)
        self.swap_router = SwapRouter(
            frontal_swapper=BaseSwapper(self.model_root / "reswapper" / "reswapper_256.onnx", device=device),
            profile_swapper=BaseSwapper(self.model_root / "hyperswap" / "hyperswap_1a_256.onnx", device=device),
            yaw_threshold=options.yaw_threshold,
        )
        self.blender = LaplacianBlender(levels=4)
        self.restoration = RestorationRouter(enabled=options.enable_restoration)
        self.upscaler = RealESRGANUpscaler(enabled=options.enable_upscaling)
        self.temporal = TemporalSmoother(
            embedding_alpha=options.embedding_alpha,
            landmarks_alpha=options.landmarks_alpha,
            mask_alpha=options.mask_alpha,
        )
        self.state = TemporalState()

    def load_source_embedding(self, source_bgr: np.ndarray) -> np.ndarray:
        emb = self.embedder.embed(source_bgr)
        smoothed = self.temporal.smooth_embedding(self.state, emb)
        return emb if smoothed is None else smoothed

    def process_frame(self, frame_bgr: np.ndarray, source_embedding: np.ndarray, source_face_bgr: np.ndarray) -> np.ndarray:
        faces = self.detector.detect(frame_bgr)
        if not faces:
            return frame_bgr

        for face in faces:
            face = self.landmarks.estimate(frame_bgr, face)
            aligned = self.aligner.align(frame_bgr, face)
            face.aligned_face = aligned
            face.embedding = self.embedder.embed(aligned)
            face.embedding = self.temporal.smooth_embedding(self.state, face.embedding)
            if face.embedding is None:
                continue
            face.similarity = float(np.dot(face.embedding, source_embedding))
            x1, y1, x2, y2 = face.bbox
            area = max(1, (x2 - x1) * (y2 - y1))
            frame_area = max(float(frame_bgr.shape[0] * frame_bgr.shape[1]), 1e-6)
            face.quality = float(min(1.0, area / frame_area))

        best = max(faces, key=lambda f: 0.6 * f.similarity + 0.4 * f.quality)
        yaw, _, _ = best.yaw_pitch_roll
        swapper = self.swap_router.choose(yaw)
        swapped = swapper.swap(source_face_bgr, best.aligned_face if best.aligned_face is not None else source_face_bgr)

        if self.options.enable_parsing:
            mask = self.parser.parse(best.aligned_face if best.aligned_face is not None else swapped)
        else:
            mask = np.ones(swapped.shape[:2], dtype=np.float32)

        mask = morphology_refine(mask)
        smoothed_mask = self.temporal.smooth_mask(self.state, mask)
        if smoothed_mask is not None:
            mask = smoothed_mask

        swapped = self.restoration.restore(swapped)
        if self.options.enable_color_match:
            swapped = lab_color_transfer(best.aligned_face if best.aligned_face is not None else swapped, swapped)

        x1, y1, x2, y2 = best.bbox
        h = max(1, y2 - y1)
        w = max(1, x2 - x1)
        import cv2

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return frame_bgr
        swapped_resized = cv2.resize(swapped, (w, h))
        mask_resized = cv2.resize(mask, (w, h))
        blended = self.blender.blend(roi, swapped_resized, mask_resized)
        out = frame_bgr.copy()
        out[y1:y2, x1:x2] = blended
        return self.upscaler.upscale(out)


def run_offline_video(
    input_path: str | Path,
    source_path: str | Path,
    output_path: str | Path,
    options: PipelineOptions,
    model_root: str | Path = "models",
) -> None:
    import cv2

    source_img = cv2.imread(str(source_path))
    if source_img is None:
        raise RuntimeError(f"Unable to read source image: {source_path}")

    pipeline = FaceSwapPipeline(model_root=model_root, options=options)
    source_embedding = pipeline.load_source_embedding(source_img)
    cap = open_video_capture(input_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer = make_video_writer(output_path, fps=fps, frame_size=(width, height))
    try:
        if frames > 0:
            iterator: Any = tqdm(range(frames), desc="Processing")
            for _ in iterator:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(pipeline.process_frame(frame, source_embedding, source_img))
        else:
            progress = tqdm(desc="Processing", unit="frame")
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    writer.write(pipeline.process_frame(frame, source_embedding, source_img))
                    progress.update(1)
            finally:
                progress.close()
    finally:
        cap.release()
        writer.release()
