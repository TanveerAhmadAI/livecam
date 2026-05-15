from __future__ import annotations

from pathlib import Path

from pipeline.offline_video import FaceSwapPipeline, PipelineOptions


def run_realtime_webcam(
    source_path: str | Path,
    options: PipelineOptions,
    model_root: str | Path = "models",
    camera_index: int = 0,
) -> None:
    import cv2

    source_img = cv2.imread(str(source_path))
    if source_img is None:
        raise RuntimeError(f"Unable to read source image: {source_path}")

    pipeline = FaceSwapPipeline(model_root=model_root, options=options)
    source_embedding = pipeline.load_source_embedding(source_img)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_index}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out = pipeline.process_frame(frame, source_embedding, source_img)
            cv2.imshow("LiveCam Face Swap Skeleton", out)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
