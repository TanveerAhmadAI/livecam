from __future__ import annotations

import argparse
import time

import numpy as np

from pipeline.offline_video import FaceSwapPipeline, PipelineOptions


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic FPS benchmark")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--model-root", default="models")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    opts = PipelineOptions(device=args.device)
    pipeline = FaceSwapPipeline(model_root=args.model_root, options=opts)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    src = np.zeros((256, 256, 3), dtype=np.uint8)
    emb = pipeline.load_source_embedding(src)

    start = time.perf_counter()
    for _ in range(args.iterations):
        _ = pipeline.process_frame(frame, emb, src)
    elapsed = time.perf_counter() - start
    fps = args.iterations / max(elapsed, 1e-6)
    print(f"Iterations: {args.iterations}")
    print(f"Elapsed: {elapsed:.3f}s")
    print(f"FPS: {fps:.2f}")


if __name__ == "__main__":
    main()
