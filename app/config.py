from __future__ import annotations

import argparse

from pipeline.offline_video import PipelineOptions


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--model-root", default="models")
    parser.add_argument("--disable-parsing", action="store_true")
    parser.add_argument("--enable-restoration", action="store_true")
    parser.add_argument("--enable-upscaling", action="store_true")
    parser.add_argument("--enable-color-match", action="store_true")
    parser.add_argument("--yaw-threshold", type=float, default=25.0)
    parser.add_argument("--embedding-alpha", type=float, default=0.7)
    parser.add_argument("--landmarks-alpha", type=float, default=0.8)
    parser.add_argument("--mask-alpha", type=float, default=0.85)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LiveCam high-fidelity face swap pipeline skeleton")
    sub = parser.add_subparsers(dest="mode", required=True)

    video = sub.add_parser("video", help="Offline video processing")
    video.add_argument("--input", required=True)
    video.add_argument("--source", required=True)
    video.add_argument("--output", required=True)
    _add_common_flags(video)

    webcam = sub.add_parser("webcam", help="Realtime webcam processing")
    webcam.add_argument("--source", required=True)
    webcam.add_argument("--camera-index", type=int, default=0)
    _add_common_flags(webcam)

    return parser


def options_from_args(args: argparse.Namespace) -> PipelineOptions:
    return PipelineOptions(
        device=args.device,
        enable_parsing=not args.disable_parsing,
        enable_restoration=args.enable_restoration,
        enable_upscaling=args.enable_upscaling,
        enable_color_match=args.enable_color_match,
        yaw_threshold=args.yaw_threshold,
        embedding_alpha=args.embedding_alpha,
        landmarks_alpha=args.landmarks_alpha,
        mask_alpha=args.mask_alpha,
    )
