from __future__ import annotations

from app.config import build_parser, options_from_args
from pipeline.offline_video import run_offline_video
from pipeline.realtime import run_realtime_webcam


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    options = options_from_args(args)

    if args.mode == "video":
        run_offline_video(
            input_path=args.input,
            source_path=args.source,
            output_path=args.output,
            options=options,
            model_root=args.model_root,
        )
    else:
        run_realtime_webcam(
            source_path=args.source,
            options=options,
            model_root=args.model_root,
            camera_index=args.camera_index,
        )


if __name__ == "__main__":
    main()
