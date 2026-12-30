"""Command-line entry point for the volleyball tracker."""

import argparse
import math
import sys
from pathlib import Path

from .video_pipeline import (
    analysis_bounds,
    detect_teams_and_colors,
    run_pipeline,
    sampling_plan,
    wide_view,
)
from .utils import TrackerConfig


# parse command-line arguments.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="track volleyball players and the ball.")
    sample_input = Path(__file__).resolve().parent.parent / "volleyball_PS_vs_NB .mp4"
    default_input = str(sample_input) if sample_input.is_file() else None
    parser.add_argument(
        "--input",
        default=default_input,
        required=default_input is None,
        help="path to input video file or camera index.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="path for the annotated video (dashboard default: a new <input>_tracked.mp4).",
    )
    parser.add_argument("--pose-model", default="yolov8n-pose.pt", help="path to yolo pose weights (.pt).")
    parser.add_argument("--ball-model", default="yolov8n.pt", help="path to yolo ball weights (.pt).")
    parser.add_argument("--ball-class-id", type=int, default=32, help="ball class index (COCO sports ball 32, often 0 for single-class weights).")
    parser.add_argument("--pose-imgsz", type=int, default=None, help="pose inference size (CPU 640, GPU 1280).")
    parser.add_argument("--ball-imgsz", type=int, default=None, help="ball inference size (CPU 640, GPU 960).")
    parser.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold.")
    parser.add_argument("--overlay-style", choices=("ring", "box"), default="ring", help="player indicator style (default: floor rings).")
    parser.add_argument("--skeleton", action="store_true", help="show pose skeleton lines on annotated video.")
    parser.add_argument("--no-court-filter", action="store_true", help="disable center-court crowd filtering.")
    parser.add_argument("--no-net-line", action="store_true", help="hide net height guide line on annotated video.")
    parser.add_argument("--no-score-ocr", action="store_true", help="disable automatic live broadcast scoreboard OCR.")
    parser.add_argument("--frame-stride", type=int, default=0, help="process every Nth frame (default: auto 2 on >=50fps, 1 otherwise).")
    parser.add_argument("--fast", action="store_true", help="use ball size 640 and stride 3 unless a stride is specified.")
    ocr_group = parser.add_mutually_exclusive_group()
    ocr_group.add_argument("--ocr", action="store_true", dest="use_ocr", help="try OCR for scoreboard team names.")
    ocr_group.add_argument("--no-ocr", action="store_false", dest="use_ocr", help="skip initial team-name OCR. Live score OCR is controlled separately.")
    parser.set_defaults(use_ocr=False)
    parser.add_argument("--no-display", action="store_true", help="run headlessly without the browser dashboard.")
    parser.add_argument("--max-seconds", type=float, default=None, help="limit analysis to this many seconds (default: entire game).")
    parser.add_argument("--port", type=int, default=8767, help="local dashboard port.")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")
    if args.ball_class_id < 0:
        parser.error("--ball-class-id cannot be negative")
    if any(n is not None and n < 1 for n in (args.pose_imgsz, args.ball_imgsz)):
        parser.error("model image sizes must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in the range 0–65535")
    if args.frame_stride < 0:
        parser.error("--frame-stride cannot be negative")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be finite and positive")
    return args


# cli entrypoint.
def main() -> None:
    args = parse_args()
    config = TrackerConfig(
        pose_model_path=args.pose_model,
        ball_model_path=args.ball_model,
        ball_class_id=args.ball_class_id,
        pose_imgsz=args.pose_imgsz,
        ball_imgsz=640 if args.fast else args.ball_imgsz,
        conf_threshold=args.conf,
        show_skeleton=args.skeleton,
        show_net_line=not args.no_net_line,
        filter_court=not args.no_court_filter,
        overlay_style=args.overlay_style,
    )
    stride = (3 if args.frame_stride == 0 else args.frame_stride) if args.fast else args.frame_stride
    try:
        if not args.no_display:
            from .dashboard import run_dashboard

            run_dashboard(
                input_source=args.input,
                output_path=args.output,
                config=config,
                use_ocr=args.use_ocr,
                max_seconds=args.max_seconds,
                port=args.port,
                frame_stride=stride,
                score_ocr=not args.no_score_ocr,
            )
            return

        total = run_pipeline(
            input_source=args.input,
            output_path=args.output,
            config=config,
            display=False,
            use_ocr=args.use_ocr,
            max_seconds=args.max_seconds,
            frame_stride=stride,
            score_ocr=not args.no_score_ocr,
        )
        print(f"finished processing {total} frames.")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
