"""Video analysis and frame-processing pipeline."""

from contextlib import ExitStack
import math
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2

from .analytics import MatchAnalytics, meters_per_pixel
from .scoreboard_ocr import AsyncScoreboardTracker
from .tracker_engine import (
    AsyncVideoWriter,
    FramePrefetcher,
    MatchStats,
    StatsEngine,
    VolleyballTracker,
)
from .utils import (
    TrackerConfig,
    attach_stats_sidebar,
    crop_logo_beside_text,
    draw_detections,
    draw_floor_point_marker,
    draw_speed_badge,
    extract_dominant_color,
    extract_scoreboard_teams,
)


def sampling_plan(fps, frame_stride, max_seconds):
    """Return source FPS, sampling interval and optional processed frame limit."""
    if frame_stride < 0:
        raise ValueError("frame-stride cannot be negative")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max-seconds must be finite and positive")
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    stride = frame_stride or (2 if fps >= 50 else 1)
    limit = math.ceil(fps * max_seconds / stride) if max_seconds is not None else None
    return fps, stride, limit


# sample a frame ~30 seconds in (or the first available frame) to extract team names and colors.
def detect_teams_and_colors(
    cap: cv2.VideoCapture, fps: float
) -> Tuple[List[str], List[Tuple[int, int, int]]]:
    sample_idx = int(fps * 30)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0 and sample_idx >= total_frames:
        sample_idx = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_idx)
    ret, sample_frame = cap.read()
    # rewind back to the beginning for tracking
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if not ret or sample_frame is None:
        return [], []

    team_items = extract_scoreboard_teams(sample_frame)[:2]
    team_names = [t["text"] for t in team_items]
    team_colors = [
        extract_dominant_color(crop_logo_beside_text(sample_frame, t["bbox"]))
        for t in team_items
    ]
    return team_names, team_colors


def wide_view(bounds, frame_shape):
    """Screen out close-ups while allowing contacts on a partially visible court."""
    if not isinstance(bounds, tuple) or len(bounds) != 4 or not meters_per_pixel(frame_shape, bounds):
        return False
    x1, y1, x2, y2 = bounds
    return y2 < frame_shape[0] and x2 - x1 >= 1.5 * (y2 - y1)


def analysis_bounds(bounds, frame_shape):
    """Skip cropped floor masks that cannot supply a full-court scale."""
    if wide_view(bounds, frame_shape) and bounds[0] > 0 and bounds[2] < frame_shape[1]:
        return bounds
    return None


# execute the frame-by-frame tracking pipeline and return total frames processed.
def run_pipeline(
    input_source: str,
    output_path: str | None,
    config: TrackerConfig,
    display: bool = True,
    use_ocr: bool = True,
    max_seconds: float | None = None,
    frame_callback: Callable[
        [cv2.typing.MatLike, MatchStats, str | None, List[str], Dict[int, str], int, float, List[Dict]],
        None
    ]
    | None = None,
    stop_event: threading.Event | None = None,
    analytics: MatchAnalytics | None = None,
    frame_stride: int = 1,
    score_ocr: bool = False,
    on_scoreboard: Callable[[Tuple[int, int], List[str], str], None] | None = None,
    on_team_stats: Callable[[Dict[str, Dict[str, int]]], None] | None = None,
) -> int:
    if output_path and not input_source.isdigit():
        source_file, target = Path(input_source), Path(output_path)
        if source_file.resolve() == target.resolve() or (
            source_file.is_file() and target.exists() and source_file.samefile(target)
        ):
            raise ValueError("Choose an output file different from the original recording.")

    source = int(input_source) if input_source.isdigit() else input_source
    with ExitStack() as cleanup:
        resources = cleanup.enter_context(ExitStack())
        cap = cv2.VideoCapture(source)
        resources.callback(cap.release)
        if display:
            resources.callback(cv2.destroyAllWindows)
        if not cap.isOpened():
            raise FileNotFoundError(f"could not open video source: {input_source}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, stride, max_frames = sampling_plan(cap.get(cv2.CAP_PROP_FPS), frame_stride, max_seconds)
        effective_fps = fps / stride
        sidebar_w = config.sidebar_width

        team_names: List[str] = []
        team_colors: List[Tuple[int, int, int]] = []
        if use_ocr and not input_source.isdigit():
            team_names, team_colors = detect_teams_and_colors(cap, fps)
            if team_names:
                print(f"detected teams: {team_names}")
        display_teams = [
            team_names[index].strip()
            if index < len(team_names) and team_names[index].strip()
            else f"Team {chr(ord('A') + index)}"
            for index in range(2)
        ]

        async_writer: AsyncVideoWriter | None = None
        tmp_output_path: Path | None = None
        final_output_path: Path | None = None
        if output_path:
            final_output_path = Path(output_path)
            final_output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=final_output_path.parent, prefix=".volley-", suffix=final_output_path.suffix, delete=False
            ) as temp:
                tmp_output_path = Path(temp.name)
            cleanup.callback(tmp_output_path.unlink, missing_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            raw_writer = cv2.VideoWriter(str(tmp_output_path), fourcc, effective_fps, (width + sidebar_w, height))
            if not raw_writer.isOpened():
                raw_writer.release()
                raise RuntimeError(f"Could not open video writer for {output_path}")
            async_writer = AsyncVideoWriter(raw_writer)
            resources.callback(async_writer.release)

        net_y = int(height * config.net_y_ratio)
        event_banner_frames = max(1, int(round(effective_fps)))
        tracker = VolleyballTracker(config, fps=effective_fps)
        resources.callback(tracker.close)
        stats_engine = StatsEngine(
            net_y=float(net_y), fps=effective_fps, frame_height=float(height), frame_width=float(width)
        )
        match_analytics = analytics if analytics is not None else MatchAnalytics()
        scoreboard_tracker = (
            AsyncScoreboardTracker(sample_interval_frames=max(15, round(effective_fps * 1.2)), confirm_count=2)
            if score_ocr and not input_source.isdigit()
            else None
        )
        if scoreboard_tracker:
            resources.callback(scoreboard_tracker.close)
        prefetcher = FramePrefetcher(
            cap, stride=stride, max_frames=max_frames, stop_event=stop_event
        )
        resources.callback(prefetcher.close)
        score_source = "unavailable"
        last_event: str | None = None
        last_event_frame = -event_banner_frames * 2
        last_point_marker: Tuple[Tuple[float, float], str, int] | None = None
        frame_count = 0
        completed_cleanly = False

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if max_frames is not None and frame_count >= max_frames:
                    completed_cleanly = True
                    break

                item = prefetcher.read()
                if item is None:
                    completed_cleanly = stop_event is None or not stop_event.is_set()
                    if not frame_count and completed_cleanly:
                        raise RuntimeError("No video frames could be decoded")
                    break
                raw_frame_idx, frame = item
                frame_time = raw_frame_idx / fps if fps > 0 else 0.0

                if scoreboard_tracker is not None:
                    scoreboard_tracker.update(frame_count, frame)
                    locked, score, names = scoreboard_tracker.snapshot()
                    if locked:
                        if names:
                            display_teams = list(names)
                        if score_source != "ocr":
                            last_point_marker = None
                            last_event = None
                        score_source = "ocr"
                        stats_engine.allow_floor_points = False
                        stats_engine.set_score(*score)

                players, ball_pos, ball_trail = tracker.process_frame(frame)
                raw_bounds = getattr(tracker, "last_court_bounds", None)
                court_bounds = analysis_bounds(raw_bounds, frame.shape)
                raw_vel = getattr(tracker, "last_ball_vel", (0.0, 0.0))
                ball_vel = raw_vel if isinstance(raw_vel, tuple) and len(raw_vel) == 2 else (0.0, 0.0)
                # Predicted positions are useful for drawing through occlusions only.
                ball_source = getattr(tracker, "last_ball_source", None)
                observed = None if ball_source in ("kalman", "motion") else ball_pos
                contact_ball = observed if wide_view(raw_bounds, frame.shape) or not config.filter_court else None
                event = stats_engine.update(frame_count, players, contact_ball, court_bounds=court_bounds)
                with match_analytics.lock:
                    inst_speed = match_analytics.update_frame(
                        frame_time, frame.shape, players, observed, court_bounds=court_bounds
                    )
                    if event is not None:
                        last_event = "Est. " + event
                        last_event_frame = frame_count
                        if stats_engine.last_point_team is not None:
                            score_source = "floor"
                            last_point_marker = (stats_engine.last_point_pos, stats_engine.last_point_team, frame_count)
                        else:
                            pm = re.search(r"#(\d+)", event)
                            match_analytics.record_action(
                                frame_time, frame.shape, event, int(pm.group(1)) if pm else None,
                                observed, ball_vel=ball_vel, court_bounds=court_bounds,
                                speed_kmh=inst_speed, frame_index=raw_frame_idx, fps=effective_fps,
                            )
                        print(f"[frame {raw_frame_idx}] estimate: {event}")

                current_score = (stats_engine.score["A"], stats_engine.score["B"])
                if on_scoreboard is not None:
                    on_scoreboard(current_score, list(display_teams), score_source)

                # keep event text visible for ~1 real second regardless of video fps
                visible_event = (
                    last_event if (frame_count - last_event_frame) < event_banner_frames else None
                )

                annotated = draw_detections(
                    frame,
                    players,
                    ball_pos,
                    ball_trail,
                    net_y=net_y if config.show_net_line else None,
                    last_event=visible_event,
                    show_skeleton=config.show_skeleton,
                    style=config.overlay_style,
                )
                draw_speed_badge(
                    annotated,
                    match_analytics.last_ball_speed_kmh,
                    match_analytics.max_ball_speed_kmh,
                )
                if last_point_marker is not None:
                    m_pos, m_team, m_frame = last_point_marker
                    age = frame_count - m_frame
                    if 0 <= age < event_banner_frames:
                        draw_floor_point_marker(annotated, m_pos, m_team, age / float(event_banner_frames))
                    else:
                        last_point_marker = None
                team_stats_dict = {
                    side: {
                        "attacks": ts.attacks,
                        "sets": ts.sets,
                        "digs": ts.digs,
                        "blocks": ts.blocks,
                        "serves": ts.serves,
                    }
                    for side, ts in stats_engine.team_stats.items()
                }
                if on_team_stats is not None:
                    on_team_stats(team_stats_dict)

                footer = f"{int(frame_time // 60)}:{int(frame_time % 60):02d}  |  frame {raw_frame_idx}"
                hud = stats_engine.stats.as_hud_dict()
                if match_analytics.max_ball_speed_kmh >= 15.0:
                    hud["peak speed"] = f"{match_analytics.max_ball_speed_kmh:.0f} km/h"
                dashboard_frame = attach_stats_sidebar(
                    annotated,
                    hud,
                    sidebar_width=sidebar_w,
                    teams=display_teams,
                    team_colors=team_colors,
                    footer_text=footer,
                    score=current_score if score_source != "unavailable" else None,
                    score_source=score_source,
                    team_stats=team_stats_dict,
                )

                if async_writer is not None:
                    async_writer.write(dashboard_frame)

                if frame_callback is not None:
                    mid_x = (court_bounds[0] + court_bounds[2]) / 2.0 if court_bounds else width / 2.0
                    frame_callback(
                        annotated,
                        stats_engine.stats,
                        event,
                        display_teams,
                        {
                            player["id"]: (
                                "A"
                                if player.get("foot", ((player["bbox"][0] + player["bbox"][2]) / 2.0,))[0] < mid_x
                                else "B"
                            )
                            for player in players
                        },
                        raw_frame_idx,
                        fps,
                        players,
                    )

                if display:
                    cv2.imshow("volleyball tracker", dashboard_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        completed_cleanly = True
                        break

                frame_count += 1
        finally:
            resources.close()

        if completed_cleanly and frame_count and tmp_output_path:
            if not tmp_output_path.stat().st_size:
                raise RuntimeError("Video encoder produced an empty output")
            os.replace(tmp_output_path, final_output_path)

    return frame_count
