import csv
from copy import deepcopy
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from .analytics import MatchAnalytics, export_datavolley, export_html_report
from .tracker_engine import MatchStats
from .seek_preview import SeekPreview
from .ball_motion import BallMotion
from .utils import TrackerConfig, KP_LEFT_WRIST, KP_RIGHT_WRIST


def _is_trusted_local_request(
    host: str | None,
    origin: str | None,
    fetch_site: str | None,
    port: int,
    *,
    require_origin: bool = False,
) -> bool:
    if not host or (
        fetch_site is not None and fetch_site not in ("same-origin", "none")
    ):
        return False
    allowed_authorities = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if port == 80:
        allowed_authorities.update(("127.0.0.1", "localhost"))
    host = host.lower()
    if host not in allowed_authorities:
        return False
    if origin is None:
        return not require_origin
    if origin == "null":
        return False

    scheme, separator, origin_authority = origin.partition("://")
    origin_authority = origin_authority.lower()
    return (
        separator == "://"
        and scheme.lower() == "http"
        and origin_authority == host
        and origin_authority in allowed_authorities
    )


class DashboardState:
    _CONTACTS = {"spike": "attack", "dig / pass": "dig", "serve": "serve", "set": "set", "block": "block"}
    _EVENTS = {
        "attack_error",
        "attack",
        "kill",
        "reception",
        "block_attempt",
        "block",
        "serve_in",
        "serve_error",
    }

    def __init__(self) -> None:
        self._analytics = MatchAnalytics()
        self._condition = threading.Condition(self._analytics.lock)
        self._stride = 1
        self._source_frames = 0
        self._timeline_revision = 0
        self._revision = 0
        self._highlights: list[bytes] = []
        self._ball_points = []
        self._latest_frame: bytes | None = None
        self._status = "starting"
        self._error: str | None = None
        self._frame_count = 0
        self._total_frames: int | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._output_ready = False
        self._fps = 30.0
        self._last_event: str | None = None
        self._last_jpeg_time: float = 0.0
        self._automatic = {"attacks": 0, "sets": 0, "digs": 0, "blocks": 0, "serves": 0}
        self._events: List[Dict] = []
        self._teams = ["Team A", "Team B"]
        self._teams_edited = False
        self._score = {"A": 0, "B": 0}
        self._score_source = "unavailable"
        self._auto_score = self._score.copy()
        self._auto_source = "unavailable"
        self._removed_points = {"A": 0, "B": 0}
        self._team_cv_stats = {side: self._automatic.copy() for side in ("A", "B")}
        self._manual_history: List[tuple] = []
        self._manual_stats = {
            team: {
                "attacks": 0,
                "kills": 0,
                "attack_errors": 0,
                "receptions": 0,
                "blocks": 0,
                "block_attempts": 0,
                "serves": 0,
                "serves_in": 0,
            }
            for team in ("A", "B")
        }

    def mark_running(self, fps: float = 30.0, total_frames: int | None = None, stride: int = 1) -> None:
        with self._condition:
            self._fps = fps
            self._stride = stride
            self._total_frames = total_frames if total_frames and total_frames > 0 else None
            self._started_at = time.monotonic()
            self._finished_at = None
            self._status = "running"
            self._condition.notify_all()

    def publish_frame(
        self,
        frame: np.ndarray,
        stats: MatchStats,
        event: str | None,
        detected_teams: List[str],
        player_sides: Dict[int, str],
        frame_index: int,
        fps: float,
        players: List[Dict] | None = None,
    ) -> None:
        boxes = []
        for player in players or []:
            box = [int(player["id"]), *map(int, player["bbox"])]
            points = player.get("keypoints")
            if points is not None:
                for wrist in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                    x, y = map(int, points[wrist][:2])
                    if x > 0 and y > 0:
                        box.extend((x, y))
            boxes.append(box)
        # Store compact coordinates without retaining images or model tensors.
        overlay = json.dumps(boxes, separators=(",", ":")).encode()

        # Throttle preview JPEG encoding to ~15 fps so high-FPS analysis isn't slowed by JPEG work
        now_mono = time.monotonic()
        encoded_bytes: bytes | None = None
        if self._latest_frame is None or (now_mono - self._last_jpeg_time) >= 0.065:
            h, w = frame.shape[:2]
            if w > 800:
                preview_frame = cv2.resize(frame, (800, int(h * 800 / w)), interpolation=cv2.INTER_AREA)
            else:
                preview_frame = frame
            success, encoded = cv2.imencode(".jpg", preview_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not success:
                raise RuntimeError("could not encode a dashboard video frame")
            encoded_bytes = encoded.tobytes()
            self._last_jpeg_time = now_mono

        with self._condition:
            if not self._teams_edited:
                for index, name in enumerate(detected_teams[:2]):
                    if name and not name.startswith("Team "):
                        self._teams[index] = name
            if encoded_bytes is not None:
                self._latest_frame = encoded_bytes
            self._highlights.append(overlay)
            self._ball_points.append(self._analytics.preview_ball)
            self._frame_count += 1
            self._fps = fps
            self._source_frames = frame_index + self._stride
            if event is not None:
                self._last_event = event
                player_match = re.search(r"#(\d+)", event)
                point_match = re.match(r"^point\s+([AB])\b", event)
                action = (
                    "point" if point_match
                    else "serve" if event.startswith("possible serve")
                    else "spike" if event.startswith("attack")
                    else "dig / pass" if event.startswith("dig")
                    else "set" if event.startswith("set")
                    else "block" if event.startswith("block")
                    else "unknown"
                )
                player_id = int(player_match.group(1)) if player_match else None
                team_side = (
                    point_match.group(1) if point_match
                    else (player_sides.get(player_id) if player_id is not None else None)
                )
                # Derive totals from the editable timeline so a later frame
                # cannot restore counts that the user has corrected.
                self._count_contact(action, team_side)
                self._events.append(
                    {
                        "frame": frame_index,
                        "time": frame_index / fps if fps > 0 else 0,
                        "action": action,
                        "label": event,
                        "player_id": player_id,
                        "team": team_side,
                        "automatic": self._automatic.copy(),
                    }
                )
            if encoded_bytes is not None:
                self._revision += 1
            self._condition.notify_all()

    def finish(self, frame_count: int, output_ready: bool) -> None:
        with self._condition:
            self._frame_count = frame_count
            self._output_ready = output_ready
            self._finished_at = time.monotonic()
            self._status = "finished"
            self._condition.notify_all()

    def fail(self, message: str) -> None:
        with self._condition:
            self._status = "error"
            self._error = message
            self._finished_at = time.monotonic()
            self._condition.notify_all()

    def set_teams(self, names: List[str]) -> None:
        if len(names) != 2 or any(not name.strip() for name in names):
            raise ValueError("enter a name for both teams")
        cleaned = [name.strip()[:40] for name in names]
        with self._condition:
            self._teams = cleaned
            self._teams_edited = True
            self._condition.notify_all()

    def add_point(self, team: str) -> None:
        if team not in ("A", "B"):
            raise ValueError("team must be A or B")
        with self._condition:
            self._manual_history.append((
                "point", self._score.copy(), self._score_source, self._analytics.rotations.copy(),
                self._analytics.serving_team, deepcopy(self._analytics.rotation_points)
            ))
            self._score[team] += 1
            self._score_source = "manual"
            self._analytics.record_point(team)
            self._condition.notify_all()

    def sync_scoreboard(self, score: tuple, teams: List[str], source: str) -> None:
        if source not in ("floor", "ocr", "unavailable"):
            raise ValueError("invalid score source")
        with self._condition:
            if not self._teams_edited:
                for i, name in enumerate(teams[:2]):
                    if name and not name.startswith("Team "):
                        self._teams[i] = name
            self._auto_source = source
            self._auto_score = {
                side: max(0, int(value) - (self._removed_points[side] if source == "floor" else 0))
                for side, value in zip(("A", "B"), score)
            }
            if self._score_source != "manual":
                self._score = self._auto_score.copy()
                self._score_source = source
            self._condition.notify_all()

    def follow_score(self) -> None:
        with self._condition:
            self.reset_score()
            self._score_source = self._auto_source
            self._score = self._auto_score.copy()

    def _count_contact(self, action, team):
        if action in self._CONTACTS:
            key = self._CONTACTS[action] + "s"
            self._automatic[key] += 1
            if team in self._team_cv_stats:
                self._team_cv_stats[team][key] += 1

    def _recount_events(self):
        self._automatic = dict.fromkeys(self._automatic, 0)
        self._team_cv_stats = {side: self._automatic.copy() for side in ("A", "B")}
        for ev in self._events:
            self._count_contact(ev["action"], ev["team"])
            ev["automatic"] = self._automatic.copy()
        self._last_event = self._events[-1]["label"] if self._events else None
        self._timeline_revision += 1

    def rotate_team(self, team: str, rotation: int | None = None) -> None:
        with self._condition:
            if rotation is None:
                self._analytics.rotate_team(team)
            else:
                self._analytics.set_rotation(team, int(rotation))
            self._condition.notify_all()

    def edit_timeline_event(self, frame: int, action: str | None = None, delete: bool = False) -> bool:
        with self._condition:
            for idx, ev in enumerate(self._events):
                if ev["frame"] == frame:
                    if delete:
                        self._events.pop(idx)
                        if ev["action"] == "point":
                            team = ev["team"]
                            self._removed_points[team] += 1
                            if self._auto_source == "floor":
                                self._auto_score[team] = max(0, self._auto_score[team] - 1)
                                if self._score_source == "floor":
                                    self._score = self._auto_score.copy()
                    elif action in self._CONTACTS and ev["action"] != "point":
                        ev["edited"] = True
                        ev["action"] = action
                        pid = ev.get("player_id")
                        ev["label"] = f"{action} (#{pid})" if pid is not None else action
                    else:
                        raise ValueError("unsupported action label")
                    self._analytics.correct_action(frame, None if delete else self._CONTACTS[action])
                    self._recount_events()
                    self._condition.notify_all()
                    return True
            return False

    def analytics_snapshot(self) -> Dict:
        with self._condition:
            return self._analytics.snapshot()

    def reset_score(self) -> None:
        with self._condition:
            self._score = {"A": 0, "B": 0}
            self._score_source = "manual"
            self._analytics.reset_points()
            self._manual_history = [item for item in self._manual_history if item[0] != "point"]
            self._condition.notify_all()

    def record_event(self, team: str, event: str) -> None:
        if team not in ("A", "B"):
            raise ValueError("team must be A or B")
        if event not in self._EVENTS:
            raise ValueError("unsupported event")

        with self._condition:
            stats = self._manual_stats[team]
            deltas: List[str] = []
            if event == "attack":
                stats["attacks"] += 1
                deltas = ["attacks"]
            elif event == "attack_error":
                stats["attacks"] += 1
                stats["attack_errors"] += 1
                deltas = ["attacks", "attack_errors"]
            elif event == "kill":
                stats["attacks"] += 1
                stats["kills"] += 1
                deltas = ["attacks", "kills"]
            elif event == "reception":
                stats["receptions"] += 1
                deltas = ["receptions"]
            elif event == "block_attempt":
                stats["block_attempts"] += 1
                deltas = ["block_attempts"]
            elif event == "block":
                stats["blocks"] += 1
                stats["block_attempts"] += 1
                deltas = ["blocks", "block_attempts"]
            elif event == "serve_in":
                stats["serves"] += 1
                stats["serves_in"] += 1
                deltas = ["serves", "serves_in"]
            elif event == "serve_error":
                stats["serves"] += 1
                deltas = ["serves"]
            self._manual_history.append(("stat", team, tuple(deltas)))
            self._condition.notify_all()

    def undo_last(self) -> bool:
        with self._condition:
            if not self._manual_history:
                return False
            entry = self._manual_history.pop()
            if entry[0] == "point":
                _, score, source, rotations, serving, points = entry
                self._analytics.rotations = rotations
                self._analytics.serving_team = serving
                self._analytics.rotation_points = points
                self._score_source = source if source == "manual" else self._auto_source
                self._score = score if source == "manual" else self._auto_score.copy()
            elif entry[0] == "stat":
                team, deltas = entry[1], entry[2]
                stats = self._manual_stats[team]
                for key in deltas:
                    stats[key] = max(0, stats[key] - 1)
            self._condition.notify_all()
            return True

    def reset_manual_stats(self) -> None:
        with self._condition:
            for stats in self._manual_stats.values():
                for key in stats:
                    stats[key] = 0
            self._manual_history = [item for item in self._manual_history if item[0] != "stat"]
            self._condition.notify_all()

    def next_frame(self, after_revision: int, timeout: float = 1.0):
        with self._condition:
            self._condition.wait_for(
                lambda: self._revision > after_revision
                or self._status in ("finished", "error"),
                timeout=timeout,
            )
            if self._revision > after_revision:
                return self._revision, self._latest_frame
            return self._revision, None

    def snapshot(self) -> Dict:
        with self._condition:
            teams = []
            for team_id, name in zip(("A", "B"), self._teams):
                stats = self._manual_stats[team_id].copy()
                stats["hitting_pct"] = (
                    round((stats["kills"] - stats["attack_errors"]) / stats["attacks"], 3)
                    if stats["attacks"] else None
                )
                stats["kill_pct"] = (
                    round(stats["kills"] / stats["attacks"] * 100, 1)
                    if stats["attacks"]
                    else None
                )
                stats["serve_pct"] = (
                    round(stats["serves_in"] / stats["serves"] * 100, 1)
                    if stats["serves"]
                    else None
                )
                stats["block_pct"] = (
                    round(stats["blocks"] / stats["block_attempts"] * 100, 1)
                    if stats["block_attempts"]
                    else None
                )
                teams.append({"id": team_id, "name": name, "stats": stats})

            progress_pct = None
            processing_fps = None
            eta_seconds = None
            if self._started_at is not None:
                now = self._finished_at if self._finished_at is not None else time.monotonic()
                elapsed = max(now - self._started_at, 0.001)
                if self._frame_count > 0:
                    processing_fps = round(self._frame_count / elapsed, 1)
                if self._total_frames:
                    progress_pct = round(min(100.0, (self._frame_count / self._total_frames) * 100.0), 1)
                    if processing_fps and processing_fps > 0 and self._status == "running":
                        remaining = max(0, self._total_frames - self._frame_count)
                        eta_seconds = round(remaining / processing_fps)

            return {
                "status": self._status,
                "error": self._error,
                "frames": self._frame_count,
                "total_frames": self._total_frames,
                "progress_pct": progress_pct,
                "processing_fps": processing_fps,
                "eta_seconds": eta_seconds,
                "fps": self._fps,
                "source_frames": self._source_frames,
                "frame_stride": self._stride,
                "timeline_revision": self._timeline_revision,
                "event_count": len(self._events),
                "output_ready": self._output_ready,
                "last_event": self._last_event,
                "events": [ev.copy() for ev in self._events[-20:]],
                "automatic": self._automatic.copy(),
                "team_cv_stats": {k: v.copy() for k, v in self._team_cv_stats.items()},
                "score": self._score.copy(),
                "score_source": self._score_source,
                "team_name_source": "manual" if self._teams_edited else (
                    "placeholder" if self._teams == ["Team A", "Team B"] else "ocr"
                ),
                "can_undo": bool(self._manual_history),
                "teams": teams,
            }

    def export_data(self) -> Dict:
        with self._condition:
            snap = self.snapshot()
            data = {k: snap[k] for k in (
                "score", "score_source", "teams", "team_name_source", "automatic", "team_cv_stats",
                "fps", "frames", "frame_stride", "status"
            )}
            if self._score_source == "unavailable":
                data["score"] = {"A": None, "B": None}
            data["timeline"] = [ev.copy() for ev in self._events]
            data["analytics"] = self._analytics.snapshot()
            data["notes"] = {
                "automatic": "Estimated contacts including timeline corrections. Track IDs are temporary.",
                "sides": "A is image left and B is image right. Scoreboard order may differ.",
                "rotations": "Manual points only. Starts at R1 unless adjusted.",
                "spatial": "Approximate side view. Projected directions are not observed landings.",
            }
            return data

    def export_csv(self) -> bytes:
        data = self.export_data()
        def csv_text(value):
            return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["section", "team_or_frame", "metric_or_action", "value_or_time_s", "detail"])
        for team in data["teams"]:
            score = data["score"][team["id"]] if data["score_source"] != "unavailable" else ""
            writer.writerow(["score", csv_text(team["name"]), "points", score, data["score_source"]])
            for key, val in team["stats"].items():
                writer.writerow(["manual_stat", csv_text(team["name"]), key, "" if val is None else val, ""])
        for key, val in data["automatic"].items():
            writer.writerow(["cv_estimate", "match", key, val, ""])
        for ev in data["timeline"]:
            team_label = {"A": "Left", "B": "Right"}.get(ev.get("team"), "Unknown side")
            writer.writerow([
                "timeline",
                ev["frame"],
                ev["action"],
                round(ev["time"], 2),
                f"{team_label} {ev['label']} ({'edited' if ev.get('edited') else 'estimate'})",
            ])
        return buf.getvalue().encode("utf-8")

    def highlights(self, start: int) -> bytes:
        with self._condition:
            # API offsets use the recording clock, even with sampled inference.
            stop = min(start + 180, len(self._highlights) * self._stride)
            batch = [self._highlights[i // self._stride] for i in range(start, stop)]
        return b"[" + b",".join(batch) + b"]"

    def tracks(self, start: int) -> bytes:
        """Serve both overlays on the same source clock, with explicit gaps."""
        with self._condition:
            boxes = self.highlights(start)
            stop = min(start + 180, len(self._ball_points) * self._stride)
            ball = [self._ball_points[i // self._stride] for i in range(start, stop)]
        return b'{"players":' + boxes + b',"ball":' + json.dumps(ball).encode() + b"}"

    def timeline(self) -> Dict:
        with self._condition:
            return {"fps": self._fps, "events": [ev.copy() for ev in self._events]}


def run_dashboard(
    input_source: str,
    output_path: str | None,
    config: TrackerConfig,
    use_ocr: bool,
    max_seconds: float | None,
    port: int,
    frame_stride: int = 1,
    score_ocr: bool = True,
) -> None:
    from .video_pipeline import run_pipeline, sampling_plan

    if not input_source.isdigit() and output_path is None:
        original = Path(input_source).resolve()
        candidate = original.with_name(f"{original.stem}_tracked.mp4")
        index = 2
        while candidate.exists():
            candidate = original.with_name(f"{original.stem}_tracked_{index}.mp4")
            index += 1
        output_path = str(candidate)
    if output_path is not None:
        output_path = str(Path(output_path).resolve())

    source_path = Path(input_source).resolve() if not input_source.isdigit() else None
    if source_path and not source_path.is_file():
        source_path = None
    if source_path and str(source_path) == output_path:
        raise ValueError("Choose an output file different from the original recording.")

    state = DashboardState()
    stop_event = threading.Event()
    ball_motion = BallMotion(source_path) if source_path else None
    preview = SeekPreview(source_path, config) if source_path else None

    def process_video() -> None:
        try:
            fps = 30.0
            total_frames = None
            if source_path:
                probe = cv2.VideoCapture(str(source_path))
                fps = probe.get(cv2.CAP_PROP_FPS) or fps
                raw_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                probe.release()
                if raw_count > 0:
                    total_frames = raw_count
            fps, stride, limit = sampling_plan(fps, frame_stride, max_seconds)
            if total_frames:
                total_frames = (total_frames + stride - 1) // stride
                if limit:
                    total_frames = min(total_frames, limit)
            state.mark_running(fps, total_frames=total_frames, stride=stride)
            total = run_pipeline(
                input_source=input_source,
                output_path=output_path,
                config=config,
                display=False,
                use_ocr=use_ocr,
                max_seconds=max_seconds,
                frame_callback=state.publish_frame,
                stop_event=stop_event,
                analytics=state._analytics,
                frame_stride=frame_stride,
                score_ocr=score_ocr,
                on_scoreboard=state.sync_scoreboard,
            )
            state.finish(total, bool(output_path and Path(output_path).is_file()))
        except Exception as exc:
            state.fail(str(exc))
            print(f"video processing failed: {exc}")

    html = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            if not _is_trusted_local_request(
                self.headers.get("Host"),
                self.headers.get("Origin"),
                self.headers.get("Sec-Fetch-Site"),
                self.server.server_port,
            ):
                self._send_json({"error": "untrusted local request"}, status=403)
                return
            if route.startswith(("/api/preview/", "/api/ball/")) and (
                self.headers.get("X-Dashboard-Request") != "1"
            ):
                self._send_json({"error": "dashboard request header required"}, status=403)
                return
            if route == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if route == "/api/state":
                self._send_json({**state.snapshot(), "has_recording": source_path is not None})
                return

            if route == "/api/analytics":
                self._send_json(state.analytics_snapshot())
                return

            if route == "/api/export.dvw":
                body = export_datavolley(state.export_data())
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="volleyball_match.dvw"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/api/report.html":
                body = export_html_report(state.export_data())
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Disposition", 'inline; filename="volleyball_report.html"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/api/export.json":
                body = json.dumps(state.export_data(), indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="volleyball_match.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/api/export.csv":
                body = state.export_csv()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="volleyball_match.csv"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            ball = re.fullmatch(r"/api/ball/([0-9]{1,10})", route)
            if ball and ball_motion:
                try:
                    frames = ball_motion.read(int(ball[1]))
                except Exception as exc:
                    print(f"Ball motion detection failed: {exc}")
                    self._send_json({"error": "Ball tracking unavailable"}, status=503)
                    return
                self._send_json({"frames": frames})
                return

            seek = re.fullmatch(r"/api/preview/([0-9]{1,10})", route)
            if seek and preview:
                try:
                    batch = preview.read(int(seek[1]))
                except Exception as exc:
                    print(f"Preview detection failed: {exc}")
                    self._send_json({"error": "Preview unavailable"}, status=503)
                    return
                self._send_json({"frames": batch})
                return

            match = re.fullmatch(r"/api/(tracks|highlights)/([0-9]{1,10})", route)
            if match:
                read = state.tracks if match[1] == "tracks" else state.highlights
                body = read(int(match[2]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/api/timeline":
                self._send_json(state.timeline())
                return

            if route in ("/recording", "/output.mp4"):
                video_path = source_path if route == "/recording" else (
                    Path(output_path) if output_path else None
                )
                if (video_path is None or not video_path.is_file()
                        or (route == "/output.mp4" and not state.snapshot()["output_ready"])):
                    self._send_json({"error": "video is not ready"}, status=404)
                    return

                file_size = video_path.stat().st_size
                range_header = self.headers.get("Range")
                start, end = 0, file_size - 1
                status = 200
                if range_header:
                    try:
                        unit, value = range_header.split("=", 1)
                        if unit != "bytes":
                            raise ValueError("unsupported range unit")
                        start_text, end_text = value.split("-", 1)
                        if start_text:
                            start = int(start_text)
                            end = min(int(end_text), file_size - 1) if end_text else file_size - 1
                        else:
                            suffix_length = int(end_text)
                            start = max(file_size - suffix_length, 0)
                        if start < 0 or start >= file_size or end < start:
                            raise ValueError("invalid range")
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.end_headers()
                        return
                    status = 206

                content_length = end - start + 1
                self.send_response(status)
                self.send_header("Content-Type", mimetypes.guess_type(video_path)[0] or "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(content_length))
                if status == 206:
                    self.send_header(
                        "Content-Range", f"bytes {start}-{end}/{file_size}"
                    )
                self.end_headers()
                try:
                    with video_path.open("rb") as video_file:
                        video_file.seek(start)
                        remaining = content_length
                        while remaining:
                            chunk = video_file.read(min(1024 * 1024, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            if route == "/video.mjpg":
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                revision = -1
                try:
                    while True:
                        revision, frame = state.next_frame(revision)
                        if frame is None:
                            if state.snapshot()["status"] in ("finished", "error"):
                                return
                            continue
                        self.wfile.write(
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                            + frame
                            + b"\r\n"
                        )
                except (BrokenPipeError, ConnectionResetError):
                    return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if not _is_trusted_local_request(
                self.headers.get("Host"),
                self.headers.get("Origin"),
                self.headers.get("Sec-Fetch-Site"),
                self.server.server_port,
                require_origin=True,
            ):
                self._send_json({"error": "untrusted local request"}, status=403)
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, status=415)
                return
            route = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 4096:
                    raise ValueError("invalid request size")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("expected a JSON object")
                if route == "/api/teams":
                    names = payload.get("teams")
                    if not isinstance(names, list) or not all(
                        isinstance(name, str) for name in names
                    ):
                        raise ValueError("teams must contain two names")
                    state.set_teams(names)
                elif route == "/api/event":
                    state.record_event(payload.get("team"), payload.get("event"))
                elif route == "/api/point":
                    state.add_point(payload.get("team"))
                elif route == "/api/rotate":
                    state.rotate_team(payload.get("team"), payload.get("rotation"))
                elif route == "/api/event-edit":
                    if type(payload.get("frame")) is not int or type(payload.get("delete", False)) is not bool:
                        raise ValueError("expected a frame number and optional deletion flag")
                    if not state.edit_timeline_event(
                        payload["frame"],
                        action=payload.get("action"),
                        delete=payload.get("delete", False),
                    ):
                        self._send_json({"error": "event not found"}, status=404)
                        return
                elif route == "/api/follow-score":
                    state.follow_score()
                elif route == "/api/undo":
                    state.undo_last()
                elif route == "/api/reset-score":
                    state.reset_score()
                elif route == "/api/reset":
                    state.reset_manual_stats()
                else:
                    self._send_json({"error": "not found"}, status=404)
                    return
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({**state.snapshot(), "has_recording": source_path is not None})

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    worker = threading.Thread(target=process_video, daemon=True)
    worker.start()
    print(f"Volleyball dashboard: http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
    finally:
        stop_event.set()
        worker.join(timeout=3.0)
        if ball_motion is not None:
            ball_motion.close()
        if preview is not None:
            preview.close()
        server.server_close()
