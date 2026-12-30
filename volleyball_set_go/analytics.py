"""Side-view volleyball estimates, manual rotations and match exports."""
from __future__ import annotations

from dataclasses import dataclass, field
import html as html_lib
import math
import threading
from typing import Dict, List, Optional, Tuple


# Standard indoor volleyball court dimensions (meters)
COURT_LENGTH_M = 18.0
COURT_WIDTH_M = 9.0
# Conservative tracking filters, not records or limits in the rules.
MAX_PLAUSIBLE_BALL_KMH = 145.0
MAX_PLAUSIBLE_PLAYER_KMH = 38.0


def normalize_to_court(
    point: Tuple[float, float],
    frame_shape: Tuple[int, ...],
    court_bounds: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[float, float]:
    """Map pixel (x, y) into normalized [0, 1] x [0, 1] court coordinates."""
    h, w = frame_shape[:2]
    if court_bounds is not None:
        bx1, by1, bx2, by2 = court_bounds
        cw = max(bx2 - bx1, 1.0)
        ch = max(by2 - by1, 1.0)
        nx = (point[0] - bx1) / cw
        ny = (point[1] - by1) / ch
    else:
        nx = point[0] / max(w, 1.0)
        ny = point[1] / max(h, 1.0)
    return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))


def meters_per_pixel(
    frame_shape: Tuple[int, ...],
    court_bounds: Optional[Tuple[int, int, int, int]] = None,
) -> float:
    """Horizontal scale for a wide shot. Return zero if no usable court was detected."""
    h, w = frame_shape[:2]
    if court_bounds:
        x1, y1, x2, y2 = court_bounds
        if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and x2 - x1 >= w * 0.35:
            return COURT_LENGTH_M / (x2 - x1)
    return 0.0


def estimate_ball_speed_kmh(
    dx_px: float,
    dy_px: float,
    dt_seconds: float,
    m_per_px: float,
) -> float:
    """Convert displacement into km/h. Zero indicates no usable movement sample."""
    if dt_seconds <= 0 or m_per_px <= 0:
        return 0.0
    dist_m = math.hypot(dx_px, dy_px) * m_per_px
    kmh = (dist_m / dt_seconds) * 3.6
    if not math.isfinite(kmh) or kmh > MAX_PLAUSIBLE_BALL_KMH:
        return 0.0
    return round(kmh, 1)


def classify_court_zone(nx: float, ny: float) -> Tuple[str, int]:
    """Side-view bins using the 3 m attack lines and three equal lateral bands.

    The numbering follows FIVB positions. These spatial bins cannot determine
    a player's actual rotational position.
    """
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    # Depth band: far (top), middle, near (bottom)
    row = 0 if ny < 1.0 / 3.0 else (1 if ny < 2.0 / 3.0 else 2)

    if nx < 0.5:
        front = nx >= 1 / 3
        # Looking from camera side: left team faces right (+x)
        # Front row (top→bottom): Z4 (left-front), Z3 (mid-front), Z2 (right-front)
        # Back row (top→bottom):  Z5 (left-back),  Z6 (mid-back),  Z1 (right-back)
        zones = (4, 3, 2) if front else (5, 6, 1)
        return ("A", zones[row])
    else:
        front = nx <= 2 / 3
        # Right team faces left (-x)
        # Front row (top→bottom): Z2 (right-front), Z3 (mid-front), Z4 (left-front)
        # Back row (top→bottom):  Z1 (right-back),  Z6 (mid-back),  Z5 (left-back)
        zones = (2, 3, 4) if front else (1, 6, 5)
        return ("B", zones[row])


class HeatmapGrid:
    """Spatial sample counts in normalized court coordinates."""

    def __init__(self, cols: int = 18, rows: int = 9) -> None:
        self.cols = cols
        self.rows = rows
        self.grid: List[List[int]] = [[0] * cols for _ in range(rows)]

    def add(self, nx: float, ny: float, weight: int = 1) -> None:
        col = min(self.cols - 1, max(0, int(nx * self.cols)))
        row = min(self.rows - 1, max(0, int(ny * self.rows)))
        self.grid[row][col] += weight

    def reset(self) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                self.grid[r][c] = 0

    def as_list(self) -> List[List[int]]:
        return [row[:] for row in self.grid]


@dataclass
class PlayerMetrics:
    player_id: int
    team: str = "A"
    distance_m: float = 0.0
    max_speed_kmh: float = 0.0
    attacks: int = 0
    sets: int = 0
    digs: int = 0
    blocks: int = 0
    serves: int = 0
    frames_seen: int = 0
    movement_samples: int = 0
    last_seen_time: float = 0.0
    _prev_nx_ny: Optional[Tuple[float, float]] = field(default=None, repr=False)
    _prev_time: Optional[float] = field(default=None, repr=False)

    @property
    def touches(self) -> int:
        return self.attacks + self.sets + self.digs + self.blocks + self.serves

    def as_dict(self) -> Dict:
        return {
            "id": self.player_id,
            "team": self.team,
            "distance_m": round(self.distance_m, 1) if self.movement_samples else None,
            "max_speed_kmh": round(self.max_speed_kmh, 1) if self.movement_samples else None,
            "touches": self.touches,
            "attacks": self.attacks,
            "sets": self.sets,
            "digs": self.digs,
            "blocks": self.blocks,
            "serves": self.serves,
            "frames_seen": self.frames_seen,
            "last_seen_time": round(self.last_seen_time, 1),
        }


class MatchAnalytics:
    """Aggregate estimated movements, action locations and point history."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.player_heatmap_a = HeatmapGrid()
        self.player_heatmap_b = HeatmapGrid()
        self.action_heatmap = HeatmapGrid()
        self.zone_counts: Dict[str, Dict[str, Dict[int, int]]] = {
            team: {
                "all": {z: 0 for z in range(1, 7)},
                "attack": {z: 0 for z in range(1, 7)},
                "serve": {z: 0 for z in range(1, 7)},
                "set": {z: 0 for z in range(1, 7)},
                "dig": {z: 0 for z in range(1, 7)},
                "block": {z: 0 for z in range(1, 7)},
            }
            for team in ("A", "B")
        }
        self.players: Dict[int, PlayerMetrics] = {}
        self.shots: List[Dict] = []
        self.max_ball_speed_kmh: float = 0.0
        self.last_ball_speed_kmh: float = 0.0
        self._speed_sum = 0.0
        self._speed_count = 0
        self._previous_bounds = None
        self._court_frames = 0
        self.preview_ball = None
        self.rotations: Dict[str, int] = {"A": 1, "B": 1}
        self.rotation_points: Dict[str, Dict[int, Dict[str, int]]] = {
            team: {r: {"won": 0, "lost": 0} for r in range(1, 7)}
            for team in ("A", "B")
        }
        self.serving_team: Optional[str] = None
        self._last_ball_pos: Optional[Tuple[float, float]] = None
        self._last_ball_time: Optional[float] = None
        self._sample_counter = 0

    def update_frame(
        self,
        frame_time: float,
        frame_shape: Tuple[int, ...],
        players: List[Dict],
        ball_pos: Optional[Tuple[float, float]],
        court_bounds: Optional[Tuple[int, int, int, int]] = None,
    ) -> float:
        """Update heatmaps, player kinematics, and ball speed for one frame.

        Returns the instantaneous ball speed (km/h) if measurable, else 0.0.
        """
        # The playback canvas uses a fixed coordinate space at any source resolution.
        self.preview_ball = None if ball_pos is None else [
            round(ball_pos[0] * 960 / frame_shape[1]), round(ball_pos[1] * 540 / frame_shape[0])
        ]
        m_per_px = meters_per_pixel(frame_shape, court_bounds)
        self._sample_counter += 1
        if m_per_px:
            self._court_frames += 1
        same_view = self._previous_bounds == court_bounds
        self._previous_bounds = court_bounds
        self.last_ball_speed_kmh = 0.0

        # Update player distances, speeds, and spatial heatmap
        for p in players:
            pid = int(p["id"])
            foot = p.get("foot")
            if foot is None:
                x1, y1, x2, y2 = p["bbox"]
                foot = ((x1 + x2) / 2.0, y2)
            nx, ny = normalize_to_court(foot, frame_shape, court_bounds)
            team = "A" if nx < 0.5 else "B"

            metrics = self.players.get(pid)
            if metrics is None:
                metrics = PlayerMetrics(player_id=pid, team=team)
                self.players[pid] = metrics
            metrics.team = team
            metrics.frames_seen += 1
            metrics.last_seen_time = frame_time

            if not m_per_px or not (court_bounds[0] <= foot[0] <= court_bounds[2]
                                    and court_bounds[1] <= foot[1] <= court_bounds[3]):
                metrics._prev_nx_ny = metrics._prev_time = None
                continue
            if same_view and metrics._prev_nx_ny is not None and metrics._prev_time is not None:
                dt = frame_time - metrics._prev_time
                if 0.0 < dt <= 0.5:
                    dist_m = math.hypot(
                        (nx - metrics._prev_nx_ny[0]) * COURT_LENGTH_M,
                        (ny - metrics._prev_nx_ny[1]) * COURT_WIDTH_M,
                    )
                    speed_kmh = dist_m / dt * 3.6
                    if dist_m <= 2.5 and speed_kmh <= MAX_PLAUSIBLE_PLAYER_KMH:
                        metrics.movement_samples += 1
                        if dist_m >= 0.04:
                            metrics.distance_m += dist_m
                            metrics.max_speed_kmh = max(metrics.max_speed_kmh, speed_kmh)
            metrics._prev_nx_ny = (nx, ny)
            metrics._prev_time = frame_time

            if self._sample_counter % 3 == 0:
                if team == "A":
                    self.player_heatmap_a.add(nx, ny)
                else:
                    self.player_heatmap_b.add(nx, ny)

        # Never measure across a gap, a changed camera view or a rejected jump.
        if ball_pos is None or not m_per_px:
            self._last_ball_pos = self._last_ball_time = None
            return 0.0
        if same_view and self._last_ball_pos is not None and self._last_ball_time is not None:
            dt = frame_time - self._last_ball_time
            if 0 < dt <= 0.25:
                speed = estimate_ball_speed_kmh(
                    ball_pos[0] - self._last_ball_pos[0], ball_pos[1] - self._last_ball_pos[1],
                    dt, m_per_px,
                )
                if speed >= 5.0:
                    self.last_ball_speed_kmh = speed
                    self.max_ball_speed_kmh = max(self.max_ball_speed_kmh, speed)
                    self._speed_count += 1
                    self._speed_sum += speed
        self._last_ball_pos, self._last_ball_time = ball_pos, frame_time
        return self.last_ball_speed_kmh

    def record_action(
        self,
        frame_time: float,
        frame_shape: Tuple[int, ...],
        action_label: str,
        player_id: Optional[int],
        ball_pos: Optional[Tuple[float, float]],
        ball_vel: Tuple[float, float] = (0.0, 0.0),
        court_bounds: Optional[Tuple[int, int, int, int]] = None,
        speed_kmh: float = 0.0,
        frame_index: Optional[int] = None,
        fps: float = 30.0,
    ) -> Dict:
        """Anchor the estimated zone to the player's feet, not the airborne ball."""
        action = action_label.removeprefix("possible ").split(" ", 1)[0]
        if action not in ("serve", "attack", "dig", "set", "block"):
            raise ValueError("unknown action")
        player = self.players.get(player_id)
        team = player.team if player else None
        start = end = zone = None
        if (player and player._prev_time == frame_time and player._prev_nx_ny is not None
                and ball_pos is not None and meters_per_pixel(frame_shape, court_bounds)):
            nx, ny = player._prev_nx_ny
            team, zone = classify_court_zone(nx, ny)
            start = [nx, ny]
            # Project the image velocity for a quarter second. This is a
            # direction cue, not a prediction of where the ball will land.
            x1, y1, x2, y2 = court_bounds
            end = [max(0.0, min(1.0, n + v * fps * 0.25 / span))
                   for n, v, span in zip(start, ball_vel, (x2 - x1, y2 - y1))]
        shot = {
            "frame": frame_index,
            "time": round(frame_time, 2),
            "action": action,
            "team": team,
            "zone": zone,
            "player_id": player_id,
            "start": start,
            "end": end,
            "speed_kmh": round(speed_kmh, 1) if speed_kmh > 0 else None,
        }
        self.shots.append(shot)
        self._count_action(shot, 1)
        return shot

    def _count_action(self, shot: Dict, delta: int) -> None:
        action, team, zone = shot["action"], shot["team"], shot["zone"]
        if zone is not None:
            self.action_heatmap.add(*shot["start"], weight=delta)
            self.zone_counts[team]["all"][zone] += delta
            self.zone_counts[team][action][zone] += delta
        player = self.players.get(shot["player_id"])
        if player:
            field_name = action + "s"
            setattr(player, field_name, getattr(player, field_name) + delta)

    def correct_action(self, frame: int, action: Optional[str]) -> None:
        for index, shot in enumerate(self.shots):
            if shot["frame"] == frame:
                self._count_action(shot, -1)
                if action is None:
                    self.shots.pop(index)
                else:
                    self.shots[index] = dict(shot, action=action)
                    self._count_action(self.shots[index], 1)
                return

    def reset_points(self) -> None:
        self.rotations = {"A": 1, "B": 1}
        self.serving_team = None
        for rotations in self.rotation_points.values():
            for counts in rotations.values():
                counts.update(won=0, lost=0)

    def record_point(self, scoring_team: str) -> None:
        """Update per-rotation win/loss counters when a point is scored."""
        if scoring_team not in ("A", "B"):
            return
        losing_team = "B" if scoring_team == "A" else "A"
        self.rotation_points[scoring_team][self.rotations[scoring_team]]["won"] += 1
        self.rotation_points[losing_team][self.rotations[losing_team]]["lost"] += 1
        if self.serving_team and self.serving_team != scoring_team:
            # Side-out: scoring team rotates
            self.rotations[scoring_team] = (self.rotations[scoring_team] % 6) + 1
        self.serving_team = scoring_team

    def rotate_team(self, team: str) -> int:
        if team not in ("A", "B"):
            raise ValueError("team must be A or B")
        self.rotations[team] = (self.rotations[team] % 6) + 1
        return self.rotations[team]

    def set_rotation(self, team: str, rotation: int) -> None:
        if team not in ("A", "B"):
            raise ValueError("team must be A or B")
        if not 1 <= rotation <= 6:
            raise ValueError("rotation must be between 1 and 6")
        self.rotations[team] = rotation

    def snapshot(self) -> Dict:
        top_players = sorted(
            self.players.values(),
            key=lambda p: (p.touches, p.distance_m),
            reverse=True,
        )[:12]
        avg_speed = round(self._speed_sum / self._speed_count, 1) if self._speed_count else None
        rotation_summary = {}
        for team in ("A", "B"):
            items = []
            for r in range(1, 7):
                rec = self.rotation_points[team][r]
                total = rec["won"] + rec["lost"]
                items.append({
                    "rotation": r,
                    "won": rec["won"],
                    "lost": rec["lost"],
                    "win_pct": round(rec["won"] / total * 100.0, 1) if total else None,
                })
            rotation_summary[team] = items

        return {
            "court_frames": self._court_frames,
            "heatmaps": {
                "team_a": self.player_heatmap_a.as_list(),
                "team_b": self.player_heatmap_b.as_list(),
                "actions": self.action_heatmap.as_list(),
            },
            "shots": self.shots[-120:],
            "zones": {team: {k: v.copy() for k, v in bins.items()}
                      for team, bins in self.zone_counts.items()},
            "ball_physics": {
                "method": "2D displacement scaled by estimated court width in the image",
                "samples": self._speed_count,
                "last_speed_kmh": round(self.last_ball_speed_kmh, 1) or None,
                "last_speed_mph": round(self.last_ball_speed_kmh * 0.621371, 1) or None,
                "max_speed_kmh": round(self.max_ball_speed_kmh, 1) or None,
                "max_speed_mph": round(self.max_ball_speed_kmh * 0.621371, 1) or None,
                "avg_speed_kmh": avg_speed,
            },
            "players": [p.as_dict() for p in top_players],
            "rotations": self.rotations.copy(),
            "rotation_summary": rotation_summary,
            "serving_team": self.serving_team,
        }


def export_datavolley(export_data: Dict) -> bytes:
    """Experimental scout text. Import compatibility has not been validated."""
    teams = export_data.get("teams", [])
    home = teams[0]["name"] if len(teams) > 0 else "Team A"
    away = teams[1]["name"] if len(teams) > 1 else "Team B"
    score = export_data.get("score", {})
    home, away = (name.replace(";", " ").replace("\n", " ").replace("\r", " ") for name in (home, away))
    score_text = ""
    if export_data.get("score_source") != "unavailable" and score:
        score_text = f"{score.get('A', '')}-{score.get('B', '')}"
    code_map = {
        "serve": "S",
        "spike": "A",
        "attack": "A",
        "dig / pass": "D",
        "dig": "D",
        "set": "E",
        "block": "B",
    }
    lines = [
        "[3DATAVOLLEYSCOUT]",
        "FILEFORMAT: 2.0",
        "GENERATOR: Volleyball-Set-Go",
        "[3MATCH]",
        f"{home};{away};{score_text}",
        "[3TEAMS]",
        f"A;{home}",
        f"B;{away}",
        "[3SCOUT]",
    ]
    for ev in export_data.get("timeline", []):
        if ev.get("team") not in ("A", "B") or ev.get("action") not in code_map:
            continue
        side = "*" if ev["team"] == "A" else "a"
        player = f"{ev['player_id']:02d}" if ev.get("player_id") is not None else "00"
        skill = code_map[ev["action"]]
        t_sec = int(round(ev.get("time", 0)))
        lines.append(f"{side}{player}{skill}~~~~~{ev.get('zone', '')}~{t_sec:04d}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_html_report(export_data: Dict) -> bytes:
    """Generate a printable match report with source and coverage notes."""
    teams = export_data.get("teams", [])
    t_a = teams[0] if len(teams) > 0 else {"name": "Team A", "stats": {}}
    t_b = teams[1] if len(teams) > 1 else {"name": "Team B", "stats": {}}
    score = export_data.get("score", {})
    auto = export_data.get("automatic", {})
    analytics = export_data.get("analytics", {})
    physics = analytics.get("ball_physics", {})
    players = analytics.get("players", [])
    timeline = export_data.get("timeline", [])

    def esc(val) -> str:
        return html_lib.escape(str(val))

    def fmt_pct(v) -> str:
        return "—" if v is None else f"{v:.1f}%"

    def measurement(value, unit="km/h"):
        return "—" if value is None else f"{value:.1f} {unit}"

    source = {"ocr": "scoreboard OCR", "floor": "floor estimate", "manual": "manual",
              "unavailable": "unavailable"}.get(export_data.get("score_source"), "unspecified")
    if source == "unavailable":
        score = {}
    stat_rows = "".join(
        f"<tr><td>{esc(label)}</td><td>{esc(va)}</td><td>{esc(vb)}</td></tr>"
        for label, va, vb in (
            (f"Score ({source})", score.get("A", "—"), score.get("B", "—")),
            ("Attacks", t_a["stats"].get("attacks", "—"), t_b["stats"].get("attacks", "—")),
            ("Attack errors", t_a["stats"].get("attack_errors", "—"), t_b["stats"].get("attack_errors", "—")),
            ("Hitting efficiency", *(f"{t['stats']['hitting_pct']:.3f}" if t["stats"].get("hitting_pct") is not None
                                     else "—" for t in (t_a, t_b))),
            ("Kills", t_a["stats"].get("kills", 0), t_b["stats"].get("kills", 0)),
            ("Kill %", fmt_pct(t_a["stats"].get("kill_pct")), fmt_pct(t_b["stats"].get("kill_pct"))),
            ("Receptions", t_a["stats"].get("receptions", 0), t_b["stats"].get("receptions", 0)),
            ("Blocks / Attempts", f"{t_a['stats'].get('blocks', 0)} / {t_a['stats'].get('block_attempts', 0)}",
             f"{t_b['stats'].get('blocks', 0)} / {t_b['stats'].get('block_attempts', 0)}"),
            ("Serves In / Attempts", f"{t_a['stats'].get('serves_in', 0)} / {t_a['stats'].get('serves', 0)}",
             f"{t_b['stats'].get('serves_in', 0)} / {t_b['stats'].get('serves', 0)}"),
            ("Serve %", fmt_pct(t_a["stats"].get("serve_pct")), fmt_pct(t_b["stats"].get("serve_pct"))),
        )
    )
    player_rows = "".join(
        f"<tr><td>#{esc(p['id'])}</td><td>{'Left' if p['team']=='A' else 'Right'}</td>"
        f"<td>{measurement(p['distance_m'], 'm')}</td><td>{measurement(p['max_speed_kmh'])}</td>"
        f"<td>{p['touches']}</td><td>{p['attacks']}/{p['sets']}/{p['digs']}/{p['blocks']}/{p['serves']}</td></tr>"
        for p in players
    ) or '<tr><td colspan="6">No player tracking data recorded.</td></tr>'
    event_rows = "".join(
        f"<tr><td>{int(ev['time']//60)}:{int(ev['time']%60):02d}</td>"
        f"<td>{esc(ev.get('action',''))}</td><td>{esc(ev.get('team') or '—')}</td>"
        f"<td>{esc(ev.get('label',''))} · {'edited' if ev.get('edited') else 'estimate'}</td></tr>"
        for ev in timeline
    ) or '<tr><td colspan="4">No detected actions yet.</td></tr>'

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Match Report — {esc(t_a['name'])} vs {esc(t_b['name'])}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 32px; color: #1a1f28; background: #fff; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #5b6575; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ border: 1px solid #d9dee6; border-radius: 10px; padding: 12px 14px; }}
  .kpi span {{ font-size: 12px; color: #5b6575; display: block; }}
  .kpi strong {{ font-size: 22px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 28px; }}
  th, td {{ border-bottom: 1px solid #e3e7ed; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f4f6f9; }}
  tr, .kpis {{ break-inside: avoid; }}
  h2 {{ break-after: avoid; }}
  h1, td, th {{ overflow-wrap: anywhere; }}
  @media (max-width: 680px) {{
    body {{ margin: 12px; }}
    .kpis {{ grid-template-columns: 1fr 1fr; }}
    table {{ table-layout: fixed; }}
    th, td {{ padding: 4px; font-size: 12px; }}
  }}
</style>
</head>
<body>
  <h1>{esc(t_a['name'])} vs {esc(t_b['name'])}</h1>
  <div class="sub">Volleyball-Set-Go Match Report · {export_data.get('frames', 0)} frames analyzed · {esc(export_data.get('status', 'snapshot'))}</div>
  <p>Team names · {esc(export_data.get('team_name_source', 'unspecified'))}. Check OCR readings against the video.
  Automated contacts and movement are estimates. A and B in the timeline refer to image left and right, which can differ from scoreboard order.</p>
  <div class="kpis">
    <div class="kpi"><span>Peak Ball Speed</span><strong>{measurement(physics.get('max_speed_kmh'))}</strong></div>
    <div class="kpi"><span>Avg Ball Speed</span><strong>{measurement(physics.get('avg_speed_kmh'))}</strong></div>
    <div class="kpi"><span>Est. Attacks / Sets</span><strong>{auto.get('attacks', 0)} / {auto.get('sets', 0)}</strong></div>
    <div class="kpi"><span>Est. Digs or Passes / Blocks / Serves</span><strong>{auto.get('digs', 0)} / {auto.get('blocks', 0)} / {auto.get('serves', 0)}</strong></div>
  </div>
  <p>Speed samples · {esc(physics.get('samples', 'unknown'))}. Speeds use 2D image displacement and estimated court scale. A dash means unavailable.</p>
  <h2>Score and manual team stats</h2>
  <p>Counts reflect entries made in this session. Kill % uses kills divided by attacks. Hitting efficiency uses kills minus attack errors divided by attacks.</p>
  <table><thead><tr><th>Metric</th><th>{esc(t_a['name'])}</th><th>{esc(t_b['name'])}</th></tr></thead><tbody>{stat_rows}</tbody></table>
  <h2>Tracked players</h2>
  <p>Up to 12 temporary track IDs ranked by estimated touches, then distance. The last column lists attacks, sets, digs or passes, blocks and serves.</p>
  <table><thead><tr><th>ID</th><th>Side</th><th>Distance</th><th>Max Speed</th><th>Touches</th><th>A/S/D/B/Sv</th></tr></thead><tbody>{player_rows}</tbody></table>
  <h2>Action Timeline</h2>
  <table><thead><tr><th>Time</th><th>Action</th><th>Side</th><th>Label</th></tr></thead><tbody>{event_rows}</tbody></table>
</body>
</html>"""
    return doc.encode("utf-8")
