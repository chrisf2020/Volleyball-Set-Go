# core detection, multi-object tracking (bytetrack), pose extraction,
# trajectory smoothing, and pose-aware volleyball action classification.

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty, Full, Queue
import threading
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.signal import savgol_filter
import torch
from ultralytics import YOLO

from .utils import (
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    TrackerConfig,
    calculate_distance,
    detect_court_info,
    filter_players_in_court,
    get_bbox_center,
    get_player_foot_point,
)


# maintains a rolling buffer of ball positions and applies scipy smoothing.
class TrajectorySmoother:
    def __init__(
        self, max_len: int = 30, smooth_window: int = 5, max_missing_streak: int = 6
    ) -> None:
        self.history: deque[Optional[Tuple[float, float]]] = deque(maxlen=max_len)
        # ensure window length is odd for savitzky-golay filter
        self.smooth_window = smooth_window if smooth_window % 2 == 1 else smooth_window + 1
        self.max_missing_streak = max(1, max_missing_streak)

    # append the latest detected ball position (or none if missed).
    def update(self, position: Optional[Tuple[float, float]]) -> None:
        self.history.append(position)

    # return valid, smoothed (x, y) points for the most recent active segment.
    def get_smoothed_trail(self) -> List[Tuple[float, float]]:
        items = list(self.history)
        if not items:
            return []

        # expire stale trail if the ball has been missing continuously for too long
        trailing_misses = 0
        for pt in reversed(items):
            if pt is None:
                trailing_misses += 1
            else:
                break
        if trailing_misses >= self.max_missing_streak:
            return []

        # keep only the most recent segment without a long dropout gap
        segment: List[Tuple[float, float]] = []
        miss_run = 0
        for pt in reversed(items):
            if pt is None:
                miss_run += 1
                if segment and miss_run >= self.max_missing_streak:
                    break
            else:
                miss_run = 0
                segment.append(pt)
        segment.reverse()

        if len(segment) < self.smooth_window:
            return segment

        coords = np.array(segment, dtype=np.float64)
        poly_order = min(2, self.smooth_window - 1)
        smooth_x = savgol_filter(coords[:, 0], self.smooth_window, poly_order)
        smooth_y = savgol_filter(coords[:, 1], self.smooth_window, poly_order)
        return list(zip(smooth_x.tolist(), smooth_y.tolist()))


# running counts and live percentages for the match.
@dataclass
class MatchStats:
    attacks: int = 0
    sets: int = 0
    digs: int = 0
    blocks: int = 0
    serves: int = 0
    kills: int = 0
    attack_errors: int = 0

    # standard volleyball hitting efficiency: (kills - errors) / attacks.
    @property
    def hitting_pct(self) -> float:
        if self.attacks == 0:
            return 0.0
        return round((self.kills - self.attack_errors) / self.attacks, 3)

    # share of total recorded actions that are attacks.
    @property
    def attack_share_pct(self) -> float:
        total = self.attacks + self.sets + self.digs + self.blocks + self.serves
        if total == 0:
            return 0.0
        return round((self.attacks / total) * 100.0, 1)

    # formatted key-value strings for the opencv live overlay.
    def as_hud_dict(self) -> Dict[str, str]:
        return {
            "attacks": f"{self.attacks} ({self.attack_share_pct:.1f}%)",
            "sets": str(self.sets),
            "digs / pass": str(self.digs),
            "blocks": str(self.blocks),
            "serves": str(self.serves),
        }


# classifies volleyball contacts (serves, attacks, sets, digs, blocks) by combining
# player wrist/shoulder keypoints, upper-body fallback reach, and fps-normalized
# ball velocity vectors — plus automatic floor-hit / dead-ball point detection.
class StatsEngine:
    def __init__(
        self,
        wrist_dist_px: float = 85.0,
        cooldown_frames: int = 8,
        net_y: Optional[float] = None,
        fps: float = 30.0,
        frame_height: Optional[float] = None,
        frame_width: Optional[float] = None,
    ) -> None:
        self.stats = MatchStats()
        self.team_stats: Dict[str, MatchStats] = {"A": MatchStats(), "B": MatchStats()}
        self.score: Dict[str, int] = {"A": 0, "B": 0}
        self.fps = max(float(fps), 1.0)
        self._fps_ratio = self.fps / 30.0
        self._res_scale = (float(frame_height) / 720.0) if frame_height else 1.0
        self.frame_width = float(frame_width) if frame_width else 1280.0
        self.frame_height = float(frame_height) if frame_height else 720.0
        self.wrist_dist_px = wrist_dist_px * self._res_scale
        self.cooldown_frames = max(1, round(cooldown_frames * self._fps_ratio))
        self.net_y = net_y
        self._max_ball_gap = max(3, round(6 * self._fps_ratio))
        self._last_event_frame: int = -self.cooldown_frames
        self._last_event_info: Optional[Tuple[int, str, str]] = None  # (frame_idx, team, action)
        self._last_point_frame: int = -int(self.fps * 10)
        self._point_cooldown_frames: int = max(15, round(self.fps * 2.5))
        self._rally_active: bool = False
        self._rally_has_serve: bool = False
        self._rally_start_frame: int = -int(self.fps * 10)
        self._low_speed_floor_frames: int = 0
        self.allow_floor_points = True
        self.last_point_team: Optional[str] = None
        self.last_point_pos: Optional[Tuple[float, float]] = None
        self.last_point_reason: Optional[str] = None
        self._prev_ball_pos: Optional[Tuple[float, float]] = None
        self._prev_ball_frame: Optional[int] = None
        self._prev_dx: float = 0.0
        self._prev_dy: float = 0.0

    def set_score(self, score_a: int, score_b: int) -> None:
        """Use the latest stable broadcast scoreboard reading."""
        self.score["A"] = max(0, int(score_a))
        self.score["B"] = max(0, int(score_b))

    def record_team_point(self, team: str, frame_idx: int, increment_score: bool = False) -> None:
        """Close the rally and optionally increment the estimated score."""
        if team not in ("A", "B"):
            return
        if increment_score:
            self.score[team] += 1
        self._rally_active = False
        self._rally_has_serve = False
        self._low_speed_floor_frames = 0
        self._last_point_frame = frame_idx

        # A score change alone cannot establish who ended the rally or why.
        self._last_event_info = None

    # return (player, closest_dist, contact_y, used_wrist_kp) for the closest player within reach.
    def _find_contact_player(
        self,
        players: List[Dict],
        ball_pos: Tuple[float, float],
        allow_body_fallback: bool = False,
    ) -> Optional[Tuple[Dict, float, float]]:
        best: Optional[Tuple[Dict, float, float]] = None
        for p in players:
            kps = p.get("keypoints")
            if kps is not None:
                wrists = [
                    (float(kps[KP_LEFT_WRIST][0]), float(kps[KP_LEFT_WRIST][1])),
                    (float(kps[KP_RIGHT_WRIST][0]), float(kps[KP_RIGHT_WRIST][1])),
                ]
                valid_wrists = [w for w in wrists if w[0] > 0 and w[1] > 0]
                if valid_wrists:
                    dists = [calculate_distance(ball_pos, w) for w in valid_wrists]
                    min_dist = min(dists)
                    if min_dist <= self.wrist_dist_px:
                        closest_wy = valid_wrists[dists.index(min_dist)][1]
                        if best is None or min_dist < best[1]:
                            best = (p, min_dist, closest_wy)
                            continue

            # Fallback for occluded/blurred wrists on sharp ball direction changes
            # (exclude bottom 18% ankle/shoe level so floor bounces aren't mislabeled as digs)
            if allow_body_fallback:
                x1, y1, x2, y2 = p["bbox"]
                box_h = max(y2 - y1, 1.0)
                pad = 28.0 * self._res_scale
                if (x1 - pad) <= ball_pos[0] <= (x2 + pad) and (y1 - pad * 1.4) <= ball_pos[1] <= (y1 + box_h * 0.82):
                    cx = (x1 + x2) / 2.0
                    cy = y1 + box_h * 0.30
                    d = calculate_distance(ball_pos, (cx, cy))
                    if best is None or d < best[1]:
                        best = (p, d, float(ball_pos[1]))
        return best

    def _nearest_player_dist(self, players: List[Dict], ball_pos: Tuple[float, float]) -> float:
        best = 1e9
        for p in players:
            x1, y1, x2, y2 = p["bbox"]
            # Distance from ball to the player's bounding box (0 if inside)
            nx = max(x1, min(ball_pos[0], x2))
            ny = max(y1, min(ball_pos[1], y2))
            best = min(best, calculate_distance(ball_pos, (nx, ny)))
        return best

    def _detect_floor_point(
        self,
        frame_idx: int,
        players: List[Dict],
        ball_pos: Tuple[float, float],
        dx: float,
        dy: float,
        speed: float,
        court_bounds: Optional[Tuple[int, int, int, int]],
    ) -> Optional[str]:
        """Detect when the ball hits the floor (bounce or dead-ball stop) and award a point."""
        if not self.allow_floor_points or court_bounds is None or not self._rally_active:
            return None
        if (frame_idx - self._last_point_frame) < self._point_cooldown_frames:
            return None
        if self._last_event_info is None:
            return None

        ev_frame, last_team, _ = self._last_event_info
        # Must have had at least a short flight since the last contact
        if (frame_idx - ev_frame) < max(3, round(4 * self._fps_ratio)):
            return None

        bx, by = ball_pos
        cx1, cy1, cx2, cy2 = court_bounds
        cw = max(cx2 - cx1, 1.0)
        ch = max(cy2 - cy1, 1.0)
        mid_x = (cx1 + cx2) / 2.0
        floor_y = cy1 + ch * 0.62
        is_out = bx < cx1 - 0.04 * cw or bx > cx2 + 0.04 * cw or by > cy2 + 0.04 * ch

        if by < floor_y:
            self._low_speed_floor_frames = 0
            return None

        nearest_dist = self._nearest_player_dist(players, ball_pos)
        open_floor = nearest_dist > self.wrist_dist_px * 0.65

        bounced_on_floor = self._prev_dy > 2.8 and dy < -1.0 and open_floor
        if speed < 4.0 and (open_floor or by >= floor_y + (self.frame_height - floor_y) * 0.15):
            self._low_speed_floor_frames += 1
        else:
            self._low_speed_floor_frames = 0
        stopped_on_floor = self._low_speed_floor_frames >= max(2, round(2.5 * self._fps_ratio))

        if not (bounced_on_floor or stopped_on_floor):
            return None

        if is_out:
            # Ball landed out of bounds -> opponent of last hitter wins the point
            scoring_team = "B" if last_team == "A" else "A"
            reason = "out"
        else:
            # Ball hit the floor inside the court -> team defending that side loses the point
            landing_side = "A" if bx < mid_x else "B"
            scoring_team = "B" if landing_side == "A" else "A"
            reason = "floor bounce" if bounced_on_floor else "floor stop"

        self.last_point_team = scoring_team
        self.last_point_pos = ball_pos
        self.last_point_reason = reason
        self.record_team_point(scoring_team, frame_idx, increment_score=True)
        return f"point {scoring_team} ({reason})"

    # analyze one frame and return the detected action/point label, if any.
    def update(
        self,
        frame_idx: int,
        players: List[Dict],
        ball_pos: Optional[Tuple[float, float]],
        court_bounds: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[str]:
        self.last_point_team = None
        self.last_point_pos = None
        self.last_point_reason = None
        if ball_pos is None:
            # Lost tracking is not evidence of a point. Expire stale rallies.
            self._low_speed_floor_frames = 0
            if self._prev_ball_frame is not None and frame_idx - self._prev_ball_frame > self._max_ball_gap:
                self._rally_active = self._rally_has_serve = False
                self._last_event_info = None
            return None

        event: Optional[str] = None
        gap = (
            frame_idx - self._prev_ball_frame
            if self._prev_ball_frame is not None
            else None
        )
        valid_step = gap is not None and 0 < gap <= self._max_ball_gap

        if self._prev_ball_pos is not None and valid_step:
            # normalize displacement to 30fps-equivalent px/frame at 720p scale
            dt_equiv = (gap / self._fps_ratio) * self._res_scale
            dx = (ball_pos[0] - self._prev_ball_pos[0]) / dt_equiv
            dy = (ball_pos[1] - self._prev_ball_pos[1]) / dt_equiv
            speed = float(np.hypot(dx, dy))
            prev_speed = float(np.hypot(self._prev_dx, self._prev_dy))

            dx_flipped = (self._prev_dx * dx) < 0 and abs(dx) > 3.5
            ball_went_up = self._prev_dy > 0 and dy < -3.0
            # Sharp velocity turn angle indicates a hit/contact even if wrists are occluded
            sharp_turn = False
            if prev_speed >= 4.0 and speed >= 4.0:
                cos_ang = (self._prev_dx * dx + self._prev_dy * dy) / (prev_speed * speed)
                sharp_turn = cos_ang < 0.70  # >= ~45 degree deflection

            in_cooldown = (frame_idx - self._last_event_frame) < self.cooldown_frames
            contact = (
                None
                if in_cooldown
                else self._find_contact_player(
                    players,
                    ball_pos,
                    allow_body_fallback=(dx_flipped or ball_went_up or sharp_turn),
                )
            )

            if contact is not None:
                player, _, wrist_y = contact
                kps = player.get("keypoints")
                if kps is not None:
                    shoulder_ys = [
                        float(kps[i][1]) for i in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if kps[i][1] > 0
                    ]
                    avg_shoulder_y = (
                        float(np.mean(shoulder_ys))
                        if shoulder_ys
                        else wrist_y + 10.0 * self._res_scale
                    )
                else:
                    x1, y1, x2, y2 = player["bbox"]
                    avg_shoulder_y = y1 + (y2 - y1) * 0.25

                wrists_above_shoulders = wrist_y < avg_shoulder_y
                near_net = (
                    self.net_y is not None
                    and wrist_y <= self.net_y + 45.0 * self._res_scale
                )
                player_cx = (player["bbox"][0] + player["bbox"][2]) / 2.0
                player_center_y = (player["bbox"][1] + player["bbox"][3]) / 2.0

                # Baseline check works for BOTH side-view (left/right edges) and end-line view (top/bottom edges)
                if court_bounds is not None:
                    cx1, _, cx2, _ = court_bounds
                    cw = max(cx2 - cx1, 1.0)
                    near_side_baseline = player_cx < (cx1 + 0.22 * cw) or player_cx > (cx2 - 0.22 * cw)
                else:
                    near_side_baseline = (
                        player_cx < self.frame_width * 0.22
                        or player_cx > self.frame_width * 0.78
                    )
                near_end_baseline = (
                    self.net_y is not None
                    and (
                        player_center_y < self.net_y * 0.65
                        or player_center_y > self.net_y * 1.6
                    )
                )
                long_idle = (frame_idx - self._last_event_frame) >= int(self.fps * 3.5)
                near_baseline = near_side_baseline or near_end_baseline

                center = (court_bounds[0] + court_bounds[2]) / 2 if court_bounds else self.frame_width / 2
                side = "A" if player.get("foot", (player_cx,))[0] < center else "B"
                team_s = self.team_stats[side]
                launching_forward = (
                    (side == "A" and dx > 7.5)
                    or (side == "B" and dx < -7.5)
                    or dy < -6.0
                )

                # 1. block: hands near/above net + horizontal rebound
                if near_net and wrists_above_shoulders and dx_flipped:
                    self.stats.blocks += 1
                    team_s.blocks += 1
                    event = f"block (#{player['id']})"
                    action_kind = "block"
                # 2. serve: baseline contact after idle launched toward opponent
                #    (never steal a downward-arriving forearm dig/pass below the shoulders)
                elif (
                    (not self._rally_active or long_idle)
                    and not (ball_went_up and not wrists_above_shoulders)
                    and (
                        (near_end_baseline and speed > 16.0 and (dy < -7.0 or abs(dx) > 18.0))
                        or (
                            near_side_baseline
                            and (not self._rally_has_serve or long_idle)
                            and launching_forward
                            and speed > 10.0
                        )
                    )
                ):
                    self.stats.serves += 1
                    team_s.serves += 1
                    self._rally_has_serve = True
                    self._rally_start_frame = frame_idx
                    event = f"possible serve (#{player['id']})"
                    action_kind = "serve"
                # 3. attack/spike: hands above shoulders + fast downward ball
                elif wrists_above_shoulders and speed > 11.0 and dy > 5.5:
                    self.stats.attacks += 1
                    team_s.attacks += 1
                    event = f"attack (#{player['id']})"
                    action_kind = "attack"
                # 4. set: hands above shoulders + ball directed upward
                elif wrists_above_shoulders and dy < -3.0:
                    self.stats.sets += 1
                    team_s.sets += 1
                    event = f"set (#{player['id']})"
                    action_kind = "set"
                # 5. dig / pass: hands below shoulders + ball popped upward
                elif not wrists_above_shoulders and ball_went_up:
                    self.stats.digs += 1
                    team_s.digs += 1
                    event = f"dig (#{player['id']})"
                    action_kind = "dig"
                # 6. catch-all sharp contact/hit (e.g. forearm bump, tip, dink, occluded swing)
                elif sharp_turn and speed >= 6.0:
                    if dy > 4.0 and wrists_above_shoulders:
                        self.stats.attacks += 1
                        team_s.attacks += 1
                        event = f"attack (#{player['id']})"
                        action_kind = "attack"
                    else:
                        self.stats.digs += 1
                        team_s.digs += 1
                        event = f"dig (#{player['id']})"
                        action_kind = "dig"
                else:
                    action_kind = ""

                if event is not None:
                    self._last_event_frame = frame_idx
                    self._last_event_info = (frame_idx, side, action_kind)
                    self._rally_active = True
                    self._low_speed_floor_frames = 0
            else:
                # No player touched the ball -> check if it hit the floor / stopped to award a point!
                floor_event = self._detect_floor_point(
                    frame_idx, players, ball_pos, dx, dy, speed, court_bounds
                )
                if floor_event is not None:
                    event = floor_event

            self._prev_dx = dx
            self._prev_dy = dy
        else:
            self._prev_dx = 0.0
            self._prev_dy = 0.0

        self._prev_ball_pos = ball_pos
        self._prev_ball_frame = frame_idx
        return event


# choose the most physically plausible ball detection using temporal gating.
def select_ball_detection(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    last_pos: Optional[Tuple[float, float]] = None,
    last_vel: Tuple[float, float] = (0.0, 0.0),
    missed_frames: int = 0,
    max_jump_px: float = 180.0,
) -> Optional[Tuple[float, float]]:
    if len(boxes_xyxy) == 0:
        return None

    centers = [get_bbox_center(tuple(map(float, box))) for box in boxes_xyxy]
    if last_pos is None or missed_frames > 6:
        best_idx = int(np.argmax(confs))
        return centers[best_idx]

    steps = missed_frames + 1
    pred_x = last_pos[0] + last_vel[0] * min(steps, 3)
    pred_y = last_pos[1] + last_vel[1] * min(steps, 3)
    allowed = max_jump_px * steps

    best_pos: Optional[Tuple[float, float]] = None
    best_score = -1e9
    for center, conf in zip(centers, confs):
        dist = calculate_distance((pred_x, pred_y), center)
        if dist > allowed and float(conf) < 0.65:
            continue
        score = float(conf) - (dist / max(allowed, 1.0)) * 0.45
        if score > best_score:
            best_score = score
            best_pos = center
    return best_pos


# Fast camera-motion-compensated candidate finder at 480x270 (~4x faster than 960x540)
# designed to run overlapped on a CPU thread while the GPU runs YOLOv8n-pose.
def _fast_align(source: np.ndarray, target: np.ndarray) -> Optional[np.ndarray]:
    points = cv2.goodFeaturesToTrack(target, 80, 0.03, 16)
    if points is None:
        return None
    moved, valid, error = cv2.calcOpticalFlowPyrLK(
        target, source, points, None, winSize=(11, 11), maxLevel=2
    )
    good = (valid.ravel() > 0) & (error.ravel() < 25)
    if good.sum() < 10:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[good], moved[good])
    if matrix is None or inliers is None or inliers.sum() < 10:
        return None
    return cv2.warpAffine(
        source,
        matrix,
        target.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def fast_motion_candidates(
    prev: np.ndarray, current: np.ndarray, after: np.ndarray
) -> List[Tuple[int, int, int]]:
    a = _fast_align(prev, current)
    b = _fast_align(after, current)
    if a is None or b is None:
        return []
    moving = cv2.min(cv2.absdiff(a, current), cv2.absdiff(b, current))
    density = cv2.blur(moving, (5, 5))
    maxima = (density == cv2.dilate(density, np.ones((11, 11), np.uint8))) & (density > 28)
    y, x = np.where(maxima)
    if len(x) == 0:
        return []
    result: List[Tuple[int, int, int]] = []
    h, w = current.shape[:2]
    for i in np.argsort(density[y, x])[::-1][:24]:
        u, v = int(x[i]), int(y[i])
        if not (6 < u < w - 6 and 6 < v < h * 0.81):
            continue
        if current[v - 4 : v + 5, u - 4 : u + 5].max() < 146:
            continue
        ring = moving[max(0, v - 6) : v + 7, max(0, u - 6) : u + 7]
        contrast = int(density[v, u]) - int(ring.mean())
        if contrast > 15 and not any(abs(u - px) < 6 and abs(v - py) < 6 for px, py, _ in result):
            result.append((u, v, contrast))
    return sorted(result, key=lambda p: -p[2])[:12]


# 2D gravity-aware Kalman filter for smooth volleyball flight tracking and short occlusion coasting.
class BallKalmanFilter:
    def __init__(self, fps: float = 30.0, frame_height: float = 720.0, max_coast_frames: int = 5) -> None:
        self.fps = max(float(fps), 1.0)
        self.scale = max(0.6, min(2.0, float(frame_height) / 720.0))
        self.max_coast_frames = max(0, int(max_coast_frames))
        # Gravity acceleration in px/frame^2 (gentle downward pull matching broadcast volleyball arcs)
        self.gravity = 0.55 * ((30.0 / self.fps) ** 2) * self.scale
        self._kf = cv2.KalmanFilter(4, 2)
        self._kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        self._kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        self._kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.65
        self._kf.processNoiseCov[2, 2] = 2.5
        self._kf.processNoiseCov[3, 3] = 2.5
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self._kf.errorCovPost = np.eye(4, dtype=np.float32) * 20.0
        self.initialized = False
        self.coast_count = 0
        self.pos: Optional[Tuple[float, float]] = None
        self.vel: Tuple[float, float] = (0.0, 0.0)

    def predict(self) -> Optional[Tuple[float, float]]:
        if not self.initialized:
            return None
        pred = self._kf.predict()
        # Apply gentle gravity to predicted vertical velocity when airborne
        pred[3, 0] += self.gravity
        self._kf.statePre[3, 0] = pred[3, 0]
        self._kf.statePre[1, 0] += 0.5 * self.gravity
        px, py = float(self._kf.statePre[0, 0]), float(self._kf.statePre[1, 0])
        self.pos = (px, py)
        self.vel = (float(self._kf.statePre[2, 0]), float(self._kf.statePre[3, 0]))
        return self.pos

    def update(self, measurement: Tuple[float, float], trust_high: bool = False) -> Tuple[float, float]:
        mx, my = float(measurement[0]), float(measurement[1])
        meas = np.array([[mx], [my]], dtype=np.float32)
        if not self.initialized:
            self._kf.statePost = np.array([[mx], [my], [0.0], [0.0]], dtype=np.float32)
            self._kf.errorCovPost = np.eye(4, dtype=np.float32) * 20.0
            self.initialized = True
            self.coast_count = 0
            self.pos = (mx, my)
            self.vel = (0.0, 0.0)
            return self.pos

        # Trust YOLO detections more tightly than noisier optical-flow motion points
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * (1.8 if trust_high else 6.5)
        est = self._kf.correct(meas)
        # Clamp Kalman velocity to physically realistic max speed so noise never whips the parabola
        max_v = 55.0 * (30.0 / self.fps) * self.scale
        vx, vy = float(est[2, 0]), float(est[3, 0])
        spd = float(np.hypot(vx, vy))
        if spd > max_v:
            ratio = max_v / spd
            self._kf.statePost[2, 0] = vx * ratio
            self._kf.statePost[3, 0] = vy * ratio
        self.coast_count = 0
        self.pos = (float(self._kf.statePost[0, 0]), float(self._kf.statePost[1, 0]))
        self.vel = (float(self._kf.statePost[2, 0]), float(self._kf.statePost[3, 0]))
        return self.pos

    def can_coast(self) -> bool:
        return self.initialized and self.coast_count < self.max_coast_frames

    def step_coast(self) -> Optional[Tuple[float, float]]:
        if not self.can_coast():
            return None
        self.coast_count += 1
        # Commit predicted state forward during brief net/player occlusion with gentle damping
        self._kf.statePost = self._kf.statePre.copy()
        self._kf.statePost[2, 0] *= 0.88
        self._kf.statePost[3, 0] *= 0.92
        self.pos = (float(self._kf.statePost[0, 0]), float(self._kf.statePost[1, 0]))
        self.vel = (float(self._kf.statePost[2, 0]), float(self._kf.statePost[3, 0]))
        return self.pos

    def reset(self) -> None:
        self.initialized = False
        self.coast_count = 0
        self.pos = None
        self.vel = (0.0, 0.0)


# runs yolov8-pose + bytetrack for players and yolo + overlapped motion + Kalman filter for the ball.
class VolleyballTracker:
    def __init__(self, config: TrackerConfig, fps: float = 30.0) -> None:
        self.config = config
        self.fps = max(float(fps), 1.0)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
        self.pose_model = YOLO(config.pose_model_path)
        self.ball_model = YOLO(config.ball_model_path)
        self.pose_model.to(self.device)
        self.ball_model.to(self.device)
        if config.ball_class_id not in self.ball_model.names:
            raise ValueError("Ball class is absent from the selected weights. Check --ball-class-id.")
        self.pose_imgsz = config.pose_imgsz or (1280 if self.device == "cuda" else 640)
        self.ball_imgsz = config.ball_imgsz or (960 if self.device == "cuda" else 640)
        # Tighter physically plausible jump gate (prevents 140px+ single-frame teleports)
        self._max_jump_px = min(115.0, config.ball_max_jump_px) * (30.0 / self.fps)
        self._last_ball_pos: Optional[Tuple[float, float]] = None
        self._last_ball_vel: Tuple[float, float] = (0.0, 0.0)
        self._missed_ball_frames: int = 0
        self._kalman: Optional[BallKalmanFilter] = None
        self._foot_history: Dict[int, Tuple[float, float]] = {}
        self._foot_last_seen: Dict[int, int] = {}
        self._frame_idx: int = 0
        self._last_detection_frame = -1000
        self._court_cache: Optional[Tuple[int, int, int, int]] = None
        self._court_info_cache: Optional[Dict] = None
        self._court_cache_frame: int = -999
        self.last_court_bounds: Optional[Tuple[int, int, int, int]] = None
        self.last_ball_vel: Tuple[float, float] = (0.0, 0.0)
        self.last_ball_source: str = "none"
        self._gray_history: deque[np.ndarray] = deque(maxlen=3)
        self._motion_size: Tuple[int, int] = (480, 270)
        self._motion_pool = ThreadPoolExecutor(max_workers=1)
        self.ball_smoother = TrajectorySmoother(
            max_len=config.ball_history_len,
            smooth_window=config.smooth_window,
            max_missing_streak=max(4, round(6 * (self.fps / 30.0))),
        )

    def close(self) -> None:
        self._motion_pool.shutdown(wait=False)

    def _run_models(self, frame: np.ndarray):
        with torch.inference_mode():
            pose_res = self.pose_model.track(
                source=frame,
                persist=True,
                conf=min(0.22, self.config.conf_threshold),
                iou=self.config.iou_threshold,
                imgsz=self.pose_imgsz,
                classes=[0],
                tracker=self.config.tracker_config,
                device=self.device,
                verbose=False,
            )[0]
            # Use slightly lower YOLO conf so small/distant balls near the Kalman prediction lock cleanly
            ball_res = self.ball_model.predict(
                source=frame,
                conf=0.09,
                classes=[self.config.ball_class_id],
                imgsz=self.ball_imgsz,
                device=self.device,
                verbose=False,
            )[0]
        return pose_res, ball_res

    # extract tracked court players (with smoothed floor anchor + keypoints) and smoothed ball position.
    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[List[Dict], Optional[Tuple[float, float]], List[Tuple[float, float]]]:
        self._frame_idx += 1
        h, w = frame.shape[:2]
        mw, mh = self._motion_size
        small_gray = cv2.cvtColor(cv2.resize(frame, (mw, mh)), cv2.COLOR_BGR2GRAY)
        self._gray_history.append(small_gray)

        # Motion peaks may be spectators, logos or limbs. Use them only to
        # bridge a recent detector track, never to start one.
        motion_fut = None
        if (self._court_cache is not None and len(self._gray_history) == 3
                and self._frame_idx - self._last_detection_frame <= max(2, round(self.fps * 0.2))):
            g0, g1, g2 = self._gray_history[0], self._gray_history[1], self._gray_history[2]
            motion_fut = self._motion_pool.submit(fast_motion_candidates, g0, g1, g2)

        # Sample both models on the same frames. The pipeline stride controls
        # cost without mixing motion predictions into measured displacement.
        pose_res, ball_res = self._run_models(frame)

        players: List[Dict] = []
        if pose_res.boxes is not None and len(pose_res.boxes) > 0:
            boxes = pose_res.boxes.xyxy.cpu().numpy()
            ids = pose_res.boxes.id.cpu().numpy() if pose_res.boxes.id is not None else None
            kps_all = (
                pose_res.keypoints.xy.cpu().numpy()
                if pose_res.keypoints is not None
                else None
            )
            for idx in range(len(boxes)):
                bbox = tuple(map(float, boxes[idx]))
                kps = kps_all[idx] if kps_all is not None else None
                players.append({
                    "id": int(ids[idx]) if ids is not None else idx,
                    "bbox": bbox,
                    "keypoints": kps,
                })

        # cache court polygon + floor mask across 6 frames to save CPU time on smooth pans
        if self._frame_idx - self._court_cache_frame >= 6:
            self._court_info_cache = detect_court_info(frame)
            self._court_cache = self._court_info_cache["bounds"] if self._court_info_cache else None
            self._court_cache_frame = self._frame_idx
        self.last_court_bounds = self._court_cache

        # restrict tracking strictly to players standing inside the court polygon & on court surface
        if self.config.filter_court and players:
            players = filter_players_in_court(
                players,
                frame.shape,
                court_bounds=self._court_cache,
                roi=self.config.court_roi,
                court_info=self._court_info_cache,
            )

        # smooth each player's floor anchor so NBA 2K rings glide steadily without jitter
        for p in players:
            pid = p["id"]
            raw_fx, raw_fy = get_player_foot_point(p["bbox"], p.get("keypoints"))
            prev = self._foot_history.get(pid)
            if prev is not None and (self._frame_idx - self._foot_last_seen.get(pid, -999)) <= 5:
                dist = calculate_distance(prev, (raw_fx, raw_fy))
                alpha = 1.0 if dist > 90.0 else 0.45
                fx = prev[0] + (raw_fx - prev[0]) * alpha
                fy = prev[1] + (raw_fy - prev[1]) * alpha
            else:
                fx, fy = raw_fx, raw_fy
            self._foot_history[pid] = (fx, fy)
            self._foot_last_seen[pid] = self._frame_idx
            p["foot"] = (fx, fy)

        if self._frame_idx % 120 == 0:
            stale_ids = [
                pid for pid, seen in self._foot_last_seen.items() if self._frame_idx - seen > 180
            ]
            for pid in stale_ids:
                self._foot_history.pop(pid, None)
                self._foot_last_seen.pop(pid, None)

        if self._kalman is None:
            self._kalman = BallKalmanFilter(
                fps=self.fps,
                frame_height=float(h),
                max_coast_frames=max(3, round(5 * (self.fps / 30.0))),
            )

        # Predict expected ball position using gravity-aware Kalman filter
        pred_pos = self._kalman.predict() if self._kalman.initialized else None
        scale = self._kalman.scale
        max_step = self._max_jump_px * scale
        acq_conf_min = max(0.18, self.config.conf_threshold - 0.08)

        raw_ball_pos: Optional[Tuple[float, float]] = None
        ball_source = "none"
        if ball_res is not None and ball_res.boxes is not None and len(ball_res.boxes) > 0:
            xyxy = ball_res.boxes.xyxy.cpu().numpy()
            confs = ball_res.boxes.conf.cpu().numpy()
            if pred_pos is not None and self._missed_ball_frames <= 6:
                # When locked, accept low-conf YOLO (>=0.09) ONLY if tightly consistent with Kalman prediction
                raw_ball_pos = select_ball_detection(
                    xyxy,
                    confs,
                    last_pos=pred_pos,
                    last_vel=(0.0, 0.0),
                    missed_frames=min(self._missed_ball_frames, 2),
                    max_jump_px=max_step * 0.90,
                )
            else:
                # When re-acquiring, require stronger confidence so logos/heads don't trigger false locks
                keep = confs >= acq_conf_min
                if np.any(keep):
                    raw_ball_pos = select_ball_detection(
                        xyxy[keep],
                        confs[keep],
                        last_pos=None,
                        max_jump_px=max_step,
                    )
            if raw_ball_pos is not None:
                ball_source = "yolo"

        # Overlapped CPU motion fallback (already completed while GPU ran pose/ball)
        if raw_ball_pos is None and motion_fut is not None and self._court_cache is not None:
            cands = motion_fut.result()
            if cands:
                sx, sy = w / float(mw), h / float(mh)
                boxes_m = []
                confs_m = []
                bx1, by1, bx2, by2 = self._court_cache
                for u, v, contrast in cands:
                    fx, fy = u * sx, v * sy
                    if fy > h * 0.72 and pred_pos is None:
                        continue
                    if fy > by1 - 0.02 * h and fy < by1 + 0.05 * h and (fx < bx1 + 0.08 * w or fx > bx2 - 0.08 * w):
                        continue
                    boxes_m.append([fx - 8.0, fy - 8.0, fx + 8.0, fy + 8.0])
                    confs_m.append(min(0.55, max(0.18, contrast / 120.0)))
                if boxes_m and pred_pos is not None and self._missed_ball_frames <= 6:
                    # The three-frame detector observes the middle image.
                    # Compare to the previous track and extrapolate by one frame.
                    previous = self._last_ball_pos or pred_pos
                    candidate = select_ball_detection(
                        np.asarray(boxes_m), np.asarray(confs_m), last_pos=previous,
                        max_jump_px=max_step * 0.35,
                    )
                    if candidate is not None:
                        raw_ball_pos = tuple(c + v for c, v in zip(candidate, self._last_ball_vel))
                        ball_source = "motion"
        elif motion_fut is not None:
            motion_fut.result()

        # Hard physical jump guard against any outlier teleport on active consecutive frames
        if raw_ball_pos is not None and self._last_ball_pos is not None and self._kalman.initialized:
            max_allowed = max_step * min(2.0, 1.0 + 0.15 * self._missed_ball_frames)
            if calculate_distance(raw_ball_pos, self._last_ball_pos) > max_allowed:
                raw_ball_pos = None
                ball_source = "none"

        if ball_source == "yolo":
            self._last_detection_frame = self._frame_idx

        # Kalman update or brief coasting bridge across net/player occlusions
        best_ball_pos: Optional[Tuple[float, float]] = None
        if raw_ball_pos is not None:
            if self._missed_ball_frames > max(6, round(10 * (self.fps / 30.0))):
                self._kalman.reset()
            best_ball_pos = self._kalman.update(raw_ball_pos, trust_high=(ball_source == "yolo"))
            self._last_ball_pos = best_ball_pos
            self._last_ball_vel = self._kalman.vel
            self._missed_ball_frames = 0
        elif self._kalman.can_coast():
            coasted = self._kalman.step_coast()
            if coasted is not None and 0 <= coasted[0] <= w and 0 <= coasted[1] <= h:
                best_ball_pos = coasted
                ball_source = "kalman"
                self._last_ball_pos = best_ball_pos
                self._last_ball_vel = self._kalman.vel
                self._missed_ball_frames += 1
            else:
                self._missed_ball_frames += 1
        else:
            self._missed_ball_frames += 1
            if self._missed_ball_frames > max(8, round(14 * (self.fps / 30.0))):
                self._kalman.reset()

        self.last_ball_source = ball_source
        self.last_ball_vel = self._last_ball_vel
        self.ball_smoother.update(best_ball_pos)
        return players, best_ball_pos, self.ball_smoother.get_smoothed_trail()


# background video decoder that overlaps H.264 decoding with GPU inference.
class FramePrefetcher:
    def __init__(
        self,
        cap: cv2.VideoCapture,
        stride: int = 1,
        max_frames: Optional[int] = None,
        queue_size: int = 16,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self._cap = cap
        self._stride = max(1, int(stride))
        self._max_frames = max_frames
        self._queue: Queue = Queue(maxsize=queue_size)
        self._error: Exception | None = None
        self._stop = stop_event
        self._done = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        emitted = 0
        raw_idx = 0
        try:
            while True:
                if self._done.is_set() or (self._stop is not None and self._stop.is_set()):
                    break
                if self._max_frames is not None and emitted >= self._max_frames:
                    break
                if self._stride > 1 and (raw_idx % self._stride) != 0:
                    if not self._cap.grab():
                        break
                    raw_idx += 1
                    continue
                ok, frame = self._cap.read()
                if not ok:
                    break
                while not self._done.is_set():
                    try:
                        self._queue.put((raw_idx, frame), timeout=0.1)
                        break
                    except Full:
                        if self._stop is not None and self._stop.is_set():
                            return
                emitted += 1
                raw_idx += 1
        except Exception as exc:
            self._error = exc
        finally:
            while True:
                try:
                    self._queue.put(self._sentinel, timeout=0.1)
                    break
                except Full:
                    if self._done.is_set():
                        break

    def read(self):
        while not self._done.is_set():
            try:
                item = self._queue.get(timeout=0.25)
            except Empty:
                if self._stop is not None and self._stop.is_set():
                    return None
                continue
            if item is self._sentinel:
                if self._error:
                    raise RuntimeError("Video decoding failed") from self._error
                return None
            return item

    def close(self) -> None:
        self._done.set()
        # drain briefly so producer thread can exit promptly
        try:
            while True:
                self._queue.get_nowait()
        except Empty:
            pass
        self._thread.join(timeout=2.0)


# background video encoder/writer so mp4v encoding never stalls GPU inference.
class AsyncVideoWriter:
    def __init__(self, writer: cv2.VideoWriter, queue_size: int = 24) -> None:
        self._writer = writer
        self._queue: Queue = Queue(maxsize=queue_size)
        self._error: Exception | None = None
        self._sentinel = object()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._sentinel:
                break
            # Drain on failure so a blocked producer can always finish.
            if self._error is None:
                try:
                    self._writer.write(item)
                except Exception as exc:
                    self._error = exc

    def _check_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("Video encoding failed") from self._error

    def write(self, frame: np.ndarray) -> None:
        self._check_error()
        self._queue.put(frame)

    def release(self) -> None:
        self._queue.put(self._sentinel)
        self._thread.join()
        self._writer.release()
        self._check_error()
