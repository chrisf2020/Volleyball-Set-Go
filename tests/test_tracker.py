# unit tests for utilities, tracking, and the video pipeline.
# run with: .venv/bin/python -m pytest tests/test_tracker.py -v

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from volleyball_set_go.video_pipeline import run_pipeline
from volleyball_set_go.tracker_engine import BallKalmanFilter, MatchStats, StatsEngine, TrajectorySmoother, select_ball_detection
from volleyball_set_go.utils import (
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    TrackerConfig,
    attach_stats_sidebar,
    calculate_distance,
    crop_logo_beside_text,
    detect_court_bounds,
    detect_court_info,
    draw_detections,
    draw_floor_point_marker,
    extract_dominant_color,
    filter_players_in_court,
    get_bbox_center,
    get_player_foot_point,
    is_foot_on_court_surface,
)


# helper to build a synthetic player dictionary with wrist and shoulder keypoints.
def _make_player(track_id: int, wrist_xy, shoulder_y: float):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[KP_LEFT_WRIST] = wrist_xy
    kps[KP_RIGHT_WRIST] = wrist_xy
    kps[KP_LEFT_SHOULDER] = (wrist_xy[0], shoulder_y)
    kps[KP_RIGHT_SHOULDER] = (wrist_xy[0], shoulder_y)
    return {"id": track_id, "bbox": (0, 0, 100, 200), "keypoints": kps}


# --- utils tests ---

def test_get_bbox_center():
    assert get_bbox_center((10, 20, 30, 60)) == (20.0, 40.0)


def test_calculate_distance():
    assert calculate_distance((0, 0), (3, 4)) == pytest.approx(5.0)


def test_crop_logo_beside_text():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    crop = crop_logo_beside_text(frame, (100, 40, 180, 70))
    assert crop.size > 0
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_extract_dominant_color_finds_solid_color():
    # create a mostly red image (bgr: 0, 0, 220)
    crop = np.full((40, 40, 3), (0, 0, 220), dtype=np.uint8)
    b, g, r = extract_dominant_color(crop)
    assert r > 180 and b < 40 and g < 40


def test_extract_dominant_color_handles_empty():
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    assert extract_dominant_color(empty) == (0, 215, 255)


def test_draw_detections_preserves_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    players = [_make_player(1, (100.0, 120.0), shoulder_y=150.0)]
    ball_pos = (300.0, 200.0)
    trail = [(280.0, 210.0), (290.0, 205.0), (300.0, 200.0)]

    out = draw_detections(frame, players, ball_pos, trail, net_y=220, last_event="attack (#1)")
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_attach_stats_sidebar_expands_width():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = attach_stats_sidebar(
        frame,
        {"attacks": "2 (50.0%)", "hit %": "0.500"},
        sidebar_width=320,
        teams=["psu", "neb"],
        team_colors=[(120, 40, 10), (0, 0, 200)],
    )
    assert out.shape == (480, 960, 3)


# --- trajectorysmoother tests ---

def test_smoother_falls_back_when_few_points():
    smoother = TrajectorySmoother(max_len=10, smooth_window=5)
    smoother.update((10.0, 20.0))
    smoother.update(None)
    smoother.update((12.0, 22.0))

    trail = smoother.get_smoothed_trail()
    assert len(trail) == 2
    assert trail[0] == (10.0, 20.0)


def test_smoother_applies_savgol_filter():
    smoother = TrajectorySmoother(max_len=20, smooth_window=5)
    # feed a noisy linear path
    raw_points = [(float(i * 10), float(i * 10 + (1 if i % 2 == 0 else -1))) for i in range(10)]
    for pt in raw_points:
        smoother.update(pt)

    smoothed = smoother.get_smoothed_trail()
    assert len(smoothed) == 10
    # verify middle y value moved closer to the true line (50.0) than the noisy spike
    assert abs(smoothed[5][1] - 50.0) < abs(raw_points[5][1] - 50.0)


# --- matchstats & statsengine tests ---

def test_match_stats_percentages():
    s = MatchStats(attacks=10, kills=6, attack_errors=2, sets=5, digs=5)
    assert s.hitting_pct == 0.4
    assert s.attack_share_pct == 50.0


def test_match_stats_zero_division_safe():
    s = MatchStats()
    assert s.hitting_pct == 0.0
    assert s.attack_share_pct == 0.0


def test_stats_engine_detects_spike():
    engine = StatsEngine(wrist_dist_px=60.0, cooldown_frames=5, net_y=150.0)
    # wrist (y=120) is above shoulder (y=180)
    players = [_make_player(3, (200.0, 120.0), shoulder_y=180.0)]

    assert engine.update(0, players, (200.0, 100.0)) is None
    assert engine.update(1, players, (205.0, 125.0)) == "attack (#3)"
    assert engine.stats.attacks == 1


def test_stats_engine_detects_dig():
    engine = StatsEngine(wrist_dist_px=60.0, cooldown_frames=5, net_y=150.0)
    # wrist (y=260) is below shoulder (y=180)
    players = [_make_player(5, (200.0, 260.0), shoulder_y=180.0)]

    engine.update(0, players, (200.0, 240.0))
    engine.update(1, players, (200.0, 255.0))  # ball moving down (dy = +15)
    assert engine.update(2, players, (202.0, 240.0)) == "dig (#5)"  # ball pops up (dy = -15)
    assert engine.stats.digs == 1


def test_stats_engine_flags_possible_serve_from_baseline():
    engine = StatsEngine(wrist_dist_px=60.0, cooldown_frames=5, net_y=400.0)
    player = _make_player(8, (200.0, 750.0), shoulder_y=790.0)
    player["bbox"] = (150.0, 650.0, 250.0, 850.0)
    players = [player]

    assert engine.update(0, players, (200.0, 780.0)) is None
    assert engine.update(1, players, (205.0, 750.0)) == "possible serve (#8)"
    assert engine.stats.serves == 1


# --- main pipeline tests ---

def test_run_pipeline_raises_on_invalid_source():
    config = TrackerConfig()
    with patch("volleyball_set_go.video_pipeline.cv2.VideoCapture") as mock_cap:
        instance = MagicMock()
        instance.isOpened.return_value = False
        mock_cap.return_value = instance

        with pytest.raises(FileNotFoundError):
            run_pipeline("missing.mp4", None, config, display=False, use_ocr=False)


def test_run_pipeline_stops_at_max_seconds():
    config = TrackerConfig()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch("volleyball_set_go.video_pipeline.cv2.VideoCapture") as mock_cap, patch("volleyball_set_go.video_pipeline.VolleyballTracker") as mock_tracker:
        instance = MagicMock()
        instance.isOpened.return_value = True
        instance.get.side_effect = [640, 480, 2.0]
        instance.read.side_effect = [(True, frame)] * 5
        mock_cap.return_value = instance
        mock_tracker.return_value.process_frame.return_value = ([], None, [])

        processed = run_pipeline(
            "video.mp4",
            None,
            config,
            display=False,
            use_ocr=False,
            max_seconds=1,
        )

    assert processed == 2
    assert instance.read.call_count == 2


def test_stats_engine_normalizes_velocity_for_60fps():
    engine = StatsEngine(wrist_dist_px=60.0, cooldown_frames=5, net_y=150.0, fps=60.0)
    players = [_make_player(3, (200.0, 120.0), shoulder_y=180.0)]

    # half the per-frame displacement of a 30fps spike still classifies as an attack at 60fps
    assert engine.update(0, players, (200.0, 100.0)) is None
    assert engine.update(1, players, (202.5, 112.5)) == "attack (#3)"
    assert engine.stats.attacks == 1


def test_stats_engine_ignores_velocity_jump_across_long_ball_gap():
    engine = StatsEngine(wrist_dist_px=60.0, cooldown_frames=5, net_y=150.0, fps=30.0)
    players = [_make_player(3, (200.0, 120.0), shoulder_y=180.0)]

    assert engine.update(0, players, (100.0, 50.0)) is None
    # 12-frame dropout should reset velocity instead of firing a fake attack
    assert engine.update(12, players, (200.0, 120.0)) is None
    assert engine.stats.attacks == 0


def test_smoother_expires_stale_trail_after_long_miss():
    smoother = TrajectorySmoother(max_len=20, smooth_window=5, max_missing_streak=4)
    smoother.update((10.0, 10.0))
    smoother.update((20.0, 20.0))
    for _ in range(4):
        smoother.update(None)
    assert smoother.get_smoothed_trail() == []


def test_select_ball_detection_rejects_far_low_conf_outlier():
    boxes = np.array([
        [900, 50, 920, 70],   # far false positive with slightly higher conf
        [105, 105, 125, 125], # consistent with last ball position
    ], dtype=np.float32)
    confs = np.array([0.45, 0.35], dtype=np.float32)
    selected = select_ball_detection(boxes, confs, last_pos=(100.0, 100.0), last_vel=(10.0, 10.0), missed_frames=0)
    assert selected == (115.0, 115.0)


def test_run_pipeline_stop_event_does_not_publish_partial_output(tmp_path):
    import threading
    config = TrackerConfig()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    output_file = tmp_path / "out.mp4"
    stop_event = threading.Event()
    stop_event.set()

    with patch("volleyball_set_go.video_pipeline.cv2.VideoCapture") as mock_cap, patch("volleyball_set_go.video_pipeline.VolleyballTracker"):
        instance = MagicMock()
        instance.isOpened.return_value = True
        instance.get.side_effect = [640, 480, 30.0]
        instance.read.return_value = (True, frame)
        mock_cap.return_value = instance

        processed = run_pipeline(
            "video.mp4",
            str(output_file),
            config,
            display=False,
            use_ocr=False,
            stop_event=stop_event,
        )

    assert processed == 0
    assert not output_file.exists()


def test_filter_players_in_court_drops_crowd_and_edges():
    crowd = {"id": 1, "bbox": (400, 50, 440, 140), "keypoints": None}
    far_edge = {"id": 2, "bbox": (5, 350, 45, 500), "keypoints": None}
    bottom_fan = {"id": 3, "bbox": (500, 620, 560, 710), "keypoints": None}
    court_player = {"id": 4, "bbox": (500, 320, 560, 520), "keypoints": None}

    kept = filter_players_in_court(
        [crowd, far_edge, bottom_fan, court_player],
        frame_shape=(720, 1280, 3),
        court_bounds=(100, 280, 1180, 610),
        roi=(0.06, 0.34, 0.94, 0.88),
    )
    assert [p["id"] for p in kept] == [4]


def test_filter_players_in_court_skips_crowd_when_no_court_visible():
    fan1 = {"id": 1, "bbox": (200, 120, 600, 700), "keypoints": None}
    fan2 = {"id": 2, "bbox": (550, 50, 950, 690), "keypoints": None}
    kept = filter_players_in_court([fan1, fan2], frame_shape=(720, 1280, 3), court_bounds=None)
    assert kept == []


def test_detect_court_bounds_supports_orange_and_blue_taraflex():
    # Orange inner court (BGR for warm orange: ~40, 120, 235)
    orange_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    orange_frame[140:280, 120:520] = (40, 120, 235)
    assert detect_court_bounds(orange_frame) is not None

    # Blue/teal Taraflex court (BGR: ~180, 160, 30)
    blue_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    blue_frame[130:300, 80:560] = (180, 160, 30)
    assert detect_court_bounds(blue_frame) is not None


def test_court_polygon_rejects_person_outside_angled_sideline_or_on_stand():
    # Trapezoidal court polygon (narrower at top, wider at bottom)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    trap = np.array([[180, 140], [460, 140], [560, 300], [80, 300]], dtype=np.int32)
    cv2_ok = __import__("cv2").fillConvexPoly(frame, trap, (40, 120, 235))
    info = detect_court_info(cv2_ok)
    assert info is not None
    # Inside the trapezoid on orange floor -> kept
    assert is_foot_on_court_surface((320.0, 220.0), info) is True
    # Inside bounding rectangle (100..560, 140..300) but OUTSIDE angled left sideline -> rejected!
    assert is_foot_on_court_surface((100.0, 155.0), info) is False
    # Dark stand/hole cut out of the middle of the floor -> rejected!
    frame[200:250, 300:340] = (10, 10, 10)
    info_hole = detect_court_info(frame)
    assert info_hole is not None
    assert is_foot_on_court_surface((320.0, 210.0), info_hole) is False


def test_stats_engine_detects_side_view_baseline_serve():
    engine = StatsEngine(wrist_dist_px=85.0, cooldown_frames=8, net_y=320.0, fps=30.0, frame_width=1280.0, frame_height=720.0)
    # Server standing near the RIGHT side baseline (x=1140) launching left toward Team A
    server = _make_player(12, (1140.0, 340.0), shoulder_y=380.0)
    server["bbox"] = (1100.0, 320.0, 1180.0, 560.0)
    court = (100, 260, 1180, 620)
    assert engine.update(0, [server], (1140.0, 350.0), court_bounds=court) is None
    ev = engine.update(1, [server], (1120.0, 338.0), court_bounds=court)
    assert ev == "possible serve (#12)"
    assert engine.stats.serves == 1
    assert engine.team_stats["B"].serves == 1


def test_stats_engine_catches_hit_with_occluded_wrists_via_sharp_turn():
    engine = StatsEngine(wrist_dist_px=85.0, cooldown_frames=8, net_y=320.0, fps=30.0, frame_width=1280.0, frame_height=720.0)
    # Player with NO wrist keypoints (occluded behind body/net)
    player = {"id": 4, "bbox": (460.0, 320.0, 540.0, 560.0), "keypoints": None}
    assert engine.update(0, [player], (480.0, 360.0)) is None
    assert engine.update(1, [player], (500.0, 385.0)) is None
    # Ball sharply pops upward off the player
    ev = engine.update(2, [player], (510.0, 365.0))
    assert ev is not None and "#4" in ev
    assert engine.team_stats["A"].digs + engine.team_stats["A"].attacks + engine.team_stats["A"].sets == 1


def test_stats_engine_awards_point_when_ball_bounces_on_floor():
    engine = StatsEngine(wrist_dist_px=85.0, cooldown_frames=8, net_y=320.0, fps=30.0, frame_width=1280.0, frame_height=720.0)
    court = (100, 260, 1180, 620)
    # Team A attacks from left side
    attacker = _make_player(7, (420.0, 320.0), shoulder_y=360.0)
    attacker["bbox"] = (380.0, 300.0, 460.0, 520.0)
    assert engine.update(0, [attacker], (410.0, 290.0), court_bounds=court) is None
    assert engine.update(1, [attacker], (425.0, 315.0), court_bounds=court) == "attack (#7)"
    # Ball travels across to Team B's open floor (x=920, y=560) and bounces up with no player near
    assert engine.update(6, [attacker], (890.0, 500.0), court_bounds=court) is None
    assert engine.update(7, [attacker], (910.0, 560.0), court_bounds=court) is None
    ev = engine.update(8, [attacker], (925.0, 540.0), court_bounds=court)
    assert ev == "point A (floor bounce)"
    assert engine.score == {"A": 1, "B": 0}
    assert engine.team_stats["A"].kills == 0


def test_stats_engine_awards_point_for_out_of_bounds_floor_bounce():
    engine = StatsEngine(wrist_dist_px=85.0, cooldown_frames=8, net_y=320.0, fps=30.0, frame_width=1280.0, frame_height=720.0)
    court = (100, 260, 1180, 620)
    attacker = _make_player(7, (420.0, 320.0), shoulder_y=360.0)
    attacker["bbox"] = (380.0, 300.0, 460.0, 520.0)
    engine.update(0, [attacker], (410.0, 290.0), court_bounds=court)
    engine.update(1, [attacker], (425.0, 315.0), court_bounds=court)
    # Ball bounces well OUT past Team B's right baseline (x=1255 > 1180 + margin)
    engine.update(6, [attacker], (1235.0, 500.0), court_bounds=court)
    engine.update(7, [attacker], (1250.0, 565.0), court_bounds=court)
    ev = engine.update(8, [attacker], (1260.0, 545.0), court_bounds=court)
    assert ev == "point B (out)"
    assert engine.score == {"A": 0, "B": 1}
    assert engine.team_stats["A"].attack_errors == 0


def test_draw_floor_point_marker_preserves_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_floor_point_marker(frame, (320.0, 360.0), "A", 0.35)
    assert frame.shape == (480, 640, 3)
    assert frame.sum() > 0


def test_ball_kalman_filter_coasts_smoothly_and_damps_velocity():
    kf = BallKalmanFilter(fps=30.0, frame_height=720.0, max_coast_frames=3)
    for i in range(6):
        kf.predict()
        est = kf.update((100.0 + i * 15.0, 200.0 - i * 4.0), trust_high=True)
    # Coasts forward up to max_coast_frames while damping speed gently
    p1 = kf.predict(); c1 = kf.step_coast()
    assert c1 is not None and c1[0] > est[0]
    p2 = kf.predict(); c2 = kf.step_coast()
    p3 = kf.predict(); c3 = kf.step_coast()
    assert c2 is not None and c3 is not None
    assert kf.step_coast() is None
    kf.reset()
    assert kf.initialized is False


def test_draw_detections_ring_style_preserves_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    players = [_make_player(9, (220.0, 260.0), shoulder_y=290.0)]
    players[0]["bbox"] = (180, 240, 260, 420)
    out = draw_detections(frame, players, None, [], style="ring")
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_stats_engine_attributes_contacts_but_does_not_infer_kills_from_points():
    engine = StatsEngine(wrist_dist_px=80.0, cooldown_frames=5, net_y=150.0, frame_width=1280.0)
    # Team A player on left side (x=200 < 640)
    player_a = _make_player(3, (200.0, 120.0), shoulder_y=180.0)
    player_a["bbox"] = (150, 90, 250, 280)
    assert engine.update(0, [player_a], (200.0, 100.0)) is None
    assert engine.update(1, [player_a], (205.0, 125.0)) == "attack (#3)"
    assert engine.team_stats["A"].attacks == 1
    assert engine.team_stats["B"].attacks == 0

    # The scoreboard alone does not identify the rally-ending play.
    engine.record_team_point("A", frame_idx=10)
    assert engine.team_stats["A"].kills == 0
    assert "hit %" not in engine.stats.as_hud_dict()


def test_attach_stats_sidebar_renders_score_and_team_table():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = attach_stats_sidebar(
        frame,
        {"hit %": "0.500"},
        sidebar_width=320,
        teams=["Penn State", "Nebraska"],
        score=(6, 5),
        team_stats={
            "A": {"attacks": 4, "kills": 2, "sets": 5, "digs": 3, "blocks": 1, "serves": 2},
            "B": {"attacks": 3, "kills": 1, "sets": 4, "digs": 2, "blocks": 0, "serves": 2},
        },
    )
    assert out.shape == (720, 1600, 3)


def test_sampling_limits_and_cropped_views():
    from volleyball_set_go.video_pipeline import sampling_plan, analysis_bounds, wide_view

    assert sampling_plan(60, 0, 1.01) == (60, 2, 31)
    assert sampling_plan(30, 3, .01) == (30, 3, 1)
    with pytest.raises(ValueError):
        sampling_plan(30, -1, 1)
    shape = (720, 1280, 3)
    assert not wide_view((0, 180, 1200, 720), shape)
    assert wide_view((0, 180, 1200, 620), shape)
    assert analysis_bounds((0, 180, 1200, 620), shape) is None
    assert analysis_bounds((80, 180, 1200, 620), shape) == (80, 180, 1200, 620)


def test_lost_ball_does_not_award_a_point():
    engine = StatsEngine(net_y=320, fps=30)
    engine._rally_active = True
    engine._last_event_info = (1, "A", "attack")
    engine._prev_ball_frame = 2
    engine._prev_ball_pos = (990, 590)
    assert engine.update(65, [], None, (100, 260, 1180, 620)) is None
    assert engine.score == {"A": 0, "B": 0}


def test_output_cannot_replace_input_and_failed_writer_preserves_existing_file(tmp_path):
    source, target = tmp_path / "input.mp4", tmp_path / "result.mp4"
    target.write_bytes(b"original")
    with pytest.raises(ValueError, match="different"):
        run_pipeline(str(source), str(source), TrackerConfig(), display=False, use_ocr=False)
    with patch("volleyball_set_go.video_pipeline.cv2.VideoCapture") as cap, patch("volleyball_set_go.video_pipeline.cv2.VideoWriter") as writer:
        cap.return_value.get.side_effect = [640, 480, 30]
        writer.return_value.isOpened.return_value = False
        with pytest.raises(RuntimeError, match="writer"):
            run_pipeline(str(source), str(target), TrackerConfig(), display=False, use_ocr=False)
        cap.return_value.release.assert_called_once()
    assert target.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


def test_background_failures_reach_the_caller():
    from volleyball_set_go.tracker_engine import AsyncVideoWriter, FramePrefetcher

    cap = MagicMock()
    cap.read.side_effect = OSError("decode")
    reader = FramePrefetcher(cap)
    with pytest.raises(RuntimeError, match="decoding"):
        reader.read()
    reader.close()
    writer = MagicMock()
    writer.write.side_effect = OSError("encode")
    output = AsyncVideoWriter(writer)
    output.write(np.zeros((32, 32, 3)))
    with pytest.raises(RuntimeError, match="encoding"):
        output.release()
    writer.release.assert_called_once()
