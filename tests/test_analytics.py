"""Unit tests for SmashVision-style analytics: ball physics, zones, heatmaps,
per-player kinematics, rotations, Data Volley (.dvw), and HTML report exports.
"""
import pytest

from volleyball_set_go.analytics import (
    HeatmapGrid,
    MatchAnalytics,
    classify_court_zone,
    estimate_ball_speed_kmh,
    export_datavolley,
    export_html_report,
    meters_per_pixel,
    normalize_to_court,
)


def test_normalize_to_court_clamps_to_unit_square():
    assert normalize_to_court((100, 200), (720, 1280), court_bounds=(100, 200, 1100, 600)) == (0.0, 0.0)
    assert normalize_to_court((600, 400), (720, 1280), court_bounds=(100, 200, 1100, 600)) == pytest.approx((0.5, 0.5))
    assert normalize_to_court((1500, 900), (720, 1280), court_bounds=(100, 200, 1100, 600)) == (1.0, 1.0)


def test_estimate_ball_speed_kmh_scaled_and_rejects_outliers():
    m_per_px = meters_per_pixel((720, 1280), court_bounds=(100, 200, 1000, 600))
    assert m_per_px == pytest.approx(18.0 / 900.0)
    # 100 px = 2.0 m in 0.1 s = 20 m/s = 72 km/h
    assert estimate_ball_speed_kmh(100, 0, 0.1, m_per_px) == pytest.approx(72.0)
    # A rejected jump should not register as a peak.
    assert estimate_ball_speed_kmh(5000, 0, 0.05, m_per_px) == 0.0


def test_classify_court_zone_covers_both_teams_and_all_six_zones():
    team_a_zones = {classify_court_zone(x, y)[1] for x in (0.1, 0.4) for y in (0.1, 0.5, 0.9)}
    team_b_zones = {classify_court_zone(x, y)[1] for x in (0.6, 0.9) for y in (0.1, 0.5, 0.9)}
    assert classify_court_zone(0.1, 0.1)[0] == "A"
    assert classify_court_zone(0.9, 0.1)[0] == "B"
    assert team_a_zones == {1, 2, 3, 4, 5, 6}
    assert team_b_zones == {1, 2, 3, 4, 5, 6}


def test_heatmap_grid_accumulates_cells():
    hm = HeatmapGrid(cols=18, rows=9)
    hm.add(0.0, 0.0, weight=2)
    hm.add(0.99, 0.99, weight=3)
    data = hm.as_list()
    assert data[0][0] == 2
    assert data[8][17] == 3


def test_match_analytics_tracks_distance_speed_shots_and_rotations():
    ma = MatchAnalytics()
    court = (100, 200, 1100, 600)
    p1 = {"id": 7, "bbox": (200, 300, 260, 450), "foot": (230.0, 450.0)}
    p1_moved = {"id": 7, "bbox": (260, 300, 320, 450), "foot": (280.0, 450.0)}

    ma.update_frame(0.0, (720, 1280, 3), [p1], (300.0, 300.0), court_bounds=court)
    speed = ma.update_frame(0.1, (720, 1280, 3), [p1_moved], (400.0, 300.0), court_bounds=court)
    assert speed > 0

    shot = ma.record_action(
        0.1, (720, 1280, 3), "attack (#7)", 7, (400.0, 300.0), ball_vel=(20.0, 10.0), court_bounds=court, speed_kmh=speed
    )
    assert shot["action"] == "attack"
    assert shot["team"] == "A"
    assert shot["zone"] in range(1, 7)

    # First point sets serve to A; side-out point to B rotates B from R1 to R2
    ma.record_point("A")
    ma.record_point("B")
    snap = ma.snapshot()
    assert snap["rotations"] == {"A": 1, "B": 2}
    assert snap["players"][0]["id"] == 7
    assert snap["players"][0]["distance_m"] > 0
    assert snap["players"][0]["attacks"] == 1
    assert snap["ball_physics"]["max_speed_kmh"] > 0


def test_match_analytics_skips_ball_speed_on_uncalibrated_replay_shots():
    ma = MatchAnalytics()
    ma.update_frame(0.0, (720, 1280, 3), [], (200.0, 200.0), court_bounds=None)
    spd = ma.update_frame(0.05, (720, 1280, 3), [], (600.0, 200.0), court_bounds=None)
    assert spd == 0.0
    assert ma.max_ball_speed_kmh == 0.0


def test_datavolley_and_html_report_exports():
    data = {
        "score": {"A": 12, "B": 10},
        "frames": 600,
        "teams": [
            {"id": "A", "name": "Penn State", "stats": {"kills": 5, "kill_pct": 50.0, "receptions": 6, "blocks": 2, "block_attempts": 4, "serves_in": 4, "serves": 5, "serve_pct": 80.0}},
            {"id": "B", "name": "Nebraska", "stats": {"kills": 4, "kill_pct": 40.0, "receptions": 7, "blocks": 1, "block_attempts": 3, "serves_in": 5, "serves": 5, "serve_pct": 100.0}},
        ],
        "automatic": {"attacks": 8, "sets": 10, "digs": 7, "blocks": 2, "serves": 6},
        "timeline": [{"time": 12.4, "action": "spike", "team": "A", "player_id": 7, "label": "attack (#7)", "zone": 4}],
        "analytics": {"ball_physics": {"max_speed_kmh": 92.4, "avg_speed_kmh": 54.0}, "players": []},
    }
    dvw = export_datavolley(data).decode("utf-8")
    assert "[3DATAVOLLEYSCOUT]" in dvw
    assert "Penn State;Nebraska;12-10" in dvw
    assert "*07A" in dvw and "H#" not in dvw

    report = export_html_report(data).decode("utf-8")
    assert "Penn State vs Nebraska" in report
    assert "92.4 km/h" in report


def test_front_zone_is_three_metres_on_both_sides():
    assert classify_court_zone(0.30, 0.1) == ("A", 5)
    assert classify_court_zone(1 / 3, 0.1) == ("A", 4)
    assert classify_court_zone(2 / 3, 0.1) == ("B", 2)
    assert classify_court_zone(0.70, 0.1) == ("B", 1)


def test_missing_scale_or_teleport_cannot_set_peak_or_bridge_gap():
    shape, court = (720, 1280), (100, 200, 1100, 600)
    ma = MatchAnalytics()
    assert meters_per_pixel(shape) == 0
    for i, (x, bounds) in enumerate([(200, court), (1100, court), (900, None), (1000, court)]):
        ma.update_frame(i / 30, shape, [], (x, 300), bounds)
    assert ma.snapshot()["ball_physics"]["max_speed_kmh"] is None
    ma.update_frame(4 / 30, shape, [], (1010, 300), court)
    ma.update_frame(5 / 30, shape, [], None, court)
    physics = ma.snapshot()["ball_physics"]
    assert physics["last_speed_kmh"] is None
    assert physics["samples"] == 1
    assert physics["avg_speed_kmh"] == physics["max_speed_kmh"] == 19.4
    shot = ma.record_action(.2, shape, "set", None, None)
    assert shot["speed_kmh"] is None and shot["start"] is None and shot["zone"] is None
    assert sum(map(sum, ma.action_heatmap.grid)) == 0


def test_unscaled_player_movement_and_extreme_jumps_are_excluded():
    ma = MatchAnalytics()
    for i, x in enumerate([250, 350, 450, 550]):
        ma.update_frame(i / 30, (720, 1280), [{"id": 1, "foot": (x, 400)}], None,
                        None if i < 2 else (100, 200, 1100, 600))
    assert ma.snapshot()["players"][0]["distance_m"] is None
    assert ma.snapshot()["players"][0]["max_speed_kmh"] is None


def test_report_escapes_inputs_and_keeps_long_timeline_and_missing_values():
    data = {
        "teams": [{"name": "<script>", "stats": {}}],
        "score_source": "unavailable",
        "timeline": [{"time": i, "label": f"action-{i}!"} for i in range(105)]
    }
    report = export_html_report(data).decode()
    assert "action-0!" in report and "action-104!" in report
    assert "&lt;script&gt;" in report and "<script>" not in report
    assert "0.0 km/h" not in report and "Score (unavailable)" in report
    assert export_datavolley(data).decode().endswith("[3SCOUT]\n")
