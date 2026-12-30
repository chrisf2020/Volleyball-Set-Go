import pytest
import numpy as np

from volleyball_set_go.dashboard import DashboardState
from volleyball_set_go.tracker_engine import MatchStats


def test_dashboard_starts_with_team_placeholders():
    state = DashboardState()

    teams = state.snapshot()["teams"]

    assert [team["name"] for team in teams] == ["Team A", "Team B"]


def test_manual_team_stats_calculate_percentages_from_recorded_events():
    state = DashboardState()
    state.record_event("A", "kill")
    state.record_event("A", "attack")
    state.record_event("A", "block")
    state.record_event("A", "block_attempt")
    state.record_event("A", "serve_in")
    state.record_event("A", "serve_error")

    team = state.snapshot()["teams"][0]

    assert team["stats"]["kill_pct"] == pytest.approx(50.0)
    assert team["stats"]["block_pct"] == pytest.approx(50.0)
    assert team["stats"]["serve_pct"] == pytest.approx(50.0)


def test_dashboard_accepts_custom_team_names():
    state = DashboardState()
    state.set_teams(["Falcons", "Tigers"])

    assert [team["name"] for team in state.snapshot()["teams"]] == [
        "Falcons",
        "Tigers",
    ]


def test_dashboard_records_actions_with_timestamp_and_team():
    state = DashboardState()
    state.publish_frame(
        np.zeros((32, 32, 3), dtype=np.uint8),
        MatchStats(serves=1),
        "possible serve (#7)",
        ["Team A", "Team B"],
        {7: "B"},
        42,
        30.0,
    )

    assert state.timeline() == {
        "fps": 30.0,
        "events": [
            {
                "frame": 42,
                "time": 1.4,
                "action": "serve",
                "label": "possible serve (#7)",
                "player_id": 7,
                "team": "B",
                "automatic": {
                    "attacks": 0,
                    "sets": 0,
                    "digs": 0,
                    "blocks": 0,
                    "serves": 1,
                },
            }
        ],
    }


def test_score_can_be_updated_for_each_team():
    state = DashboardState()
    state.add_point("A")
    state.add_point("B")
    state.add_point("A")

    assert state.snapshot()["score"] == {"A": 2, "B": 1}


def test_player_highlights_keep_empty_frames_and_wrist_coordinates():
    import json
    state = DashboardState()
    points = np.zeros((17, 2))
    points[9] = [6, 8]
    player = {"id": 7, "bbox": [1, 2, 20, 30], "keypoints": points}
    for i, players in enumerate(([player], [], [player])):
        state.publish_frame(np.zeros((32, 32, 3), dtype=np.uint8), MatchStats(),
                            None, [], {}, i, 30, players)
    assert json.loads(state.highlights(1)) == [[], [[7, 1, 2, 20, 30, 6, 8]]]


def test_ball_trail_does_not_bridge_long_gaps_or_camera_cuts():
    from volleyball_set_go.ball_motion import interpolate
    assert interpolate([[10, 10], [20, 16]], 2)[:3] == [[10, 10], [15, 13], [20, 16]]
    assert interpolate([[10, 10], [850, 340]], 2)[1] is None
    assert interpolate([[10, 10], None, None, None, [20, 16]], 2)[2] is None


def test_fast_ball_beats_slow_head_in_motion_tracker():
    from volleyball_set_go.ball_motion import trajectory
    frames = [
        [(567, 246, 80), (428, 209, 54)],
        [(569, 249, 54), (407, 186, 57)],
        [(573, 253, 60), (386, 168, 59)],
        [(579, 263, 79), (367, 156, 88)],
    ]
    assert trajectory(frames)[1] == [407, 186]


def test_undo_reverts_points_and_manual_stats_in_order():
    state = DashboardState()
    state.add_point("A")
    state.record_event("B", "kill")
    state.add_point("B")

    assert state.snapshot()["can_undo"] is True
    assert state.undo_last() is True
    assert state.snapshot()["score"] == {"A": 1, "B": 0}
    assert state.undo_last() is True
    team_b = state.snapshot()["teams"][1]["stats"]
    assert team_b["kills"] == 0 and team_b["attacks"] == 0
    assert state.undo_last() is True
    assert state.snapshot()["score"] == {"A": 0, "B": 0}
    assert state.snapshot()["can_undo"] is False
    assert state.undo_last() is False


def test_reset_score_clears_points_without_clearing_stats():
    state = DashboardState()
    state.add_point("A")
    state.record_event("A", "serve_in")
    state.reset_score()

    snap = state.snapshot()
    assert snap["score"] == {"A": 0, "B": 0}
    assert snap["teams"][0]["stats"]["serves_in"] == 1


def test_export_json_and_csv_include_score_and_timeline():
    state = DashboardState()
    state.set_teams(["Alpha", "Beta"])
    state.add_point("A")
    state.record_event("A", "kill")
    state.publish_frame(
        np.zeros((32, 32, 3), dtype=np.uint8),
        MatchStats(attacks=1),
        "attack (#3)",
        ["Alpha", "Beta"],
        {3: "A"},
        60,
        30.0,
    )

    exported = state.export_data()
    assert exported["score"] == {"A": 1, "B": 0}
    assert len(exported["timeline"]) == 1

    csv_text = state.export_csv().decode("utf-8")
    assert "Alpha" in csv_text
    assert "attack" in csv_text
    assert "kill_pct" in csv_text


def test_progress_and_eta_reported_while_running():
    state = DashboardState()
    state.mark_running(fps=60.0, total_frames=100)
    for i in range(25):
        state.publish_frame(
            np.zeros((32, 32, 3), dtype=np.uint8),
            MatchStats(),
            None,
            [],
            {},
            i,
            60.0,
        )
    snap = state.snapshot()
    assert snap["progress_pct"] == pytest.approx(25.0)
    assert snap["processing_fps"] is not None and snap["processing_fps"] > 0
    assert snap["eta_seconds"] is not None


def test_stride_preserves_source_clock_and_both_overlay_layers():
    import json
    state = DashboardState()
    state.mark_running(fps=60, total_frames=2, stride=3)
    frame = np.zeros((54, 96, 3), dtype=np.uint8)
    for i in range(2):
        players = [{"id": i + 1, "bbox": (5, 3, 16, 20)}]
        state._analytics.update_frame(i / 20, frame.shape, players, (12, 15) if i == 0 else None)
        state.publish_frame(frame, MatchStats(), None, [], {}, i * 3, 60, players)
    snap = state.snapshot()
    assert snap["source_frames"] == 6 and snap["frames"] == 2 and snap["progress_pct"] == 100
    tracks = json.loads(state.tracks(2))
    assert [row[0][0] for row in tracks["players"]] == [1, 2, 2, 2]
    assert tracks["ball"] == [[120, 150], None, None, None]


def test_score_provenance_manual_override_undo_and_zero_reset():
    state = DashboardState()
    assert state.export_data()["score"] == {"A": None, "B": None}
    state.sync_scoreboard((1, 0), [], "floor")
    assert state.snapshot()["score_source"] == "floor"
    state.sync_scoreboard((8, 7), [], "ocr")
    assert state.snapshot()["score_source"] == "ocr"
    state.add_point("A")
    state.sync_scoreboard((8, 8), [], "ocr")
    assert state.snapshot()["score"] == {"A": 9, "B": 7}
    state.undo_last()
    assert state.snapshot()["score_source"] == "ocr"
    assert state.snapshot()["score"] == {"A": 8, "B": 8}
    state.sync_scoreboard((0, 0), [], "ocr")
    assert state.snapshot()["score"] == {"A": 0, "B": 0}
    state.reset_score()
    state.sync_scoreboard((0, 1), [], "ocr")
    assert state.snapshot()["score_source"] == "manual"
    assert state.snapshot()["score"]["B"] == 0
    state.follow_score()
    assert state.snapshot()["score"]["B"] == 1


def test_undo_and_reset_restore_rotation_history():
    state = DashboardState()
    state.add_point("A")
    before = state.analytics_snapshot()
    state.add_point("B")
    assert state.analytics_snapshot()["rotations"]["B"] == 2
    state.undo_last()
    assert state.analytics_snapshot() == before
    state.reset_score()
    assert state.analytics_snapshot() == DashboardState().analytics_snapshot()


def test_timeline_corrections_update_future_counts_player_and_court():
    state = DashboardState()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    players = [{"id": 3, "bbox": (30, 10, 40, 60), "foot": (35, 60)}]
    court = (10, 10, 190, 90)
    for idx, action in enumerate(["attack", "set"]):
        t = idx / 30
        state._analytics.update_frame(t, frame.shape, players, (160, 30), court)
        state._analytics.record_action(t, frame.shape, action, 3, (160, 30),
                                       court_bounds=court, frame_index=idx)
        state.publish_frame(frame, MatchStats(), action + " (#3)", [], {3: "A"}, idx, 30, players)
    assert state.edit_timeline_event(0, action="block")
    snap = state.export_data()
    assert snap["automatic"]["blocks"] == snap["team_cv_stats"]["A"]["blocks"] == 1
    assert snap["timeline"][1]["automatic"]["attacks"] == 0
    assert snap["analytics"]["players"][0]["blocks"] == 1
    assert snap["analytics"]["shots"][0]["team"] == "A"
    assert sum(snap["analytics"]["zones"]["A"]["block"].values()) == 1
    assert state.edit_timeline_event(0, delete=True)
    state.publish_frame(frame, MatchStats(attacks=1, sets=1), None, [], {}, 2, 30)
    after = state.export_data()
    assert after["automatic"]["attacks"] == after["automatic"]["blocks"] == 0
    assert after["analytics"]["players"][0]["touches"] == 1
    assert sum(map(sum, after["analytics"]["heatmaps"]["actions"])) == 1
    assert state.edit_timeline_event(1, delete=True)
    assert state.snapshot()["last_event"] is None


def test_manual_efficiency_and_kill_rate_are_distinct_and_undoable():
    state = DashboardState()
    state.record_event("A", "kill")
    state.record_event("A", "attack_error")
    stats = state.snapshot()["teams"][0]["stats"]
    assert stats["kill_pct"] == 50 and stats["hitting_pct"] == 0
    state.undo_last()
    assert state.snapshot()["teams"][0]["stats"]["hitting_pct"] == 1


def test_dashboard_rejects_untrusted_http_mutations(monkeypatch):
    import http.client
    import json
    import threading

    import volleyball_set_go.dashboard as dashboard
    import volleyball_set_go.video_pipeline as pipeline
    from volleyball_set_go.utils import TrackerConfig

    servers = []
    server_ready = threading.Event()
    real_server = dashboard.ThreadingHTTPServer

    class TestServer(real_server):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            servers.append(self)
            server_ready.set()

    monkeypatch.setattr(dashboard, "ThreadingHTTPServer", TestServer)
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **kwargs: 0)
    worker = threading.Thread(
        target=dashboard.run_dashboard,
        kwargs={
            "input_source": "0",
            "output_path": None,
            "config": TrackerConfig(),
            "use_ocr": False,
            "max_seconds": None,
            "port": 0,
            "frame_stride": 1,
            "score_ocr": False,
        },
        daemon=True,
    )
    worker.start()
    assert server_ready.wait(timeout=2)
    server = servers[0]
    authority = f"127.0.0.1:{server.server_port}"
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)

    def post(headers):
        connection.request("POST", "/api/point", body='{"team":"A"}', headers=headers)
        response = connection.getresponse()
        response.read()
        return response.status

    try:
        assert post({
            "Host": authority,
            "Origin": "http://evil.example",
            "Content-Type": "text/plain",
        }) == 403
        assert post({
            "Host": f"evil.example:{server.server_port}",
            "Origin": f"http://evil.example:{server.server_port}",
            "Content-Type": "application/json",
        }) == 403
        assert post({
            "Host": authority + "?",
            "Origin": f"http://{authority}",
            "Content-Type": "application/json",
        }) == 403
        assert post({
            "Host": f"[127.0.0.1]:{server.server_port}",
            "Origin": f"http://127.0.0.1:{server.server_port}",
            "Content-Type": "application/json",
        }) == 403
        assert post({
            "Host": authority,
            "Origin": f"http://{authority}",
            "Content-Type": "text/plain",
        }) == 415
        assert post({
            "Host": authority,
            "Origin": "null",
            "Content-Type": "application/json",
        }) == 403
        assert post({
            "Host": authority,
            "Content-Type": "application/json",
        }) == 403

        connection.request("GET", "/api/state", headers={
            "Host": authority,
            "Origin": "http://evil.example",
            "Sec-Fetch-Site": "cross-site",
        })
        response = connection.getresponse()
        response.read()
        assert response.status == 403

        connection.request("GET", "/api/state", headers={
            "Host": authority,
            "Sec-Fetch-Site": "",
        })
        response = connection.getresponse()
        response.read()
        assert response.status == 403

        for route in ("/api/preview/0", "/api/ball/0"):
            connection.request("GET", route, headers={"Host": authority})
            response = connection.getresponse()
            response.read()
            assert response.status == 403
            connection.request("GET", route, headers={
                "Host": authority,
                "X-Dashboard-Request": "1",
            })
            response = connection.getresponse()
            response.read()
            assert response.status == 404

        connection.request("GET", "/api/state", headers={
            "Host": authority,
            "Origin": "null",
        })
        response = connection.getresponse()
        response.read()
        assert response.status == 403

        localhost_authority = f"localhost:{server.server_port}"
        connection.request("GET", "/api/state", headers={
            "Host": localhost_authority,
            "Origin": f"http://{localhost_authority}",
            "Sec-Fetch-Site": "same-origin",
        })
        response = connection.getresponse()
        assert response.status == 200
        response.read()

        connection.request("GET", "/api/state", headers={"Host": authority})
        response = connection.getresponse()
        state = json.loads(response.read())
        assert response.status == 200
        assert state["score"] == {"A": 0, "B": 0}

        assert post({
            "Host": authority,
            "Origin": f"http://{authority}",
            "Content-Type": "application/json; charset=utf-8",
        }) == 200
    finally:
        connection.close()
        server.shutdown()
        worker.join(timeout=3)

    assert not worker.is_alive()
