"""Unit tests for broadcast scoreboard OCR parsing and consensus filtering."""
from volleyball_set_go.scoreboard_ocr import ScoreboardTracker, clean_team_name, parse_scoreboard_text


def test_clean_team_name_strips_rank_and_logo_noise():
    assert clean_team_name("2 Penn State <") == "Penn State"
    assert clean_team_name("OJNI ! Nebraska") == "Nebraska"
    assert clean_team_name("[N1Nebraska <") == "Nebraska"


def test_parse_scoreboard_text_extracts_teams_and_scores():
    items = [
        ("NCAA REGIONAL FINAL", 0.9, (30, 10, 195, 25)),
        ("2 Penn State", 0.95, (70, 35, 212, 55)),
        ("6", 0.99, (278, 35, 302, 55)),
        ("OJNI ! Nebraska", 0.72, (305, 35, 495, 55)),
        ("5", 0.99, (556, 35, 580, 55)),
        ("26-6", 0.9, (83, 60, 115, 75)),
    ]
    parsed = parse_scoreboard_text(items, crop_width=820)
    assert parsed is not None
    assert parsed["teams"] == ["Penn State", "Nebraska"]
    assert parsed["score"] == (6, 5)


def test_scoreboard_tracker_requires_consensus_and_rejects_glitches():
    tracker = ScoreboardTracker(confirm_count=2)
    # Single glitch read should not commit
    assert tracker.commit_observation((1, 0)) is None
    assert tracker.committed_score == (0, 0)

    # Confirming second read commits and reports Team A scored
    assert tracker.commit_observation((1, 0)) == "A"
    assert tracker.committed_score == (1, 0)

    # Wild jump glitch is rejected even if repeated
    assert tracker.commit_observation((25, 0)) is None
    assert tracker.commit_observation((25, 0)) is None
    assert tracker.committed_score == (1, 0)

    # Next valid point for Team B commits cleanly
    assert tracker.commit_observation((1, 1)) is None
    assert tracker.commit_observation((1, 1)) == "B"
    assert tracker.committed_score == (1, 1)


def test_scoreboard_tracker_blocks_logo_merge_jump_and_spurious_reset():
    tracker = ScoreboardTracker(confirm_count=2)
    assert tracker.commit_observation((0, 0)) is None
    assert tracker.commit_observation((0, 0)) is None
    # Simulated '0 + N logo' misread as (3, 0) twice must NOT commit (+3 jump needs 4 matches)
    assert tracker.commit_observation((3, 0)) is None
    assert tracker.commit_observation((3, 0)) is None
    assert tracker.committed_score == (0, 0)

    # Real +1 points commit cleanly
    assert tracker.commit_observation((1, 0)) is None
    assert tracker.commit_observation((1, 0)) == "A"
    assert tracker.commit_observation((1, 1)) is None
    assert tracker.commit_observation((1, 1)) == "B"
    assert tracker.committed_score == (1, 1)

    # Brief fade/glitch reading (0, 0) twice must NOT wipe out the committed score (1, 1)
    assert tracker.commit_observation((0, 0)) is None
    assert tracker.commit_observation((0, 0)) is None
    assert tracker.committed_score == (1, 1)


def test_team_cleanup_preserves_real_name_parts():
    assert clean_team_name("Nl1Nebraska") == "Nebraska"
    assert clean_team_name("Illinois") == "Illinois"
    assert clean_team_name("Nebraska Omaha") == "Nebraska Omaha"
    assert clean_team_name("LIU") == "LIU"


def test_mid_set_clip_requires_consensus_before_locking_and_handles_reset():
    tracker = ScoreboardTracker(confirm_count=2)
    for _ in range(3):
        assert tracker.commit_observation((12, 11)) is None
        assert not tracker.is_locked
    assert tracker.commit_observation((12, 11)) is None
    assert tracker.is_locked and tracker.committed_score == (12, 11)
    for _ in range(4):
        assert tracker.commit_observation((14, 11)) is None
    assert tracker.committed_score == (14, 11)
    for _ in range(3):
        tracker.commit_observation((0, 0))
        assert tracker.committed_score == (14, 11)
    tracker.commit_observation((0, 0))
    assert tracker.committed_score == (0, 0)


def test_scoreboard_does_not_treat_team_labels_as_a_score(monkeypatch):
    import numpy as np
    from unittest.mock import Mock

    tracker = ScoreboardTracker()
    reader = Mock()
    reader.readtext.return_value = [
        ([(20, 10), (90, 40)], "Falcons", .95),
        ([(310, 10), (400, 40)], "Wolves", .96),
    ]
    monkeypatch.setattr(tracker, "_get_reader", lambda: reader)
    monkeypatch.setattr(tracker, "_read_fixed_score_boxes", lambda *args: (None, None))
    assert tracker.read_frame(np.zeros((720, 1280, 3), dtype=np.uint8)) is None
    assert not tracker.is_locked
