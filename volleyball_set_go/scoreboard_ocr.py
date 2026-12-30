"""Read a horizontal broadcast scoreboard and filter noisy OCR observations."""
from __future__ import annotations

from collections import deque
import re
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np


# The reader supports two digits per score. This is an OCR limit, not a set rule.
_MAX_SCORE = 99


def clean_team_name(raw: str) -> str:
    """Remove ranking and logo artifacts without substituting known team names."""
    text = re.sub(r"^\s*(?:#?\d+\s+|\[\w{1,3}?1|[A-Za-z0-9]{1,6}\s+[!|]\s+)", "", raw)
    # A logo initial and a ranking sometimes merge into the following name.
    text = re.sub(r"^([A-Z])[Il|!]?\d(?=\1[a-z])", "", text)
    return " ".join(text.strip(" []|!<>:.,-").split())[:40]


def _extract_digit_in_crop(reader, crop: np.ndarray) -> Optional[int]:
    """Read a 1- or 2-digit neutral dark score from a tight score-box crop.

    Trims scoreboard border lines, wipes saturated logo/floor colors to white,
    tightly centers the dark digit ink, and uses EasyOCR's recognize() directly
    (bypasses CRAFT text-line detection, which drops isolated single digits).
    """
    if crop is None or crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    if ch > 18 and cw > 12:
        inner = crop[6 : ch - 6, 4 : cw - 4]
    else:
        inner = crop
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    # Remove strongly colored pixels (red/blue logos, arrows) by replacing with white
    gray[hsv[:, :, 1] > 55] = 255
    # Tightly isolate the dark score digit ink so border lines can't distort recognition
    ys, xs = np.where(gray < 130)
    if len(xs) < 12:
        return None
    x1, x2 = max(0, int(xs.min()) - 2), min(gray.shape[1], int(xs.max()) + 3)
    y1, y2 = max(0, int(ys.min()) - 2), min(gray.shape[0], int(ys.max()) + 3)
    digit = gray[y1:y2, x1:x2]
    if digit.size == 0:
        return None
    up = cv2.resize(digit, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(up, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=255)
    results = reader.recognize(padded, allowlist="0123456789", detail=1)
    best_val: Optional[int] = None
    best_conf = 0.0
    for _, text, conf in results:
        digits = text.strip()
        if digits.isdecimal() and 1 <= len(digits) <= 2:
            val = int(digits)
            if 0 <= val <= _MAX_SCORE and float(conf) >= max(0.30, best_conf):
                best_val = val
                best_conf = float(conf)
    return best_val


def parse_scoreboard_text(
    items: List[Tuple[str, float, Tuple[int, int, int, int]]],
    crop_width: int,
) -> Optional[Dict]:
    """Pure parser for OCR detections inside a horizontal bottom scorebug strip.

    Returns {'teams': [team_a, team_b], 'score': (a, b)} when two teams are found,
    or None if the frame doesn't contain a recognizable scoreboard.
    """
    candidates = []
    for text, conf, bbox in items:
        if not conf >= 0.35:
            continue
        lower = text.lower()
        # Ignore banner headers and record/best-of labels
        if any(skip in lower for skip in ("set:", "first to", "best of", "regional", "final", "tied", "win by")):
            continue
        if re.fullmatch(r"\d+-\d+", text.strip()):
            continue
        if sum(c.isalpha() for c in text) < 3:
            continue
        cleaned = clean_team_name(text)
        if len(cleaned) >= 3:
            candidates.append((bbox[0], cleaned, float(conf), bbox))

    if len(candidates) < 2:
        return None
    # Sort left-to-right; keep the two highest-confidence well-separated team labels
    candidates.sort(key=lambda item: -item[2])
    picked = []
    for item in candidates:
        if all(abs(item[0] - other[0]) > crop_width * 0.16 for other in picked):
            picked.append(item)
        if len(picked) == 2:
            break
    if len(picked) < 2:
        return None
    picked.sort(key=lambda item: item[0])

    # Search for numeric tokens positioned right of each team label
    digit_items = []
    for text, conf, bbox in items:
        stripped = text.strip()
        if stripped.isdecimal() and 1 <= len(stripped) <= 2 and conf >= 0.35:
            val = int(stripped)
            if 0 <= val <= _MAX_SCORE:
                if any(box[1] <= (bbox[1] + bbox[3]) / 2 <= box[3] for _, _, _, box in picked):
                    digit_items.append((bbox[0], val, float(conf)))

    _, left_name, _, left_box = picked[0]
    right_x1, right_name, _, right_box = picked[1]

    if left_name.casefold() == right_name.casefold():
        return None
    if left_box[3] < right_box[1] or right_box[3] < left_box[1]:
        return None
    score_a = None
    score_b = None
    for dx, val, _ in sorted(digit_items):
        if left_box[2] - 10 <= dx < right_x1 + 25 and score_a is None:
            score_a = val
        elif right_box[2] - 10 <= dx and score_b is None:
            score_b = val

    return {
        "teams": [left_name, right_name],
        "score": (score_a, score_b),
        "boxes": (left_box, right_box),
    }


class ScoreboardTracker:
    """Periodically reads the broadcast scoreboard and commits stable score updates."""

    def __init__(self, sample_interval_frames: int = 45, confirm_count: int = 2) -> None:
        self.sample_interval = max(1, int(sample_interval_frames))
        self.confirm_count = max(1, int(confirm_count))
        self._reader = None
        self._reader_failed = False
        self._last_sample_frame = -self.sample_interval
        self._recent_scores: Deque[Tuple[int, int]] = deque(maxlen=self.confirm_count + 3)
        self.committed_score: Tuple[int, int] = (0, 0)
        self.is_locked: bool = False
        self.detected_teams: Optional[List[str]] = None
        self._score_boxes: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
        self._crop_bounds: Optional[Tuple[int, int, int, int]] = None

    def _get_reader(self):
        if self._reader is not None:
            return self._reader
        if self._reader_failed:
            return None
        try:
            import easyocr
            import torch

            self._reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
            return self._reader
        except Exception as exc:
            print(f"Scoreboard OCR unavailable: {exc}")
            self._reader_failed = True
            return None

    def _read_fixed_score_boxes(
        self, reader, crop: np.ndarray, left_box: Tuple[int, int, int, int], right_box: Tuple[int, int, int, int]
    ) -> Tuple[Optional[int], Optional[int]]:
        ch, cw = crop.shape[:2]
        # These offsets are a fallback for the bundled 1280px broadcast layout.
        scale = cw / 820.0
        a_x1 = max(left_box[2] + 1, left_box[0] + round(196 * scale))
        a_x2 = min(left_box[0] + round(236 * scale), right_box[0] - 2, cw)
        if a_x2 - a_x1 < 18 * scale:
            a_x1, a_x2 = left_box[2] + 1, right_box[0] - 2
        b_x1 = right_box[2] + round(55 * scale)
        b_x2 = min(cw, b_x1 + round(50 * scale))

        # Stay strictly inside the horizontal score strip (avoid top/bottom border lines)
        y1 = max(0, min(left_box[1], right_box[1]) + 1)
        y2 = min(ch, max(left_box[3], right_box[3]) - 3)

        val_a = _extract_digit_in_crop(reader, crop[y1:y2, a_x1:a_x2])
        val_b = _extract_digit_in_crop(reader, crop[y1:y2, b_x1:b_x2])
        return val_a, val_b

    def read_frame(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Run OCR on one frame and return raw (score_a, score_b) if detected."""
        reader = self._get_reader()
        if reader is None or frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        cy1, cy2 = int(h * 0.80), int(h * 0.95)
        cx1, cx2 = int(w * 0.18), int(w * 0.82)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None

        # Fast path: reuse located team boxes once found and read only the two tiny digit boxes
        if self._score_boxes is not None:
            va, vb = self._read_fixed_score_boxes(reader, crop, *self._score_boxes)
            if va is not None and vb is not None:
                return (va, vb)

        # Full strip discovery
        raw = reader.readtext(crop)
        items = []
        for bbox, text, conf in raw:
            xs = [int(pt[0]) for pt in bbox]
            ys = [int(pt[1]) for pt in bbox]
            items.append((text, float(conf), (min(xs), min(ys), max(xs), max(ys))))

        parsed = parse_scoreboard_text(items, crop.shape[1])
        if parsed is None:
            return None
        self.detected_teams = parsed["teams"]
        self._score_boxes = parsed["boxes"]
        self._crop_bounds = (cx1, cy1, cx2, cy2)
        sa, sb = parsed["score"]
        if sa is None or sb is None:
            va, vb = self._read_fixed_score_boxes(reader, crop, *self._score_boxes)
            sa = sa if sa is not None else va
            sb = sb if sb is not None else vb
        if sa is not None and sb is not None:
            return (sa, sb)
        return None

    def commit_observation(self, observed: Tuple[int, int]) -> Optional[str]:
        """Update consensus buffer and return 'A' or 'B' if a score increased cleanly."""
        sa, sb = observed
        if not (0 <= sa <= _MAX_SCORE and 0 <= sb <= _MAX_SCORE):
            return None
        self._recent_scores.append(observed)
        matches = self._recent_scores.count(observed)
        if matches < self.confirm_count:
            return None

        prev_a, prev_b = self.committed_score
        delta = sa - prev_a + sb - prev_b
        reset = observed == (0, 0) and observed != self.committed_score
        if self.is_locked and not reset:
            if sa < prev_a or sb < prev_b or delta > 4:
                return None
        # A clip may start mid-set. Require extra evidence for a nontrivial
        # baseline, a missed sequence or a set reset. None identifies one rally.
        if (reset or delta > 1) and matches < max(4, self.confirm_count + 2):
            return None
        self.is_locked = True
        self.committed_score = observed
        self._recent_scores.clear()
        if delta == 1 and not reset:
            return "A" if sa > prev_a else "B"
        return None

    def update(self, frame_idx: int, frame: np.ndarray) -> Optional[str]:
        """Sample scoreboard periodically; return 'A' or 'B' if that team just scored."""
        if frame_idx - self._last_sample_frame < self.sample_interval:
            return None
        self._last_sample_frame = frame_idx
        observed = self.read_frame(frame)
        if observed is None:
            return None
        return self.commit_observation(observed)


class AsyncScoreboardTracker:
    """Keep EasyOCR initialization and recognition off the tracking thread."""

    def __init__(self, sample_interval_frames: int = 45, confirm_count: int = 2) -> None:
        import threading

        self._tracker = ScoreboardTracker(
            sample_interval_frames=sample_interval_frames,
            confirm_count=confirm_count,
        )
        self.sample_interval = self._tracker.sample_interval
        self._last_submit_frame = -self.sample_interval
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._latest_scored_team: Optional[str] = None
        self._result = (False, (0, 0), None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def snapshot(self):
        """Read the last completed observation atomically without waiting for inference."""
        with self._lock:
            return self._result

    @property
    def committed_score(self):
        return self.snapshot()[1]

    @property
    def is_locked(self):
        return self.snapshot()[0]

    @property
    def detected_teams(self):
        return self.snapshot()[2]

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.2)
            self._wake.clear()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            try:
                observed = self._tracker.read_frame(frame)
            except Exception as exc:
                print(f"Scoreboard OCR failed: {exc}")
                continue
            if observed is not None:
                scored = self._tracker.commit_observation(observed)
                with self._lock:
                    self._result = (self._tracker.is_locked, self._tracker.committed_score,
                                    self._tracker.detected_teams)
                    if scored is not None:
                        self._latest_scored_team = scored

    def update(self, frame_idx: int, frame: np.ndarray) -> Optional[str]:
        """Submit a frame copy periodically and immediately return any completed score event."""
        with self._lock:
            scored = self._latest_scored_team
            self._latest_scored_team = None
        if frame_idx - self._last_submit_frame >= self.sample_interval:
            self._last_submit_frame = frame_idx
            # Only copy if worker is idle (prevents piling up full-frame buffers)
            with self._lock:
                if self._pending_frame is None:
                    self._pending_frame = frame.copy()
                    self._wake.set()
        return scored

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)
