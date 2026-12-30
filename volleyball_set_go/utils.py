# utility functions for geometry calculations, pose helpers, ocr scoreboard scraping,
# team color extraction, and opencv visualization.

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# coco pose keypoint indices (used by yolov8n-pose.pt)
KP_NOSE = 0
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

POSE_SKELETON = (
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
)

_ocr_reader = None


# configuration parameters for the volleyball tracking pipeline.
@dataclass
class TrackerConfig:
    pose_model_path: str = "yolov8n-pose.pt"   # tracks players + 17 body keypoints
    ball_model_path: str = "yolov8n.pt"        # replace with a fine-tuned volleyball .pt model
    conf_threshold: float = 0.25
    iou_threshold: float = 0.5
    tracker_config: str = "bytetrack.yaml"
    pose_imgsz: Optional[int] = None
    ball_class_id: int = 32                    # coco 32 = sports ball (0 if custom ball-only model)
    ball_imgsz: Optional[int] = None
    ball_max_jump_px: float = 180.0            # max allowed ball jump per 30fps-equiv frame
    ball_history_len: int = 30
    smooth_window: int = 5
    net_y_ratio: float = 0.45                  # approximate vertical position of the top of the net (0.0 - 1.0)
    sidebar_width: int = 320                   # width of the right-side analytics panel
    show_skeleton: bool = False                # render subtle pose limb lines on annotated frames
    show_net_line: bool = True                 # render approximate net height guide line
    court_roi: Tuple[float, float, float, float] = (0.06, 0.34, 0.94, 0.88)  # center band (x1, y1, x2, y2)
    filter_court: bool = True                  # restrict player tracking to center court / hardwood
    overlay_style: str = "ring"                # "ring" (NBA 2K floor circles) or "box"


# detect the indoor volleyball court mask, convex hull polygon, and bounding rectangle.
# supports tan/yellow hardwood, orange/terracotta Taraflex, and blue/teal Taraflex.
def detect_court_info(
    frame: np.ndarray, min_area_frac: float = 0.12
) -> Optional[Dict]:
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return None
    sw, sh = 320, 180
    small = cv2.resize(frame, (sw, sh))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Color heuristics used by the floor detector:
    # 0. Tan / yellow hardwood (NCAA, high school, European gyms)
    # 1. Orange / terracotta Taraflex (CEV, Olympic, FIVB inner court)
    # 2. Blue / cyan-teal Taraflex (FIVB/VNL courts)
    surface_masks = [
        cv2.inRange(hsv, (10, 45, 130), (30, 195, 255)),  # tan/yellow hardwood
        cv2.inRange(hsv, (4, 80, 120), (20, 255, 255)),   # orange Taraflex
        cv2.inRange(hsv, (85, 65, 100), (125, 255, 255)), # blue/teal Taraflex
    ]
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7))
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))

    candidates: List[Tuple[float, Dict]] = []
    for idx, raw_mask in enumerate(surface_masks):
        # Ignore the upper ceiling/crowd strip when looking for the floor surface
        raw_mask[: int(sh * 0.22), :] = 0
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        area_frac = cv2.contourArea(largest) / float(sw * sh)
        # Allow slightly smaller inner orange/wood courts inside large wide-angle arenas
        req_area = 0.07 if idx in (0, 1) else min_area_frac
        if area_frac < req_area:
            continue
        x, y, cw, ch = cv2.boundingRect(largest)
        cy = (y + ch / 2.0) / sh
        if cy < 0.35 or cw < sw * 0.35 or ch < sh * 0.14:
            continue

        # Build an eroded polygon contour so angled sidelines stay tight (no bench/apron bleed)
        hull_small = cv2.convexHull(largest)
        scale_arr = np.array([[[w / sw, h / sh]]], dtype=np.float32)
        hull_full = (hull_small.astype(np.float32) * scale_arr).astype(np.int32)

        # Build a clean single-contour raw surface mask (keeps holes for dark stands/benches/aprons!)
        contour_mask = np.zeros_like(mask)
        cv2.drawContours(contour_mask, [largest], -1, 255, -1)
        floor_mask = cv2.bitwise_and(mask, contour_mask)

        # Strongly prefer inner playing courts (wood/orange) so an orange court always beats a large outer apron
        priority = area_frac + (1.0 if idx in (0, 1) else 0.0)
        info = {
            "bounds": (
                int(x * w / sw),
                int(y * h / sh),
                int((x + cw) * w / sw),
                int((y + ch) * h / sh),
            ),
            "polygon": hull_full,
            "mask": floor_mask,
            "scale": (sw, sh),
            "frame_size": (w, h),
        }
        candidates.append((priority, info))

    if not candidates:
        return None
    _, best = max(candidates, key=lambda item: item[0])
    return best


# detect the indoor volleyball court bounding rectangle (x1, y1, x2, y2) or None.
def detect_court_bounds(
    frame: np.ndarray, min_area_frac: float = 0.12
) -> Optional[Tuple[int, int, int, int]]:
    info = detect_court_info(frame, min_area_frac=min_area_frac)
    return info["bounds"] if info is not None else None


# verify a player's feet lie strictly inside the angled court polygon AND directly on court-colored floor.
def is_foot_on_court_surface(
    foot_xy: Tuple[float, float],
    court_info: Dict,
    min_ratio: float = 0.35,
    inset_px: float = 4.0,
) -> bool:
    cx, fy = foot_xy
    polygon = court_info.get("polygon")
    if polygon is not None:
        if cv2.pointPolygonTest(polygon, (float(cx), float(fy)), True) < inset_px:
            return False

    raw_mask = court_info.get("mask")
    scale = court_info.get("scale")
    frame_size = court_info.get("frame_size")
    if raw_mask is not None and scale is not None and frame_size is not None:
        sw, sh = scale
        fw, fh = frame_size
        mx = int(round(cx * sw / max(fw, 1)))
        my = int(round(fy * sh / max(fh, 1)))
        rx = max(2, int(round(sw * 0.014)))
        # Sample right around/below shoes (handles jumping players still above the floor,
        # while rejecting coaches on dark benches, seated players, and refs on metal stands)
        y_lo = max(0, min(sh - 1, my - 1))
        y_hi = max(y_lo + 1, min(sh, my + 8))
        x_lo = max(0, min(sw - 1, mx - rx))
        x_hi = max(x_lo + 1, min(sw, mx + rx + 1))
        patch = raw_mask[y_lo:y_hi, x_lo:x_hi]
        if patch.size > 0 and (float(np.count_nonzero(patch)) / float(patch.size)) < min_ratio:
            return False
    return True


# estimate a player's floor contact point (center_x, foot_y) from bbox and ankle keypoints.
def get_player_foot_point(
    bbox: Tuple[float, float, float, float],
    keypoints: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    box_h = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2.0
    foot_y = y2 - box_h * 0.03

    if keypoints is not None and len(keypoints) > KP_RIGHT_ANKLE:
        ankles = []
        for idx in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE):
            ax, ay = float(keypoints[idx][0]), float(keypoints[idx][1])
            # only trust ankles that lie in the lower 22% of the bounding box
            if ax > 0 and ay > 0 and x1 <= ax <= x2 and y1 + box_h * 0.78 <= ay <= y2 + box_h * 0.05:
                ankles.append((ax, ay))
        if len(ankles) == 2:
            cx = (ankles[0][0] + ankles[1][0]) / 2.0
            foot_y = max(ankles[0][1], ankles[1][1])
        elif len(ankles) == 1:
            foot_y = ankles[0][1]
    return (cx, foot_y)


# keep only players standing inside the actual angled court polygon and on court-colored floor.
def filter_players_in_court(
    players: List[Dict],
    frame_shape: Tuple[int, ...],
    court_bounds: Optional[Tuple[int, int, int, int]] = None,
    roi: Tuple[float, float, float, float] = (0.06, 0.34, 0.94, 0.88),
    min_height_ratio: float = 0.075,
    court_info: Optional[Dict] = None,
) -> List[Dict]:
    h, w = frame_shape[:2]
    rx1, ry1, rx2, ry2 = roi[0] * w, roi[1] * h, roi[2] * w, roi[3] * h
    effective_bounds = court_info["bounds"] if court_info is not None else court_bounds

    kept: List[Dict] = []
    for p in players:
        x1, y1, x2, y2 = p["bbox"]
        box_h = y2 - y1
        cx, foot_y = get_player_foot_point(p["bbox"], p.get("keypoints"))

        if effective_bounds is not None:
            bx1, by1, bx2, by2 = effective_bounds
            pad_x = 0.02 * w
            pad_top = 0.005 * h
            pad_bot = 0.02 * h
            if box_h < h * min_height_ratio:
                continue
            if not (rx1 <= cx <= rx2 and ry1 <= foot_y <= ry2):
                continue
            if not (bx1 - pad_x <= cx <= bx2 + pad_x and by1 - pad_top <= foot_y <= by2 + pad_bot):
                continue
            if court_info is not None and not is_foot_on_court_surface((cx, foot_y), court_info):
                continue
            kept.append(p)
        else:
            # on non-court shots (crowd reactions, timeouts, replay close-ups), skip player rings
            # so fans in the stands never get tracked
            continue
    return kept


# calculate the (x, y) center point of a bounding box in (x1, y1, x2, y2) format.
def get_bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# compute euclidean distance between two 2d points.
def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


# lazily create and cache the easyocr reader.
def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        import torch

        _ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _ocr_reader


# scan the bottom and top strips of a frame to extract likely team names/abbreviations.
def extract_scoreboard_teams(frame: np.ndarray) -> List[Dict]:
    reader = _get_ocr_reader()
    h, w = frame.shape[:2]

    # check common scorebug zones (top 18% and bottom 18% of the screen)
    zones = [
        (0, int(h * 0.18)),
        (int(h * 0.82), h),
    ]

    from .scoreboard_ocr import parse_scoreboard_text

    for y_start, y_end in zones:
        items = []
        for bbox, text, conf in reader.readtext(frame[y_start:y_end]):
            xs, ys = zip(*bbox)
            box = (int(min(xs)), int(min(ys)) + y_start, int(max(xs)), int(max(ys)) + y_start)
            items.append((text, float(conf), box))
        parsed = parse_scoreboard_text(items, w)
        if parsed and None not in parsed["score"]:
            return [{"text": name, "bbox": box} for name, box in zip(parsed["teams"], parsed["boxes"])]
    return []


# crop a square logo region immediately to the left of a detected team name box.
def crop_logo_beside_text(frame: np.ndarray, text_bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = text_bbox
    box_h = max(y2 - y1, 20)
    logo_x2 = max(x1 - 4, 0)
    logo_x1 = max(logo_x2 - int(box_h * 1.4), 0)
    return frame[max(y1 - 4, 0):min(y2 + 4, frame.shape[0]), logo_x1:logo_x2]


# extract the dominant bgr color from a cropped logo or scorebug region.
def extract_dominant_color(
    crop: np.ndarray,
    k: int = 3,
    default_color: Tuple[int, int, int] = (0, 215, 255),
) -> Tuple[int, int, int]:
    if crop is None or crop.size == 0:
        return default_color

    # reshape pixels to (num_pixels, 3) float32 for cv2.kmeans
    pixels = crop.reshape((-1, 3)).astype(np.float32)

    # drop near-black, near-white, and very desaturated gray background pixels
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape((-1, 3))
    sat = hsv[:, 1]
    val = hsv[:, 2]
    mask = (sat > 45) & (val > 40) & (val < 245)
    filtered = pixels[mask]

    # fall back to all pixels if the logo is mostly white/black/gray
    sample = filtered if len(filtered) >= k * 5 else pixels
    if len(sample) < k:
        return default_color

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    # pick the cluster with the most pixels
    counts = np.bincount(labels.flatten())
    dominant = centers[int(np.argmax(counts))]
    return (int(dominant[0]), int(dominant[1]), int(dominant[2]))


# draw a compact filled pill behind text for readability on busy court backgrounds.
def _draw_label_pill(
    image: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    font_scale: float,
    text_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
    thickness: int = 1,
    pad_x: int = 6,
    pad_y: int = 4,
    alpha: float = 0.72,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    h, w = image.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - th - pad_y)
    x2 = min(w, x + tw + pad_x)
    y2 = min(h, y + baseline + pad_y)
    if x2 > x1 and y2 > y1:
        roi = image[y1:y2, x1:x2]
        overlay = np.full_like(roi, bg_color)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
    cv2.putText(
        image,
        text,
        (max(pad_x, min(x, w - tw - pad_x)), max(th + pad_y, min(y, h - baseline - pad_y))),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


# draw an NBA 2K-style perspective ring underneath a player's feet.
def draw_player_ring(
    image: np.ndarray,
    player: Dict,
    color: Tuple[int, int, int],
    scale: float = 1.0,
) -> None:
    x1, y1, x2, y2 = player["bbox"]
    box_w = max(x2 - x1, 1.0)
    foot = player.get("foot")
    if foot is not None:
        cx, cy = float(foot[0]), float(foot[1])
    else:
        cx, cy = get_player_foot_point(player["bbox"], player.get("keypoints"))

    center = (int(round(cx)), int(round(cy)))
    rx = int(max(18 * scale, min(64 * scale, box_w * 0.44)))
    ry = int(max(6 * scale, round(rx * 0.34)))
    axes = (rx, ry)

    h, w = image.shape[:2]
    # work on a tight ROI for fast translucent floor blending
    pad = max(14, int(18 * scale))
    ox1 = max(0, center[0] - rx - pad)
    oy1 = max(0, center[1] - ry - pad)
    ox2 = min(w, center[0] + rx + pad)
    oy2 = min(h, center[1] + ry + pad)
    if ox2 > ox1 and oy2 > oy1:
        local_center = (center[0] - ox1, center[1] - oy1)
        roi = image[oy1:oy2, ox1:ox2]

        # 1. subtle dark shadow fill inside the ring
        shadow = roi.copy()
        cv2.ellipse(shadow, local_center, axes, 0, 0, 360, (12, 14, 18), -1, cv2.LINE_AA)
        cv2.addWeighted(shadow, 0.28, roi, 0.72, 0, dst=roi)

        # 2. soft outer team-colored glow
        glow = roi.copy()
        cv2.ellipse(
            glow,
            local_center,
            (rx + max(2, round(3 * scale)), ry + max(1, round(2 * scale))),
            0,
            0,
            360,
            color,
            max(3, round(5 * scale)),
            cv2.LINE_AA,
        )
        cv2.addWeighted(glow, 0.36, roi, 0.64, 0, dst=roi)

    # 3. crisp main ring + bright inner highlight
    cv2.ellipse(image, center, axes, 0, 0, 360, color, max(2, round(2.5 * scale)), cv2.LINE_AA)
    inner_axes = (max(8, int(rx * 0.78)), max(3, int(ry * 0.76)))
    bright = tuple(min(255, int(c * 0.55 + 255 * 0.45)) for c in color)
    cv2.ellipse(image, center, inner_axes, 0, 15, 165, bright, max(1, round(1.3 * scale)), cv2.LINE_AA)

    # 4. compact 2K-style front chevron indicator at the bottom edge of the ring
    tip_y = center[1] + ry + max(5, round(6 * scale))
    half_c = max(4, round(5 * scale))
    chevron = np.array(
        [
            [center[0], tip_y],
            [center[0] - half_c, center[1] + ry + max(1, round(1 * scale))],
            [center[0] + half_c, center[1] + ry + max(1, round(1 * scale))],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, chevron, color, cv2.LINE_AA)

    # 5. clean compact ID badge below the chevron
    track_id = player["id"]
    if track_id is not None:
        label = f"#{track_id}"
        font_scale = 0.44 * scale
        thickness = max(1, round(1.2 * scale))
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        _draw_label_pill(
            image,
            label,
            (center[0] - tw // 2, tip_y + max(13, round(15 * scale))),
            font_scale=font_scale,
            text_color=bright,
            bg_color=(16, 18, 22),
            thickness=thickness,
            pad_x=5,
            pad_y=3,
            alpha=0.78,
        )


# draw player indicators (NBA 2K floor rings or classic boxes), wrist keypoints, net line, ball trail, and latest event.
def draw_detections(
    frame: np.ndarray,
    players: List[Dict],
    ball_pos: Optional[Tuple[float, float]],
    ball_trail: List[Tuple[float, float]],
    net_y: Optional[int] = None,
    last_event: Optional[str] = None,
    show_skeleton: bool = False,
    style: str = "ring",
) -> np.ndarray:
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    scale = max(0.6, min(2.0, h / 720.0))
    line_w = max(1, round(2 * scale))

    # draw approximate net line for visual verification
    if net_y is not None:
        cv2.line(annotated, (0, net_y), (w, net_y), (220, 220, 60), max(1, round(scale)), cv2.LINE_AA)

    mid_x = w / 2.0
    for p in players:
        x1, y1, x2, y2 = map(int, p["bbox"])
        track_id = p["id"]
        cx = (x1 + x2) / 2.0
        # gold (BGR) for left side, sky blue (BGR) for right side
        team_color = (75, 200, 255) if cx < mid_x else (255, 190, 75)

        if style == "box":
            cv2.rectangle(annotated, (x1, y1), (x2, y2), team_color, line_w)
            _draw_label_pill(
                annotated,
                f"#{track_id}",
                (x1 + 4, max(y1 - 6, int(18 * scale))),
                font_scale=0.52 * scale,
                text_color=team_color,
                bg_color=(14, 20, 24),
                thickness=max(1, round(1.5 * scale)),
            )
        else:
            draw_player_ring(annotated, p, color=team_color, scale=scale)

        # draw pose skeleton & wrist keypoints if present
        kps = p.get("keypoints")
        if kps is not None:
            if show_skeleton:
                for a_idx, b_idx in POSE_SKELETON:
                    if a_idx < len(kps) and b_idx < len(kps):
                        ax, ay = int(kps[a_idx][0]), int(kps[a_idx][1])
                        bx, by = int(kps[b_idx][0]), int(kps[b_idx][1])
                        if ax > 0 and ay > 0 and bx > 0 and by > 0:
                            cv2.line(
                                annotated,
                                (ax, ay),
                                (bx, by),
                                (165, 225, 255),
                                max(1, round(1.3 * scale)),
                                cv2.LINE_AA,
                            )
            for idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                if idx < len(kps):
                    wx, wy = int(kps[idx][0]), int(kps[idx][1])
                    if wx > 0 and wy > 0:
                        cv2.circle(annotated, (wx, wy), max(2, round(3.5 * scale)), (255, 70, 230), -1, cv2.LINE_AA)

    # draw smoothed fading ball trail
    if len(ball_trail) >= 2:
        total = len(ball_trail) - 1
        for i in range(total):
            p1 = (int(ball_trail[i][0]), int(ball_trail[i][1]))
            p2 = (int(ball_trail[i + 1][0]), int(ball_trail[i + 1][1]))
            frac = (i + 1) / total
            color = (0, int(130 + 95 * frac), 255)
            cv2.line(annotated, p1, p2, color, max(1, round((1.5 + 2.5 * frac) * scale)), cv2.LINE_AA)

    # draw current ball center
    if ball_pos is not None:
        bx, by = int(ball_pos[0]), int(ball_pos[1])
        cv2.circle(annotated, (bx, by), max(5, round(7 * scale)), (0, 185, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, (bx, by), max(7, round(9 * scale)), (255, 255, 255), max(1, round(2 * scale)), cv2.LINE_AA)

    # draw latest detected event label in the top-right corner with pill background
    if last_event:
        event_text = f"EVENT: {last_event.upper()}"
        font_scale = 0.68 * scale
        thickness = max(1, round(2 * scale))
        (tw, _), _ = cv2.getTextSize(event_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = max(16, w - tw - 24)
        ty = int(42 * scale)
        _draw_label_pill(
            annotated,
            event_text,
            (tx, ty),
            font_scale=font_scale,
            text_color=(80, 225, 255),
            bg_color=(16, 20, 28),
            thickness=thickness,
            pad_x=10,
            pad_y=7,
            alpha=0.80,
        )

    return annotated


# overlay a compact live ball-speed badge in the top-left corner.
def draw_speed_badge(image: np.ndarray, speed_kmh: float, max_speed_kmh: float = 0.0) -> None:
    if speed_kmh < 15.0:
        return
    h, _ = image.shape[:2]
    scale = max(0.6, min(2.0, h / 720.0))
    mph = speed_kmh * 0.621371
    label = f"EST. BALL: {speed_kmh:.0f} km/h ({mph:.0f} mph)"
    if max_speed_kmh >= 20.0:
        label += f"  |  PEAK {max_speed_kmh:.0f}"
    _draw_label_pill(
        image,
        label,
        (int(18 * scale), int(38 * scale)),
        font_scale=0.55 * scale,
        text_color=(95, 225, 255),
        bg_color=(16, 20, 28),
        thickness=max(1, round(1.5 * scale)),
        pad_x=10,
        pad_y=6,
        alpha=0.78,
    )


# draw an expanding floor-impact ripple + POINT badge when the ball hits the floor and scores.
def draw_floor_point_marker(
    image: np.ndarray,
    pos: Tuple[float, float],
    team: str,
    progress: float,
) -> None:
    h, _ = image.shape[:2]
    scale = max(0.6, min(2.0, h / 720.0))
    color = (75, 200, 255) if team == "A" else (255, 190, 75)
    cx, cy = int(round(pos[0])), int(round(pos[1]))
    rx = int((22 + 52 * progress) * scale)
    ry = max(7, int(rx * 0.34))
    alpha = max(0.15, 1.0 - progress * 0.8)
    overlay = image.copy()
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, color, max(2, round(4 * scale)), cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, dst=image)
    _draw_label_pill(
        image,
        f"EST. POINT {team}",
        (max(12, cx - int(58 * scale)), max(28, cy - int(22 * scale))),
        font_scale=0.56 * scale,
        text_color=color,
        bg_color=(14, 18, 24),
        thickness=max(1, round(1.8 * scale)),
        pad_x=8,
        pad_y=5,
        alpha=0.86,
    )


# attach a dedicated analytics sidebar with team names, live score, and per-team stats.
def attach_stats_sidebar(
    frame: np.ndarray,
    stats_dict: Dict[str, str],
    sidebar_width: int = 320,
    teams: Optional[List[str]] = None,
    team_colors: Optional[List[Tuple[int, int, int]]] = None,
    footer_text: Optional[str] = None,
    score: Optional[Tuple[int, int]] = None,
    team_stats: Optional[Dict[str, Dict[str, int]]] = None,
    score_source: str = "unavailable",
) -> np.ndarray:
    h, _ = frame.shape[:2]
    # create a dark slate sidebar panel matching the video height
    sidebar = np.full((h, sidebar_width, 3), (26, 22, 18), dtype=np.uint8)
    # subtle left border accent
    cv2.line(sidebar, (0, 0), (0, h), (58, 50, 42), 2)

    y = 36
    cv2.putText(
        sidebar,
        {"floor": "EST. FLOOR SCORE", "ocr": "SCOREBOARD OCR"}.get(score_source, "MATCH ESTIMATES"),
        (22, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (90, 205, 250),
        2,
        cv2.LINE_AA,
    )
    y += 11
    cv2.line(sidebar, (22, y), (sidebar_width - 22, y), (62, 54, 46), 1)
    y += 24

    t_names = teams[:2] if teams and len(teams) >= 2 else ["Team A", "Team B"]
    colors = [
        (75, 200, 255),   # gold (BGR) for Team A
        (255, 190, 75),   # sky blue (BGR) for Team B
    ]
    if team_colors:
        for i in range(min(2, len(team_colors))):
            colors[i] = team_colors[i]

    # Live scoreboard header box
    if score is not None:
        cv2.rectangle(sidebar, (18, y - 14), (sidebar_width - 18, y + 48), (38, 32, 26), -1)
        for i, name in enumerate(t_names):
            lbl = name.strip()
            if len(lbl) > 13:
                lbl = lbl[:12] + "."
            row_y = y + 8 + i * 28
            cv2.rectangle(sidebar, (26, row_y - 12), (34, row_y + 2), colors[i], -1)
            cv2.putText(
                sidebar,
                lbl,
                (44, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (242, 240, 236),
                1,
                cv2.LINE_AA,
            )
            sc = str(score[i])
            (tw, _), _ = cv2.getTextSize(sc, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            cv2.putText(
                sidebar,
                sc,
                (sidebar_width - 30 - tw, row_y + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                colors[i],
                2,
                cv2.LINE_AA,
            )
        y += 62
    elif teams:
        for i, name in enumerate(t_names):
            label = name.strip()
            if len(label) > 22:
                label = label[:21] + "..."
            cv2.rectangle(sidebar, (22, y - 14), (36, y + 1), colors[i], -1)
            cv2.putText(
                sidebar,
                label,
                (46, y - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 238, 234),
                1,
                cv2.LINE_AA,
            )
            y += 26
        y += 6

    # Side-by-side per-team stat breakdown (reflects each team's live counts & score)
    if team_stats is not None:
        a = team_stats.get("A", {})
        b = team_stats.get("B", {})
        col_a_x = sidebar_width - 108
        col_b_x = sidebar_width - 50
        cv2.putText(sidebar, "SIDE EST.", (22, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 160, 150), 1, cv2.LINE_AA)
        cv2.putText(sidebar, "LEFT", (col_a_x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, colors[0], 1, cv2.LINE_AA)
        cv2.putText(sidebar, "RIGHT", (col_b_x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, colors[1], 1, cv2.LINE_AA)
        y += 18
        cv2.line(sidebar, (22, y), (sidebar_width - 22, y), (62, 54, 46), 1)
        y += 22
        rows = [
            ("ATTACKS", a.get("attacks", 0), b.get("attacks", 0)),
            ("SETS", a.get("sets", 0), b.get("sets", 0)),
            ("DIGS / PASS", a.get("digs", 0), b.get("digs", 0)),
            ("BLOCKS", a.get("blocks", 0), b.get("blocks", 0)),
            ("SERVES", a.get("serves", 0), b.get("serves", 0)),
        ]
        for label, va, vb in rows:
            cv2.putText(sidebar, label, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 185, 178), 1, cv2.LINE_AA)
            cv2.putText(sidebar, str(va), (col_a_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, colors[0], 2, cv2.LINE_AA)
            cv2.putText(sidebar, str(vb), (col_b_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, colors[1], 2, cv2.LINE_AA)
            y += 30
        y += 8
        cv2.line(sidebar, (22, y), (sidebar_width - 22, y), (62, 54, 46), 1)
        y += 26

    # Match summary cards
    remaining = h - y - 40
    row_step = min(56, max(38, remaining // max(1, len(stats_dict))))
    for label, value in stats_dict.items():
        if y + row_step - 20 > h - 28:
            break
        cv2.rectangle(
            sidebar,
            (18, y - 14),
            (sidebar_width - 18, y + row_step - 22),
            (36, 30, 24),
            -1,
        )
        cv2.putText(
            sidebar,
            label.upper(),
            (28, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (182, 174, 162),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sidebar,
            value,
            (28, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (250, 248, 244),
            2,
            cv2.LINE_AA,
        )
        y += row_step

    if footer_text:
        cv2.putText(
            sidebar,
            footer_text,
            (22, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 144, 134),
            1,
            cv2.LINE_AA,
        )

    # place the video on the left and the sidebar on the right
    return np.hstack((frame, sidebar))
