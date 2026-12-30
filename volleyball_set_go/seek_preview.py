"""Read ahead at the playhead without disturbing sequential tracking or stats."""
from threading import Lock

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO

from .utils import KP_LEFT_WRIST, KP_RIGHT_WRIST, detect_court_info, filter_players_in_court


class SeekPreview:
    def __init__(self, path, config):
        self.path = str(path)
        self.config = config
        self.lock = Lock()
        self.model = self.cap = None
        self.position = 0
        self.tracks = []
        self.next_id = 1
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def close(self):
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.tracks = []

    def read(self, start):
        with self.lock:
            if self.model is None:
                self.model = YOLO(self.config.pose_model_path)
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.path)
            cap = self.cap
            if not cap.isOpened() or start >= cap.get(cv2.CAP_PROP_FRAME_COUNT):
                return []
            if start != self.position:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                    return []
                self.position = start
                self.tracks = []
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            stride = max(1, round(fps / 6))
            frames = []
            for offset in range(stride * 8):
                if not cap.grab():
                    break
                self.position += 1
                if offset % stride == 0:
                    ok, image = cap.retrieve()
                    if not ok:
                        break
                    players = self.detect(image)
                    if frames and players and players[0][0] is not None:
                        # Move each tracked box between samples instead of jumping.
                        targets = {box[0]:box for box in players}
                        for k in range(1, min(stride, len(frames) + 1)):
                            frames[-k] = [
                                [box[0], *[round(x+(y-x)*(1-k/stride))
                                 for x,y in zip(box[1:], targets[box[0]][1:])]]
                                if box[0] in targets else box for box in frames[-k]]
                frames.append(players)
            return frames

    def court_players(self, image, court_info=None):
        h, w = image.shape[:2]
        top = int(self.config.court_roi[1] * h)
        bottom_limit = int(self.config.court_roi[3] * h)
        result = self.model.predict(
            image[top:bottom_limit], imgsz=640, classes=[0], conf=.18,
            iou=.45, verbose=False, device=self.device,
        )[0]
        raw_players = []
        for x, y, right, bottom in result.boxes.xyxy.int().cpu().tolist():
            if bottom - y < h * .075:
                continue
            raw_players.append({"id": None, "bbox": (x, y + top, right, bottom + top), "keypoints": None})
        if self.config.filter_court and raw_players:
            raw_players = filter_players_in_court(
                raw_players,
                image.shape,
                court_bounds=court_info["bounds"] if court_info else None,
                roi=self.config.court_roi,
                court_info=court_info,
            )
        boxes = [[None, *map(int, p["bbox"])] for p in raw_players]
        if self.tracks and boxes:
            # Match each detection at most once. Gate large jumps and scale changes.
            cost = np.empty((len(self.tracks), len(boxes)))
            for i, (_,x,y,r,b) in enumerate(self.tracks):
                for j, (_,u,v,s,t) in enumerate(boxes):
                    cost[i,j] = (np.hypot(x+r-u-s, y+b-v-t)/2 + abs((b-y)-(t-v))*.4)/max(b-y,t-v)
            old, new = linear_sum_assignment(cost)
            for i,j in zip(old,new):
                if cost[i,j] < .8:
                    boxes[j][0] = self.tracks[i][0]
        for box in boxes:
            if box[0] is None:
                box[0] = f"P{self.next_id}"
                self.next_id += 1
        self.tracks = boxes
        return boxes

    def detect(self, image):
        court_info = detect_court_info(image)
        if court_info is not None:
            return self.court_players(image, court_info=court_info)
        self.tracks = []
        if self.config.filter_court:
            return []
        result = self.model.predict(
            image, imgsz=640, conf=min(0.2, self.config.conf_threshold),
            iou=self.config.iou_threshold, classes=[0], verbose=False,
            device=self.device,
        )[0]
        wrists = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        raw_players = []
        for index, coords in enumerate(result.boxes.xyxy.cpu().tolist()):
            raw_players.append({
                "id": index,
                "bbox": tuple(coords),
                "keypoints": wrists[index] if wrists is not None else None,
            })
        if self.config.filter_court and raw_players:
            raw_players = filter_players_in_court(
                raw_players, image.shape, court_bounds=None, roi=self.config.court_roi
            )
        players = []
        for p in raw_players:
            # No persistent track ID until the sequential pass reaches this frame.
            box = [None, *map(int, p["bbox"])]
            kps = p.get("keypoints")
            if kps is not None:
                for wrist in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                    x, y = map(int, kps[wrist])
                    if x > 0 and y > 0:
                        box.extend((x, y))
            players.append(box)
        return players
