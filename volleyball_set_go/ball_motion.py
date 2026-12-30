"""Find a small moving volleyball across camera pans in broadcast footage."""
from threading import Lock
import cv2
import numpy as np


def align(source, target):
    # Use sparse background motion to compensate for the broadcast camera.
    points = cv2.goodFeaturesToTrack(target, 180, .02, 18)
    if points is None:
        return None
    moved, valid, error = cv2.calcOpticalFlowPyrLK(target, source, points, None,
                                                 winSize=(15, 15), maxLevel=3)
    good = (valid.ravel() > 0) & (error.ravel() < 25)
    if good.sum() < 12:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[good], moved[good])
    if matrix is None or inliers is None or inliers.sum() < 12:
        return None
    return cv2.warpAffine(source, matrix, target.shape[::-1],
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def candidates(prev, current, after):
    a, b = align(prev, current), align(after, current)
    if a is None or b is None:
        return []
    moving = cv2.min(cv2.absdiff(a, current), cv2.absdiff(b, current))
    density = cv2.blur(moving, (7, 7))
    maxima = (density == cv2.dilate(density, np.ones((15,15),np.uint8))) & (density > 32)
    y, x = np.where(maxima)
    result = []
    for i in np.argsort(density[y,x])[::-1][:40]:
        u,v = int(x[i]), int(y[i])
        if not (8 < u < current.shape[1]-8 and 8 < v < current.shape[0]*.81):
            continue
        patch = current[v-5:v+6,u-5:u+6]
        if patch.max() < 146:
            continue
        ring = moving[v-8:v+9,u-8:u+9]
        contrast = int(density[v,u]) - int(ring.mean())
        if contrast > 18 and not any(abs(u-x)<7 and abs(v-y)<7 for x,y,_ in result):
            result.append((u,v,contrast))
    return sorted(result,key=lambda p:-p[2])[:16]


def trajectory(samples):
    """Support peaks with nearby observations along a consistent flight path."""
    scores = [dict() for _ in samples]
    for i, group in enumerate(samples):
        for x, y, weight in group:
            for j in range(i+1, min(i+3, len(samples))):
                for u, v, strength in samples[j]:
                    dx, dy = (u-x)/(j-i), (v-y)/(j-i)
                    speed = np.hypot(dx, dy)
                    if not 3 <= speed <= 65:
                        continue
                    for k in range(j+1, min(i+5, len(samples))):
                        for a, b, last in samples[k]:
                            err = np.hypot((a-u)/(k-j)-dx, (b-v)/(k-j)-dy)
                            if err > 5:
                                continue
                            # Slow features at torso height are usually jerseys or heads.
                            score = (weight+strength+last)/3 + min(speed,35)*2 - err*2
                            if y > 210 and abs(dy) < 9 and abs(dx) < 13:
                                score -= 33
                            if max(y,v,b) > 350 or (max(y,v,b) > 305 and abs(dx) > 9):
                                continue
                            if max(y,v,b) > 260:
                                score -= 25
                            if min(y,v,b) > 238 and abs(dx) < 10 and abs(dy) < 11:
                                continue
                            if y < 210:
                                score += 12
                            for t, point in ((i,(x,y)),(j,(u,v)),(k,(a,b))):
                                scores[t][point] = max(scores[t].get(point,0), score)
    path = [None]*len(samples)
    previous = None
    for t, group in enumerate(scores):
        best = 61
        for (x,y), score in group.items():
            if previous is not None:
                step = t-previous
                distance = np.hypot(x-path[previous][0], y-path[previous][1])
                if step <= 3 and distance > 64*step:
                    score -= 9
                if step <= 3:
                    score += 10 if distance < 45*step else 0
            if score > best:
                best = score
                path[t] = [x,y]
        if path[t] is not None:
            previous = t
    # A point needs support along its own path, not just any nearby detection.
    def supported(i, point):
        if point is None:
            return False
        x, y = point
        return sum(1 for j in range(max(0, i-3), min(len(path), i+4))
                   if path[j] and np.hypot(path[j][0]-x, path[j][1]-y) <= 60*abs(j-i)) >= 3

    return [point if supported(i, point) else None for i, point in enumerate(path)]


def interpolate(path, stride):
    frames = [None]*(len(path)*stride)
    prev = None
    for i, point in enumerate(path):
        if point is None:
            continue
        frames[i*stride] = point
        if prev is not None and i-prev <= 3:
            a = path[prev]
            if np.hypot(point[0]-a[0], point[1]-a[1]) <= 65*(i-prev):
                for n in range(1, (i-prev)*stride):
                    alpha = n/((i-prev)*stride)
                    frames[prev*stride+n] = [round(p+(q-p)*alpha) for p,q in zip(a,point)]
        prev = i
    return frames


class BallMotion:
    def __init__(self, path):
        self.path = str(path)
        self.lock = Lock()
        self.cap = None
        # cache sampled (gray_frame, is_court) keyed by absolute frame index
        self._sample_cache = {}
        self._position = 0
        self._max_cache = 180

    def close(self):
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self._sample_cache.clear()

    def _get_sample(self, cap, index):
        cached = self._sample_cache.get(index)
        if cached is not None:
            return cached
        if index != self._position:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                return None
            self._position = index
        ok, frame = cap.read()
        if not ok:
            return None
        self._position += 1
        small = cv2.resize(frame, (960, 540))
        # Restrict motion estimates to wide shots with visible hardwood.
        floor = small[275:435:4, 100:860:4]
        mask = cv2.inRange(floor, (75, 140, 175), (205, 245, 255))
        sample = (
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
            cv2.countNonZero(mask) > mask.size * 0.20,
        )
        self._sample_cache[index] = sample
        if len(self._sample_cache) > self._max_cache:
            # evict oldest inserted entry
            oldest = next(iter(self._sample_cache))
            del self._sample_cache[oldest]
        return sample

    def read(self, start):
        with self.lock:
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.path)
            cap = self.cap
            if not cap.isOpened():
                return []
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if start >= count:
                return []
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            stride = max(1, round(fps / 15))
            length = min(count - start, 30 * stride)
            first = max(0, start - 4 * stride)
            end = min(count, start + length + 4 * stride)

            # collect only the strided frame indices, reusing cached overlaps
            sample_indices = list(range(first, end, stride))
            images = []
            court = []
            for index in sample_indices:
                # advance sequentially using grab() when possible to avoid seeking
                if index not in self._sample_cache and self._position <= index and index - self._position <= stride * 2:
                    while self._position < index:
                        if not cap.grab():
                            break
                        self._position += 1
                sample = self._get_sample(cap, index)
                if sample is None:
                    break
                images.append(sample[0])
                court.append(sample[1])

            if len(images) < 3:
                return [None] * length

            groups = (
                [[]]
                + [
                    candidates(*images[i - 1 : i + 2]) if court[i] else []
                    for i in range(1, len(images) - 1)
                ]
                + [[]]
            )
            frames = interpolate(trajectory(groups), stride)
            offset = start - first
            if offset >= len(frames):
                return [None] * length
            window = frames[offset : offset + length]
            if len(window) < length:
                window.extend([None] * (length - len(window)))
            return window
