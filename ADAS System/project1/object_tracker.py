"""
Object Tracker — Pinhole-model distance, tau-method TTC, IoU tracking.

Uses two proven ADAS techniques for accurate velocity/TTC:
  1. Pinhole distance: d = focal_length × real_height / pixel_height (YOLO-primary)
  2. Tau method: TTC = bbox_height / (d_bbox_height/dt)  (bbox expansion rate)
  3. EMA smoothing on distance to kill frame-to-frame noise
  4. Final TTC = min(distance-based, tau-based) for safety
"""

import time
from collections import deque
import numpy as np


# ─── Known real-world object heights (meters) ──────────────────────────────────
KNOWN_HEIGHTS = {
    'person': 1.7,
    'bicycle': 1.1,
    'car': 1.5,
    'motorcycle': 1.2,
    'bus': 3.0,
    'truck': 3.5,
    'traffic light': 0.6,
    'stop sign': 0.75,
    'fire hydrant': 0.5,
    'dog': 0.5,
    'cat': 0.3,
    'horse': 1.6,
    'cow': 1.4,
}

# Default focal length for a 512px-wide frame
DEFAULT_FOCAL_LENGTH = 500.0

# ─── TTC Warning Thresholds ────────────────────────────────────────────────────
TTC_CRASH_IMMINENT = 1.5   # seconds
TTC_CAUTION = 3.5          # seconds
TTC_SAFE = 999.0

# ─── Smoothing ─────────────────────────────────────────────────────────────────
DISTANCE_EMA_ALPHA = 0.4   # higher = more responsive, lower = smoother
VELOCITY_DEADZONE = 0.2    # m/s — below this, treat as stationary


class TrackedObject:
    """Per-object tracking state with pinhole distance and tau TTC."""

    def __init__(self, track_id, name, bbox, pinhole_dist, depth_dist):
        self.track_id = track_id
        self.name = name
        self.bbox = bbox
        self.frames_missing = 0

        # Choose primary distance: pinhole if available, else depth-model
        raw_dist = pinhole_dist if pinhole_dist is not None else depth_dist
        self.distance = raw_dist        # current smoothed distance
        self._smoothed_dist = raw_dist  # EMA-smoothed distance

        # History: deque of (frame_index, smoothed_distance, bbox_height)
        bbox_h = max(1, bbox[3] - bbox[1])
        # We will track frame counts instead of time
        self.history = deque(maxlen=5) # 5 frames = ~166ms at 30 fps
        self.history.append((0, raw_dist, bbox_h))

        # Computed outputs
        self.velocity = 0.0           # m/s (negative = approaching)
        self.status = 'stationary'
        self.ttc = TTC_SAFE
        self.ttc_tau = TTC_SAFE       # tau-method TTC
        self.ttc_dist = TTC_SAFE      # distance-based TTC
        self.warning = 'SAFE'

    def update(self, bbox, pinhole_dist, depth_dist, frame_index):
        """Update with new frame data, compute velocity + TTC."""
        self.bbox = bbox
        self.frames_missing = 0

        # Primary distance: pinhole for known objects, depth fallback
        raw_dist = pinhole_dist if pinhole_dist is not None else depth_dist

        # EMA smooth the distance
        self._smoothed_dist = (
            DISTANCE_EMA_ALPHA * raw_dist +
            (1 - DISTANCE_EMA_ALPHA) * self._smoothed_dist
        )
        self.distance = round(self._smoothed_dist, 1)

        bbox_h = max(1, bbox[3] - bbox[1])
        self.history.append((frame_index, self._smoothed_dist, bbox_h))

        self._compute_velocity_and_ttc()

    def _compute_velocity_and_ttc(self):
        """Compute velocity from smoothed pinhole distance, TTC from tau method (Assume 30 FPS)."""
        if len(self.history) < 5:
            # Need a full 5-frame buffer before asserting velocity
            self.velocity = 0.0
            self.status = 'stationary'
            self.ttc = TTC_SAFE
            self.ttc_tau = TTC_SAFE
            self.ttc_dist = TTC_SAFE
            self.warning = 'SAFE'
            return

        # ── Distance-based velocity ─────────────────────────────
        f_old, d_old, h_old = self.history[0]
        f_new, d_new, h_new = self.history[-1]
        
        frames_elapsed = f_new - f_old
        if frames_elapsed <= 0:
            return
            
        # Assume strictly 30 fps video
        dt = frames_elapsed / 30.0

        # Velocity from smoothed distance change
        self.velocity = (d_new - d_old) / dt

        # Classify with dead zone
        if self.velocity < -VELOCITY_DEADZONE:
            self.status = 'approaching'
        elif self.velocity > VELOCITY_DEADZONE:
            self.status = 'receding'
        else:
            self.status = 'stationary'

        # ── Distance-based TTC ──────────────────────────────────
        if self.status == 'approaching' and self.distance > 0:
            approach_speed = abs(self.velocity)
            if approach_speed > 0.05:
                self.ttc_dist = self.distance / approach_speed
            else:
                self.ttc_dist = TTC_SAFE
        else:
            self.ttc_dist = TTC_SAFE

        # ── Tau method TTC (bbox expansion rate) ────────────────
        # TTC_tau = h / (dh/dt)  where h = bbox pixel height
        dh = h_new - h_old
        if dh > 0 and h_new > 10:
            # dh/dt = expansion rate in pixels/second
            expansion_rate = dh / dt
            self.ttc_tau = h_new / expansion_rate
        else:
            self.ttc_tau = TTC_SAFE

        # ── Final TTC = most conservative (lowest) ──────────────
        self.ttc = min(self.ttc_dist, self.ttc_tau)
        # Clamp to reasonable range
        self.ttc = max(0.0, min(self.ttc, TTC_SAFE))

        # ── Warning classification ──────────────────────────────
        if self.ttc <= TTC_CRASH_IMMINENT:
            self.warning = 'CRASH IMMINENT'
        elif self.ttc <= TTC_CAUTION:
            self.warning = 'CAUTION'
        else:
            self.warning = 'SAFE'


def _iou(box_a, box_b):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class ObjectTracker:
    """
    IoU tracker with pinhole-model distance, tau-method TTC,
    and dynamic depth calibration.
    """

    def __init__(self, iou_threshold=0.3, max_missing_frames=10,
                 frame_width=512, focal_length=None):
        self.tracks = {}
        self.next_id = 1
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames

        # Camera parameters
        self.frame_width = frame_width
        self.focal_length = focal_length or DEFAULT_FOCAL_LENGTH

        # Dynamic depth scale factor (EMA'd from pinhole calibration)
        self.scale_factor = 10.0
        self._calibration_alpha = 0.15
        self._calibration_samples = 0

        # Global warning
        self.global_warning = 'SAFE'
        self.global_ttc = TTC_SAFE

    def update(self, detections, frame_index=0):
        """
        Match detections to tracks, compute velocity + TTC.

        Each detection dict must have: 'name', 'bbox', 'distance', 'raw_depth'
        Optionally: 'pinhole_distance' (computed by object_detector for known objects)

        Returns detections with added: 'track_id', 'velocity', 'status', 'ttc', 'warning'
        """
        # ── Dynamic calibration ──────────────────────────────────
        self._calibrate_from_detections(detections)

        # ── IoU matching ─────────────────────────────────────────
        used_tracks = set()
        used_dets = set()
        track_ids = list(self.tracks.keys())
        matches = []

        for di, det in enumerate(detections):
            for tid in track_ids:
                track = self.tracks[tid]
                if det['name'] != track.name:
                    continue
                score = _iou(det['bbox'], track.bbox)
                if score >= self.iou_threshold:
                    matches.append((score, di, tid))

        matches.sort(key=lambda x: x[0], reverse=True)

        for score, di, tid in matches:
            if di in used_dets or tid in used_tracks:
                continue
            det = detections[di]
            pinhole_d = det.get('pinhole_distance', None)
            depth_d = det.get('distance', 0)
            self.tracks[tid].update(det['bbox'], pinhole_d, depth_d, frame_index)
            track = self.tracks[tid]
            
            # Compute zone
            x1, _, x2, _ = det['bbox']
            center_x = (x1 + x2) / 2
            normalized_x = center_x / self.frame_width
            if normalized_x < 0.3:
                zone = "left"
            elif normalized_x < 0.7:
                zone = "center"
            else:
                zone = "right"

            det['track_id'] = tid
            det['velocity'] = float(round(track.velocity, 2))
            det['status'] = track.status
            det['ttc'] = float(round(track.ttc, 1))
            det['warning'] = track.warning
            det['distance'] = track.distance  # use smoothed distance
            det['zone'] = zone
            used_tracks.add(tid)
            used_dets.add(di)

        # ── New tracks ───────────────────────────────────────────
        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            pinhole_d = det.get('pinhole_distance', None)
            depth_d = det.get('distance', 0)
            
            new_track = TrackedObject(tid, det['name'], det['bbox'], pinhole_d, depth_d)
            # Re-initialize history with correct frame_index instead of default 0
            new_track.history.clear()
            bbox_h = max(1, det['bbox'][3] - det['bbox'][1])
            new_track.history.append((frame_index, new_track._smoothed_dist, bbox_h))
            self.tracks[tid] = new_track

            # Compute zone
            x1, _, x2, _ = det['bbox']
            center_x = (x1 + x2) / 2
            normalized_x = center_x / self.frame_width
            if normalized_x < 0.3:
                zone = "left"
            elif normalized_x < 0.7:
                zone = "center"
            else:
                zone = "right"

            det['track_id'] = tid
            det['velocity'] = 0.0
            det['status'] = 'stationary'
            det['ttc'] = float(TTC_SAFE)
            det['warning'] = 'SAFE'
            det['zone'] = zone

        # ── Age out stale tracks ─────────────────────────────────
        stale = []
        for tid, track in self.tracks.items():
            if tid not in used_tracks:
                track.frames_missing += 1
                if track.frames_missing > self.max_missing_frames:
                    stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        # ── Global warning ───────────────────────────────────────
        self.global_warning = 'SAFE'
        self.global_ttc = TTC_SAFE
        for track in self.tracks.values():
            if track.warning == 'CRASH IMMINENT':
                self.global_warning = 'CRASH IMMINENT'
                self.global_ttc = min(self.global_ttc, track.ttc)
            elif track.warning == 'CAUTION' and self.global_warning != 'CRASH IMMINENT':
                self.global_warning = 'CAUTION'
                self.global_ttc = min(self.global_ttc, track.ttc)

        return detections

    def _calibrate_from_detections(self, detections):
        """Use pinhole-model distance to calibrate depth scale factor."""
        calibration_estimates = []

        for det in detections:
            name = det['name']
            if name not in KNOWN_HEIGHTS:
                continue
            x1, y1, x2, y2 = det['bbox']
            pixel_height = y2 - y1
            if pixel_height < 15:
                continue
            raw_depth = det.get('raw_depth', None)
            if raw_depth is None or raw_depth < 0.01:
                continue

            real_height = KNOWN_HEIGHTS[name]
            pinhole_dist = (self.focal_length * real_height) / pixel_height
            pinhole_dist = max(0.5, min(50.0, pinhole_dist))

            inverted = 1.0 - raw_depth
            if inverted > 0.02:
                implied_scale = (pinhole_dist - 0.5) / inverted
                if 2.0 < implied_scale < 100.0:
                    calibration_estimates.append(implied_scale)

        if calibration_estimates:
            avg_scale = float(np.median(calibration_estimates))
            if self._calibration_samples == 0:
                self.scale_factor = avg_scale
            else:
                self.scale_factor = (
                    (1 - self._calibration_alpha) * self.scale_factor +
                    self._calibration_alpha * avg_scale
                )
            self._calibration_samples += 1

    def get_scale_factor(self):
        return float(round(self.scale_factor, 2))

    def get_global_warning(self):
        return self.global_warning, float(round(self.global_ttc, 1))

    def reset(self):
        self.tracks.clear()
        self.next_id = 1
        self.scale_factor = 10.0
        self._calibration_samples = 0
        self.global_warning = 'SAFE'
        self.global_ttc = TTC_SAFE
