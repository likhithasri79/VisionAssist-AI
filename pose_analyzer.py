"""
Human pose detection and action recognition
"""

import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Optional, Tuple
import time
from collections import deque


class PoseAnalyzer:
    """Pose detection and action recognition."""

    # Keypoint indices (COCO pose format - 17 keypoints)
    KEYPOINT_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]

    def __init__(
        self,
        model_path: str = 'yolo11n-pose.pt',
        confidence: float = 0.3,
        visibility_threshold: float = 0.2,
        motion_threshold_px: float = 8.0,
        min_bbox_height_px: float = 80.0
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence

        # lightweight tracking for temporal smoothing
        self._next_track_id = 1
        self._tracks: Dict[int, Dict] = {}  # id -> {center:(x,y), last_seen:ts, action_hist, center_hist}
        self._history_len = 7
        self._track_max_age_s = 1.0
        self._track_match_px = 80.0

        # Action parameters
        self.VIS_THRESH = float(visibility_threshold)
        self.MOTION_THRESH_PX = float(motion_threshold_px)
        self.MIN_BBOX_HEIGHT_PX = float(min_bbox_height_px)

    def detect_poses(self, frame: np.ndarray) -> List[Dict]:
        results = self.model(frame, conf=self.confidence, iou=0.5, verbose=False)
        poses = []

        for result in results:
            if result.keypoints is None or len(result.boxes) == 0:
                continue

            boxes = result.boxes
            keypoints = result.keypoints

            try:
                # keypoints.data -> [N, 17, 3]
                if hasattr(keypoints, "data"):
                    keypoints_data = keypoints.data.cpu().numpy()
                else:
                    keypoints_data = keypoints.cpu().numpy()

                for i in range(len(boxes)):
                    box = boxes[i]
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    bbox_h = float(bbox[3] - bbox[1])

                    # Tiny far-away detections are unstable for action recognition.
                    if bbox_h < self.MIN_BBOX_HEIGHT_PX:
                        continue

                    center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

                    if len(keypoints_data.shape) == 3:
                        kpts = keypoints_data[i]
                    else:
                        kpts = keypoints_data

                    if len(kpts.shape) == 1:
                        kpts = kpts.reshape(-1, 3)
                    if kpts.shape[0] < 17:
                        padding = np.zeros((17 - kpts.shape[0], 3))
                        kpts = np.vstack([kpts, padding])

                    track_id = self._assign_track_id(center)

                    raw_action = self._recognize_action(
                        keypoints=kpts,
                        frame_shape=frame.shape,
                        bbox=bbox,
                        track_id=track_id
                    )
                    action = self._smooth_action(track_id, raw_action)

                    pose = {
                        "bbox": bbox,
                        "keypoints": kpts,
                        "confidence": conf,
                        "action": action,
                        "raw_action": raw_action,
                        "track_id": track_id,
                        "timestamp": time.time()
                    }
                    poses.append(pose)

            except Exception as e:
                print(f"Error processing pose: {e}")
                continue

        return poses

    def _assign_track_id(self, center: Tuple[float, float]) -> int:
        now = time.time()

        # prune old tracks
        old_ids = [tid for tid, t in self._tracks.items()
                   if now - t["last_seen"] > self._track_max_age_s]
        for tid in old_ids:
            del self._tracks[tid]

        best_id = None
        best_dist = float("inf")
        cx, cy = center

        for tid, t in self._tracks.items():
            tx, ty = t["center"]
            dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is not None and best_dist <= self._track_match_px:
            self._tracks[best_id]["center"] = center
            self._tracks[best_id]["last_seen"] = now
            self._tracks[best_id]["center_hist"].append(center)
            return best_id

        tid = self._next_track_id
        self._next_track_id += 1
        self._tracks[tid] = {
            "center": center,
            "last_seen": now,
            "action_hist": deque(maxlen=self._history_len),
            "center_hist": deque(maxlen=self._history_len),
        }
        self._tracks[tid]["center_hist"].append(center)
        return tid

    def _smooth_action(self, track_id: int, action: str) -> str:
        track = self._tracks.get(track_id)
        if not track:
            return action

        hist: deque = track["action_hist"]
        # Avoid poisoning temporal history with uncertain labels.
        if action != "unknown":
            hist.append(action)
        elif track.get("last_action"):
            return track["last_action"]

        counts: Dict[str, int] = {}
        for a in hist:
            counts[a] = counts.get(a, 0) + 1

        if not counts:
            return action

        # prefer non-unknown in ties
        ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0] != "unknown"), reverse=True)
        best = ordered[0][0] if ordered else action

        # âœ… remember last stable action
        track["last_action"] = best
        return best

    def _center_motion(self, track_id: int) -> float:
        """Return average pixel motion magnitude over recent frames."""
        track = self._tracks.get(track_id)
        if not track:
            return 0.0
        pts = list(track["center_hist"])
        if len(pts) < 2:
            return 0.0
        motions = []
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            motions.append(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        return float(np.mean(motions)) if motions else 0.0

    def _recognize_action(self, keypoints: np.ndarray, frame_shape: tuple,
                          bbox: np.ndarray, track_id: int) -> str:
        """
        Robust action recognition.
        Works even when knees/ankles are weak (common in webcams).
        """

        # indices
        left_shoulder_idx = 5
        right_shoulder_idx = 6
        left_hip_idx = 11
        right_hip_idx = 12
        left_knee_idx = 13
        right_knee_idx = 14
        left_ankle_idx = 15
        right_ankle_idx = 16
        left_elbow_idx = 7
        right_elbow_idx = 8
        left_wrist_idx = 9
        right_wrist_idx = 10

        x1, y1, x2, y2 = bbox
        bbox_w = max(1.0, float(x2 - x1))
        bbox_h = max(1.0, float(y2 - y1))

        def get_kpt(idx):
            kpt = keypoints[idx]
            if float(kpt[2]) >= self.VIS_THRESH:
                return float(kpt[0]), float(kpt[1]), float(kpt[2])
            return None

        def get_y(idx):
            v = get_kpt(idx)
            return None if v is None else v[1]

        def get_xy(idx):
            v = get_kpt(idx)
            if v is None:
                return None
            return np.array([v[0], v[1]], dtype=np.float32)

        def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
            if a is None or b is None or c is None:
                return None
            ba = a - b
            bc = c - b
            nba = np.linalg.norm(ba)
            nbc = np.linalg.norm(bc)
            if nba < 1e-6 or nbc < 1e-6:
                return None
            cosang = float(np.clip(np.dot(ba, bc) / (nba * nbc), -1.0, 1.0))
            return float(np.degrees(np.arccos(cosang)))

        # shoulders/hips (reliable)
        ls_y = get_y(left_shoulder_idx)
        rs_y = get_y(right_shoulder_idx)
        lh_y = get_y(left_hip_idx)
        rh_y = get_y(right_hip_idx)

        # If no core body points -> unknown
        if (ls_y is None and rs_y is None) or (lh_y is None and rh_y is None):
            return "unknown"

        shoulder_y = np.mean([y for y in [ls_y, rs_y] if y is not None])
        hip_y = np.mean([y for y in [lh_y, rh_y] if y is not None])

        # 1) raising hand (either side above its shoulder)
        lw_y = get_y(left_wrist_idx)
        rw_y = get_y(right_wrist_idx)
        le_y = get_y(left_elbow_idx)
        re_y = get_y(right_elbow_idx)

        left_raised = (
            lw_y is not None
            and ls_y is not None
            and lw_y < ls_y - 0.08 * bbox_h
            and (le_y is None or le_y < ls_y + 0.10 * bbox_h)
        )
        right_raised = (
            rw_y is not None
            and rs_y is not None
            and rw_y < rs_y - 0.08 * bbox_h
            and (re_y is None or re_y < rs_y + 0.10 * bbox_h)
        )

        if left_raised or right_raised:
            return "raising_hand"

        # 2) falling/lying using torso compression + person horizontality
        torso = abs(hip_y - shoulder_y)

        if torso < 0.12 * bbox_h:
            return "falling"

        if bbox_w > 1.30 * bbox_h and torso < 0.22 * bbox_h:
            return "lying"

        # 3) sitting detection using torso ratio + knee proximity when available
        lk_y = get_y(left_knee_idx)
        rk_y = get_y(right_knee_idx)
        knees = [y for y in [lk_y, rk_y] if y is not None]
        knee_y = float(np.mean(knees)) if knees else None

        if torso < 0.28 * bbox_h:
            return "sitting"
        if knee_y is not None and (knee_y - hip_y) < 0.22 * bbox_h:
            return "sitting"

        # 4) knee-angle based refinement (only if legs exist)
        lhip = get_xy(left_hip_idx)
        rhip = get_xy(right_hip_idx)
        lknee = get_xy(left_knee_idx)
        rknee = get_xy(right_knee_idx)
        lank = get_xy(left_ankle_idx)
        rank = get_xy(right_ankle_idx)

        left_knee_angle = angle_deg(lhip, lknee, lank)
        right_knee_angle = angle_deg(rhip, rknee, rank)
        knee_angles = [a for a in [left_knee_angle, right_knee_angle] if a is not None]
        knee_angle = float(np.mean(knee_angles)) if knee_angles else None

        if knee_angle is not None:
            if knee_angle < 145.0:
                return "sitting"
            if knee_angle > 165.0:
                # might be standing or walking -> decide via motion
                motion = self._center_motion(track_id)
                motion_ratio = motion / bbox_h
                if motion >= self.MOTION_THRESH_PX and motion_ratio >= 0.03:
                    return "walking"
                return "standing"

        # 5) Motion-based walking detection (no legs required)
        motion = self._center_motion(track_id)
        motion_ratio = motion / bbox_h
        if motion >= self.MOTION_THRESH_PX and motion_ratio >= 0.03:
            return "walking"

        # 6) Default: standing (because shoulders+hips exist and torso not collapsed)
        return "standing"

