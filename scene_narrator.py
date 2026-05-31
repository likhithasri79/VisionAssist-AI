from typing import List, Dict, Optional
import time

IMPORTANT_CLASSES = {
    "person", "car", "truck", "bus", "bicycle", "motorcycle",
    "chair", "couch", "bed", "dining table",
    "dog", "cat",
    "traffic light", "stop sign"
}

IGNORE_CLASSES = {
    "handbag", "tie", "spoon", "fork", "knife", "cup", "bottle", "book",
    "remote", "keyboard", "mouse", "toothbrush"
}

class SceneNarrator:
    def __init__(self,
                 narration_interval: float = 1.2,
                 repeat_suppression: float = 2.5,
                 danger_dist: float = 0.7,
                 warn_dist: float = 1.7,
                 max_objects: int = 2,
                 info_dist: float = 3.0,
                 action_cooldown: float = 4.0):
        self.narration_interval = narration_interval
        self.repeat_suppression = repeat_suppression

        self.danger_dist = danger_dist
        self.warn_dist = warn_dist
        self.info_dist = info_dist

        self.last_narration_time = 0.0
        self.last_narration_text = ""

        self.last_action = None
        self.last_action_time = 0.0
        self.action_cooldown = 3.0

    # -----------------------------
    def generate_narration(self, detections: List[Dict], poses: List[Dict]) -> Optional[str]:
        now = time.time()
        if now - self.last_narration_time < self.narration_interval:
            return None

        # 1) focus only useful detections
        filtered = self._filter_detections(detections)

        # 2) find closest hazard
        hazard = self._get_closest_hazard(filtered)

        # 3) create one message only
        msg = None
        if hazard:
            msg = self._hazard_sentence(hazard)
        else:
            # If no hazards, narrate human action occasionally
            msg = self._person_action_sentence(poses, now)

            # If nothing, tell navigation hint sometimes
            if not msg:
                msg = self._clear_path_sentence(filtered)

        if not msg:
            return None

        # suppress repeats
        if msg == self.last_narration_text and (now - self.last_narration_time) < self.repeat_suppression:
            return None

        self.last_narration_time = now
        self.last_narration_text = msg
        return msg

    # -----------------------------
    def _filter_detections(self, detections):
        out = []
        for d in detections:
            cname = d.get("class_name")
            if not cname:
                continue
            if cname in IGNORE_CLASSES:
                continue

            # keep important
            if cname in IMPORTANT_CLASSES or cname == "person":
                out.append(d)
                continue

            # allow unknown only if very near
            dist = float(d.get("distance", 999))
            if dist <= self.warn_dist:
                out.append(d)

        return out

    # -----------------------------
    def _get_direction(self, det: Dict) -> str:
        # needs bbox and frame width in pixels (assume 640 if missing)
        bbox = det.get("bbox")
        if bbox is None:
            return "ahead"

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        fw = det.get("frame_width", 640)

        if cx < fw * 0.35:
            return "left"
        elif cx > fw * 0.65:
            return "right"
        return "ahead"

    # -----------------------------
    def _get_closest_hazard(self, detections):
        candidates = []
        for d in detections:
            cname = d.get("class_name", "object")
            dist = d.get("distance", None)
            if dist is None:
                continue
            try:
                dist = float(dist)
            except:
                continue

            if dist <= self.warn_dist:
                candidates.append((dist, d))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    # -----------------------------
    def _hazard_sentence(self, det: Dict) -> str:
        cname = det.get("class_name", "object")
        dist = float(det.get("distance", 0))
        direction = self._get_direction(det)

        if dist <= self.danger_dist:
            return f"Stop. {cname} very close {direction}."
        else:
            return f"Caution. {cname} {direction}, {dist:.1f} meters."

    # -----------------------------
    def _person_action_sentence(self, poses, now):
        if not poses:
            return None

        action = poses[0].get("action", "unknown")
        if not action or action == "unknown":
            return None

        # avoid spam
        if action == self.last_action and (now - self.last_action_time) < self.action_cooldown:
            return None

        self.last_action = action
        self.last_action_time = now

        # more natural
        if action == "walking":
            return "A person is moving nearby."
        if action == "standing":
            return "A person is standing nearby."
        if action == "sitting":
            return "A person is sitting nearby."
        if action == "falling":
            return "Warning. A person may be falling."
        return f"A person is {action}."

    # -----------------------------
    def _clear_path_sentence(self, detections):
        # if no hazards: encourage
        close_objs = [d for d in detections if float(d.get("distance", 999)) <= self.info_dist]
        if not close_objs:
            return "Path ahead is clear."
        return None
