# app/threat_engine.py
from collections import deque
from typing import List, Dict, Any


class ThreatEngine:
    """
    Simple stateful threat engine.

    Input per call: detections = [
        {"type": "soldier" | "weapon" | "drone", "conf": float, "has_bbox": bool},
        ...
    ]

    It applies:
      - Temporal smoothing for drones (frames with drone over last N frames)
      - Confidence accumulation for weapons
      - Simple soldier presence
      - Smoothed threat score: score_t = 0.8*prev + 0.2*new
    """

    def __init__(
        self,
        window_size: int = 10,
        drone_frames_threshold: int = 8,
        weapon_score_threshold: float = 1.0,  # sum of conf over window
        smoothing_alpha: float = 0.8,
    ):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)  # each item is a list[detections]
        self.drone_frames_threshold = drone_frames_threshold
        self.weapon_score_threshold = weapon_score_threshold
        self.smoothing_alpha = smoothing_alpha
        self.prev_threat_score = 0.0

    def process(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Normalize detections (pure Python types)
        frame_dets = []
        for d in detections:
            det_type = str(d.get("type", "unknown"))
            conf = float(d.get("conf", 0.0))
            has_bbox = bool(d.get("has_bbox", False))
            frame_dets.append(
                {
                    "type": det_type,
                    "conf": conf,
                    "has_bbox": has_bbox,
                }
            )

        # Add current frame to history
        self.history.append(frame_dets)

        # ---------- 1) Temporal smoothing: drone presence ----------
        drone_frames = 0
        for frame in self.history:
            if any(dd["type"] == "drone" and dd["conf"] >= 0.5 for dd in frame):
                drone_frames += 1
        drone_valid = drone_frames >= self.drone_frames_threshold

        # ---------- 2) Confidence accumulation: weapons ----------
        weapon_score = 0.0
        for frame in self.history:
            for dd in frame:
                if dd["type"] == "weapon":
                    weapon_score += dd["conf"]
        weapon_confirmed = weapon_score >= self.weapon_score_threshold

        # ---------- 3) Soldier presence in current frame ----------
        soldier_present = any(
            dd["type"] == "soldier" and dd["conf"] >= 0.3 for dd in frame_dets
        )

        # ---------- 4) Build base threat score (before smoothing) ----------
        base_score = 0.0

        # Soldier + weapon together is more dangerous
        if soldier_present and weapon_confirmed:
            base_score += 0.6

        # Valid drone detection
        if drone_valid:
            base_score += 0.4

        # Only weapon (no soldier yet)
        if weapon_confirmed and not soldier_present:
            base_score += 0.3

        # Only soldier (low risk compared to armed)
        if soldier_present and not weapon_confirmed:
            base_score += 0.2

        # Add average confidence from current frame
        num_detections = len(frame_dets)
        avg_conf = sum(d["conf"] for d in frame_dets) / num_detections if num_detections else 0.0
        base_score += avg_conf * 0.3  # conf in [0,1] → up to +0.3

        # Clamp to [0,1]
        base_score = max(0.0, min(1.0, base_score))

        # ---------- 5) Threat score smoothing ----------
        smoothed = (
            self.smoothing_alpha * self.prev_threat_score
            + (1.0 - self.smoothing_alpha) * base_score
        )
        self.prev_threat_score = smoothed

        if smoothed >= 0.7:
            threat_level = "HIGH"
        elif smoothed >= 0.4:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"

        # Targets summary: only interesting objects
        targets = [
            d for d in frame_dets if d["type"] in ("soldier", "weapon", "drone")
        ]

        return {
            "threat_level": threat_level,
            "num_detections": num_detections,
            "confidence": round(avg_conf * 100, 1),  # percentage
            "threat_score": smoothed,
            "targets": targets,
        }
