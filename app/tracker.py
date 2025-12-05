# app/tracker.py
import itertools
from typing import List, Dict, Optional
import numpy as np

def compute_iou(boxA, boxB):
    """
    box format: [x1, y1, x2, y2]
    """
    if boxA is None or boxB is None:
        return 0.0

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    if interArea <= 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / (boxAArea + boxBArea - interArea + 1e-6)


class SimpleTracker:
    """
    Very small IOU-based tracker.

    - Keeps object alive for N frames even if temporarily lost
    - Assigns consistent track IDs per object
    """

    def __init__(self, max_missed=10, iou_threshold=0.3):
        self.next_id = itertools.count(start=1)
        self.tracks = {}   # id -> dict: {bbox, last_seen, type, conf}
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Input detections: [{type, conf, bbox}, ...]

        Output detections WITH track_id assigned.
        """

        # 1) Match detections to existing tracks using IOU
        unmatched_tracks = set(self.tracks.keys())
        assignments = {}

        for det in detections:
            best_iou = 0
            best_track = None

            for tid in list(unmatched_tracks):
                track = self.tracks[tid]
                iou = compute_iou(det.get("bbox"), track.get("bbox"))
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_track = tid

            if best_track is not None:
                assignments[id(det)] = best_track
                unmatched_tracks.remove(best_track)

        # 2) Update matched tracks
        for det in detections:
            det_id = id(det)
            if det_id in assignments:
                tid = assignments[det_id]
                self.tracks[tid]["bbox"] = det.get("bbox")
                self.tracks[tid]["conf"] = det.get("conf")
                self.tracks[tid]["type"] = det.get("type")
                self.tracks[tid]["missed"] = 0
                det["track_id"] = tid
            else:
                # New track
                tid = next(self.next_id)
                self.tracks[tid] = {
                    "bbox": det.get("bbox"),
                    "conf": det.get("conf"),
                    "type": det.get("type"),
                    "missed": 0
                }
                det["track_id"] = tid

        # 3) Age unmatched tracks
        for tid in list(unmatched_tracks):
            self.tracks[tid]["missed"] += 1
            if self.tracks[tid]["missed"] > self.max_missed:
                del self.tracks[tid]

        return detections
