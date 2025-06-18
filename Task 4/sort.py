# sort.py
from filterpy.kalman import KalmanFilter
import numpy as np

class Tracker:
    def __init__(self):
        self.trackers = []
        self.track_id = 0

    def update(self, detections):
        updated_boxes = []
        for det in detections:
            self.track_id += 1
            x1, y1, x2, y2 = det
            updated_boxes.append([x1, y1, x2, y2, self.track_id])
        return updated_boxes
