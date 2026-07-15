import time
import numpy as np
from typing import List, Tuple, Dict

Point = Tuple[int, int]


class AdvancedSecurityRules:
    def __init__(self, restricted_polygon: List[Point], tripwire_line: List[Point], loitering_limit: float = 15.0):
        self.restricted_polygon = restricted_polygon
        self.tripwire_line = tripwire_line
        self.loitering_limit = loitering_limit

        # State tracking registries
        self.loitering_timers: Dict[int, float] = {}
        self.position_history: Dict[int, List[Point]] = {}

    def _point_in_polygon(self, point: Point, polygon: List[Point]) -> bool:
        x, y = point
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            if ((polygon[i][1] > y) != (polygon[j][1] > y)) and \
                    (x < (polygon[j][0] - polygon[i][0]) * (y - polygon[i][1]) / (
                            (polygon[j][1] - polygon[i][1]) + 1e-9) + polygon[i][0]):
                inside = not inside
            j = i
        return inside

    def _check_line_intersection(self, p1: Point, p2: Point, line: List[Point]) -> bool:
        if len(line) != 2:
            return False
        l1, l2 = line[0], line[1]

        def orientation(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def on_segment(a, b, point):
            return (min(a[0], b[0]) <= point[0] <= max(a[0], b[0]) and
                    min(a[1], b[1]) <= point[1] <= max(a[1], b[1]))

        o1 = orientation(p1, p2, l1)
        o2 = orientation(p1, p2, l2)
        o3 = orientation(l1, l2, p1)
        o4 = orientation(l1, l2, p2)
        if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
            return True
        return ((o1 == 0 and on_segment(p1, p2, l1)) or
                (o2 == 0 and on_segment(p1, p2, l2)) or
                (o3 == 0 and on_segment(l1, l2, p1)) or
                (o4 == 0 and on_segment(l1, l2, p2)))

    def process_frame_tracks(self, current_tracks: List[dict]) -> List[dict]:
        alerts = []
        now = time.time()
        active_ids = set()

        for track in current_tracks:
            tid = track["track_id"]
            active_ids.add(tid)

            bbox = track["bbox"]  # [x1, y1, x2, y2]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            feet = (cx, int(bbox[3]))

            history = self.position_history.setdefault(tid, [])
            history.append((cx, cy))
            if len(history) > 15:
                history.pop(0)

            # 1. Intrusion Detection
            inside_zone = self._point_in_polygon(feet, self.restricted_polygon)
            if inside_zone:
                alerts.append({
                    "scenario": "CRITICAL_INTRUSION",
                    "track_id": tid,
                    "msg": "Unverified presence inside restricted polygon area."
                })

                # 3. Loitering Detection
                if tid not in self.loitering_timers:
                    self.loitering_timers[tid] = now
                else:
                    elapsed = now - self.loitering_timers[tid]
                    if elapsed >= self.loitering_limit:
                        alerts.append({
                            "scenario": "LOITERING_DETECTED",
                            "track_id": tid,
                            "msg": f"Target stationary near perimeter for {round(elapsed, 1)}s."
                        })
            else:
                self.loitering_timers.pop(tid, None)

            # 2. Fence Climbing / Forced Entry
            if len(history) >= 2:
                past_pos = history[-2]
                current_pos = history[-1]
                if self._check_line_intersection(past_pos, current_pos, self.tripwire_line):
                    y_diff = past_pos[1] - current_pos[1]  # positive tracking upward displacement
                    if y_diff > 5:
                        alerts.append({
                            "scenario": "FENCE_CLIMBING",
                            "track_id": tid,
                            "msg": "Perimeter fence tripwire crossed with positive upward velocity."
                        })

            # 4. Suspicious Activity (Erratic Motion / Posture Anomalies)
            if len(history) >= 10:
                y_variance = np.var([point[1] for point in history])
                if y_variance > 180.0:
                    alerts.append({
                        "scenario": "SUSPICIOUS_BEHAVIOR",
                        "track_id": tid,
                        "msg": "Erratic pacing signature or rapid vertical change detected."
                    })

        self.loitering_timers = {k: v for k, v in self.loitering_timers.items() if k in active_ids}
        self.position_history = {k: v for k, v in self.position_history.items() if k in active_ids}
        return alerts
