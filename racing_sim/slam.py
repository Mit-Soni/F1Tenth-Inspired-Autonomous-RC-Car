from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def bresenham(x0: int, y0: int, x1: int, y1: int):
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


@dataclass
class SLAMPose:
    x: float
    y: float
    yaw: float


class OccupancyGridSLAM:
    """Small 2D occupancy-grid SLAM demonstration.

    It fuses incremental wheel/gyro odometry with local correlative scan matching,
    then updates a log-odds occupancy grid with LiDAR rays. It assumes a known
    initial pose and does not implement pose-graph loop closure or global relocalisation.
    """
    def __init__(self, bounds: tuple[float, float, float, float], initial_pose,
                 resolution: float = 0.08, max_range: float = 10.0):
        xmin, xmax, ymin, ymax = bounds
        margin = 3.0
        self.xmin, self.ymin = xmin - margin, ymin - margin
        self.resolution = resolution
        self.width = int(np.ceil((xmax - xmin + 2 * margin) / resolution)) + 1
        self.height = int(np.ceil((ymax - ymin + 2 * margin) / resolution)) + 1
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.pose = SLAMPose(*map(float, initial_pose))
        self.max_range = max_range
        self.scan_count = 0
        self.history: list[tuple[float, float, float]] = [tuple(initial_pose)]

    def _world_to_grid(self, x, y):
        col = np.floor((np.asarray(x) - self.xmin) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.ymin) / self.resolution).astype(int)
        return row, col

    def _scan_score(self, ranges, angles, pose: SLAMPose) -> float:
        valid = (ranges > 0.10) & (ranges < self.max_range * 0.98)
        if not np.any(valid):
            return -1e9
        rr, aa = ranges[valid], angles[valid]
        # Downsample scoring points to keep the local search inexpensive.
        rr, aa = rr[::3], aa[::3]
        th = pose.yaw + aa
        ex = pose.x + rr * np.cos(th)
        ey = pose.y + rr * np.sin(th)
        rows, cols = self._world_to_grid(ex, ey)
        inside = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        if not np.any(inside):
            return -1e9
        values = self.log_odds[rows[inside], cols[inside]]
        # Reward agreement with occupied returns; weakly penalise unknown/outside points.
        return float(np.mean(np.clip(values, -0.5, 3.0))) - 0.8 * (1.0 - np.mean(inside))

    def _scan_match(self, ranges, angles, predicted: SLAMPose) -> SLAMPose:
        best, best_score = predicted, self._scan_score(ranges, angles, predicted)
        offsets = (-0.08, 0.0, 0.08)
        yaw_offsets = np.deg2rad((-1.5, 0.0, 1.5))
        for dx in offsets:
            for dy in offsets:
                for da in yaw_offsets:
                    candidate = SLAMPose(predicted.x + dx, predicted.y + dy,
                                         wrap_angle(predicted.yaw + float(da)))
                    score = self._scan_score(ranges, angles, candidate)
                    # Keep scan matching local to the wheel/gyro motion prior. Without
                    # this term, repetitive parallel walls can pull the estimate toward
                    # a neighbouring wall and create a slow random-walk drift.
                    prior_penalty = 0.08 * ((dx / 0.08) ** 2 + (dy / 0.08) ** 2)
                    prior_penalty += 0.03 * (float(da) / np.deg2rad(1.5)) ** 2
                    score -= prior_penalty
                    if score > best_score:
                        best, best_score = candidate, score
        return best

    def _insert_scan(self, ranges, angles):
        start_r, start_c = self._world_to_grid(self.pose.x, self.pose.y)
        start_r, start_c = int(start_r), int(start_c)
        if not (0 <= start_r < self.height and 0 <= start_c < self.width):
            return
        cs, sn = np.cos(self.pose.yaw), np.sin(self.pose.yaw)
        for r, a in zip(ranges[::2], angles[::2]):
            hit = r < self.max_range * 0.98
            distance = min(float(r), self.max_range)
            theta = self.pose.yaw + float(a)
            ex = self.pose.x + distance * np.cos(theta)
            ey = self.pose.y + distance * np.sin(theta)
            end_r, end_c = self._world_to_grid(ex, ey)
            end_r, end_c = int(end_r), int(end_c)
            cells = list(bresenham(start_c, start_r, end_c, end_r))
            if not cells:
                continue
            free_cells = cells[:-1] if hit else cells
            for col, row in free_cells:
                if 0 <= row < self.height and 0 <= col < self.width:
                    self.log_odds[row, col] = max(-3.0, self.log_odds[row, col] - 0.22)
            if hit and 0 <= end_r < self.height and 0 <= end_c < self.width:
                self.log_odds[end_r, end_c] = min(3.0, self.log_odds[end_r, end_c] + 0.85)

    def update(self, ranges: np.ndarray, angles: np.ndarray,
               odom_distance_m: float, odom_yaw_delta_rad: float) -> SLAMPose:
        # Motion model predicts pose from the rear-wheel pulse odometry and MPU6050 gyro.
        mid_yaw = self.pose.yaw + 0.5 * odom_yaw_delta_rad
        predicted = SLAMPose(
            self.pose.x + odom_distance_m * np.cos(mid_yaw),
            self.pose.y + odom_distance_m * np.sin(mid_yaw),
            wrap_angle(self.pose.yaw + odom_yaw_delta_rad),
        )
        if self.scan_count >= 1:
            self.pose = self._scan_match(ranges, angles, predicted)
        else:
            self.pose = predicted
        self._insert_scan(ranges, angles)
        self.scan_count += 1
        self.history.append((self.pose.x, self.pose.y, self.pose.yaw))
        return self.pose

    def probability_map(self) -> np.ndarray:
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def save(self, path: str):
        np.savez_compressed(path, log_odds=self.log_odds, xmin=self.xmin, ymin=self.ymin,
                            resolution=self.resolution, history=np.asarray(self.history))
