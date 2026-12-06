from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


def _resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError("A track needs at least four [x, y] centreline points.")
    if np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]
    closed = np.vstack((points, points[0]))
    seg = np.diff(closed, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    keep = lengths > 1e-8
    if not np.all(keep):
        clean = [closed[0]]
        for p in closed[1:]:
            if np.linalg.norm(p - clean[-1]) > 1e-8:
                clean.append(p)
        closed = np.asarray(clean)
        if np.linalg.norm(closed[0] - closed[-1]) > 1e-8:
            closed = np.vstack((closed, closed[0]))
        seg = np.diff(closed, axis=0)
        lengths = np.linalg.norm(seg, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = cumulative[-1]
    count = max(80, int(np.ceil(total / spacing)))
    samples = np.linspace(0.0, total, count, endpoint=False)
    idx = np.searchsorted(cumulative, samples, side="right") - 1
    idx = np.clip(idx, 0, len(lengths) - 1)
    frac = (samples - cumulative[idx]) / np.maximum(lengths[idx], 1e-12)
    return closed[idx] + frac[:, None] * seg[idx]


@dataclass
class Projection:
    s: float
    lateral: float
    distance: float
    index: int
    heading: float
    curvature: float


class Track:
    """Closed centreline track with constant width and derived wall boundaries."""

    def __init__(self, name: str, centerline: Iterable[Iterable[float]], width_m: float,
                 resample_spacing: float = 0.12):
        self.name = str(name)
        self.width = float(width_m)
        if not 0.3 <= self.width <= 10.0:
            raise ValueError("width_m must be between 0.3 and 10 metres.")
        raw = np.asarray(list(centerline), dtype=float)
        self.points = _resample_closed(raw, resample_spacing)
        self.n = len(self.points)
        self.next_points = np.roll(self.points, -1, axis=0)
        self.vectors = self.next_points - self.points
        self.segment_lengths = np.linalg.norm(self.vectors, axis=1)
        self.segment_lengths = np.maximum(self.segment_lengths, 1e-9)
        self.s_samples = np.concatenate(([0.0], np.cumsum(self.segment_lengths[:-1])))
        self.length = float(np.sum(self.segment_lengths))
        self.tangents = self.vectors / self.segment_lengths[:, None]
        self.headings = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        prev = np.roll(self.points, 1, axis=0)
        nxt = np.roll(self.points, -1, axis=0)
        a = self.points - prev
        b = nxt - self.points
        la = np.maximum(np.linalg.norm(a, axis=1), 1e-9)
        lb = np.maximum(np.linalg.norm(b, axis=1), 1e-9)
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        self.curvature = 2.0 * cross / np.maximum(la * lb * (la + lb), 1e-9)
        normals = np.column_stack((-self.tangents[:, 1], self.tangents[:, 0]))
        half = self.width / 2.0
        self.left_boundary = self.points + half * normals
        self.right_boundary = self.points - half * normals
        self.wall_a = np.vstack((self.left_boundary, self.right_boundary))
        self.wall_b = np.vstack((np.roll(self.left_boundary, -1, axis=0),
                                 np.roll(self.right_boundary, -1, axis=0)))
        self.wall_segments = np.stack((self.wall_a, self.wall_b), axis=1)
        # The display/collision geometry keeps every resampled point. LiDAR ray
        # casting uses a decimated polygonal outline to reduce per-scan work;
        # straight portions remain exact and curved portions use short chords.
        stride = max(1, int(round(0.36 / max(resample_spacing, 1e-6))) )
        lidar_left = self.left_boundary[::stride]
        lidar_right = self.right_boundary[::stride]
        self.lidar_wall_a = np.vstack((lidar_left, lidar_right))
        self.lidar_wall_b = np.vstack((np.roll(lidar_left, -1, axis=0),
                                       np.roll(lidar_right, -1, axis=0)))
        all_bounds = np.vstack((self.left_boundary, self.right_boundary))
        self.bounds = (float(all_bounds[:, 0].min()), float(all_bounds[:, 0].max()),
                       float(all_bounds[:, 1].min()), float(all_bounds[:, 1].max()))

    @classmethod
    def from_file(cls, path: str | Path) -> "Track":
        path = Path(path)
        if path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if rows and "x" in rows[0] and "y" in rows[0]:
                pts = [[float(r["x"]), float(r["y"])] for r in rows]
            else:
                with path.open(newline="", encoding="utf-8-sig") as f:
                    pts = [[float(r[0]), float(r[1])] for r in csv.reader(f) if len(r) >= 2]
            return cls(path.stem, pts, 1.2)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("name", path.stem), data["centerline"], data.get("width_m", 1.2))

    def project(self, x: float, y: float) -> Projection:
        p = np.array([x, y], dtype=float)
        rel = p[None, :] - self.points
        t = np.sum(rel * self.vectors, axis=1) / np.sum(self.vectors * self.vectors, axis=1)
        t = np.clip(t, 0.0, 1.0)
        q = self.points + t[:, None] * self.vectors
        d = p[None, :] - q
        d2 = np.sum(d * d, axis=1)
        i = int(np.argmin(d2))
        cross = self.tangents[i, 0] * d[i, 1] - self.tangents[i, 1] * d[i, 0]
        s = float((self.s_samples[i] + t[i] * self.segment_lengths[i]) % self.length)
        return Projection(s=s, lateral=float(cross), distance=float(np.sqrt(d2[i])),
                          index=i, heading=float(self.headings[i]), curvature=float(self.curvature[i]))

    def point_at(self, s: float) -> tuple[float, float, float, float]:
        s = float(s % self.length)
        i = int(np.searchsorted(self.s_samples, s, side="right") - 1)
        i = max(0, min(i, self.n - 1))
        frac = (s - self.s_samples[i]) / self.segment_lengths[i]
        p = self.points[i] + frac * self.vectors[i]
        return float(p[0]), float(p[1]), float(self.headings[i]), float(self.curvature[i])

    def point_at_lateral(self, s: float, lateral_offset_m: float = 0.0) -> tuple[float, float, float, float]:
        """Point on a parallel offset path (positive offset is left of centreline)."""
        x, y, heading, curvature = self.point_at(s)
        offset = float(lateral_offset_m)
        x -= offset * np.sin(heading)
        y += offset * np.cos(heading)
        denominator = 1.0 - offset * curvature
        offset_curvature = curvature / denominator if abs(denominator) > 1e-6 else curvature
        return float(x), float(y), heading, float(offset_curvature)

    def speed_limit_at(self, s: float, mu: float, g: float, max_speed: float,
                       safety: float = 0.72) -> float:
        _, _, _, k = self.point_at(s)
        if abs(k) < 1e-4:
            return max_speed
        return min(max_speed, float(np.sqrt(max(0.2, safety * mu * g / abs(k)))))

    def vehicle_inside(self, x: float, y: float, yaw: float, length: float,
                       width: float, margin: float = 0.015) -> bool:
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        corners = np.array([[ length/2,  width/2], [ length/2, -width/2],
                            [-length/2,  width/2], [-length/2, -width/2]]) @ rot.T
        for corner in corners:
            proj = self.project(x + corner[0], y + corner[1])
            if abs(proj.lateral) > self.width / 2.0 - margin:
                return False
        return True

    def nearest_wall_segments(self, x: float, y: float, radius: float = 3.0,
                              per_boundary: int = 2) -> list[tuple[float, float, float, float]]:
        # The supplied magnetic controller treats every segment as a separate
        # point-like force source. Passing hundreds of tiny tessellation segments
        # would make wall force depend on mesh density, so pass only a few nearest
        # representatives from each of the two physical boundaries.
        p = np.array([x, y], dtype=float)
        result = []
        n = self.n
        for start, stop in ((0, n), (n, 2 * n)):
            aa, bb = self.wall_a[start:stop], self.wall_b[start:stop]
            vv = bb - aa
            den = np.maximum(np.sum(vv * vv, axis=1), 1e-12)
            t = np.clip(np.sum((p - aa) * vv, axis=1) / den, 0.0, 1.0)
            q = aa + t[:, None] * vv
            d2 = np.sum((q - p) ** 2, axis=1)
            order = np.argsort(d2)
            chosen = [int(i) for i in order[:per_boundary] if d2[i] <= radius * radius]
            for i in chosen:
                result.append((float(aa[i, 0]), float(aa[i, 1]),
                               float(bb[i, 0]), float(bb[i, 1])))
        return result
