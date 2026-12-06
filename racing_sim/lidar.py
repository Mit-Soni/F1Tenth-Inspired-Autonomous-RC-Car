from __future__ import annotations

import numpy as np


def cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def simulate_lidar(track, x: float, y: float, yaw: float, other_cars=(),
                   beams: int = 360, max_range: float = 10.0,
                   noise_std: float = 0.008, seed: int = 0,
                   return_wall_only: bool = False):
    """Ray-cast a 360-degree LiDAR against track walls and other cars."""
    angles = np.linspace(-np.pi, np.pi, beams, endpoint=False)
    world_angles = yaw + angles
    dirs = np.column_stack((np.cos(world_angles), np.sin(world_angles)))
    origin = np.array([x, y], dtype=float)
    # Use a modestly decimated wall outline for ray casting. The full-resolution
    # outline remains available for vehicle boundary/collision checks.
    a = getattr(track, "lidar_wall_a", track.wall_a)
    b = getattr(track, "lidar_wall_b", track.wall_b)
    seg = b - a

    # Ray/segment intersections, vectorised over rays and track-wall segments.
    den = dirs[:, None, 0] * seg[None, :, 1] - dirs[:, None, 1] * seg[None, :, 0]
    ao = a[None, :, :] - origin[None, None, :]
    safe_den = np.where(np.abs(den) < 1e-10, np.nan, den)
    t = (ao[:, :, 0] * seg[None, :, 1] - ao[:, :, 1] * seg[None, :, 0]) / safe_den
    u = (ao[:, :, 0] * dirs[:, None, 1] - ao[:, :, 1] * dirs[:, None, 0]) / safe_den
    valid = (t > 0.02) & (u >= 0.0) & (u <= 1.0)
    wall_dist = np.where(valid, t, np.inf)
    wall_ranges = np.min(wall_dist, axis=1)
    ranges = wall_ranges.copy()

    # Cars are circular LiDAR obstacles for this lightweight simulator.
    for ox, oy, radius in other_cars:
        rel = np.array([ox - x, oy - y], dtype=float)
        along = dirs @ rel
        perp2 = float(rel @ rel) - along * along
        disc = radius * radius - perp2
        hit = disc >= 0.0
        near = along - np.sqrt(np.maximum(0.0, disc))
        hit &= near > 0.02
        ranges = np.minimum(ranges, np.where(hit, near, np.inf))

    ranges = np.clip(ranges, 0.02, max_range)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        ranges = np.clip(ranges + rng.normal(0.0, noise_std, size=beams), 0.02, max_range)
    if return_wall_only:
        # Static-wall returns are kept separate for the mapper; dynamic cars are
        # still visible to the racing controller in the full scan.
        return angles, ranges, np.clip(wall_ranges, 0.02, max_range)
    return angles, ranges
