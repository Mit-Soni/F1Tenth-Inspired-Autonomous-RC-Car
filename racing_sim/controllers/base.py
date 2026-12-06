from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class ControlCommand:
    steering_rad: float
    target_speed_m_s: float
    debug: dict = field(default_factory=dict)


@dataclass
class Observation:
    x: float
    y: float
    yaw: float
    speed: float
    lidar_angles: np.ndarray
    lidar_ranges: np.ndarray
    opponents: list[tuple[float, float, float]]
    sim_time: float
    track_progress_m: float
    lane_offset_m: float = 0.0


class Controller:
    name = "base"
    def __init__(self, track, vehicle, config):
        self.track, self.vehicle, self.config = track, vehicle, config
        self._active_lane_offset = 0.0

    def control(self, obs: Observation) -> ControlCommand:
        raise NotImplementedError

    def speed_for_curvature(self, s: float, safety: float = 0.78,
                            horizon_m: float = 7.0) -> float:
        """Friction-limited corner speed with a forward braking-distance check.

        This is a simple curvature speed profile: v_corner=sqrt(mu*g/|k|),
        reduced by a safety factor, then constrained by v^2 <= v_corner^2+2*a*d.
        No controller-specific top-speed ceiling is applied; the shared vehicle
        cap is 5 m/s in the vehicle configuration.
        """
        best = self.vehicle.max_speed
        step = 0.20
        distance = 0.0
        while distance <= horizon_m:
            _, _, _, k = self.track.point_at_lateral(s + distance, self._active_lane_offset)
            if abs(k) >= 1e-4:
                corner_speed = math.sqrt(max(0.05, safety * self.vehicle.mu * self.vehicle.gravity / abs(k)))
                braking_speed = math.sqrt(max(0.0, corner_speed * corner_speed +
                                              2.0 * self.vehicle.max_brake_accel_m_s2 * distance))
                best = min(best, braking_speed)
            distance += step
        return float(min(self.vehicle.max_speed, best))

    def set_observation_lane(self, obs: Observation):
        self._active_lane_offset = float(getattr(obs, "lane_offset_m", 0.0))

    def clip(self, steering: float, speed: float) -> ControlCommand:
        return ControlCommand(
            float(np.clip(steering, -self.vehicle.max_steer_rad, self.vehicle.max_steer_rad)),
            float(np.clip(speed, 0.0, self.vehicle.max_speed)),
        )

    @staticmethod
    def front_clearance(obs: Observation, half_angle_deg: float = 25.0) -> float:
        mask = np.abs(obs.lidar_angles) <= math.radians(half_angle_deg)
        return float(np.min(obs.lidar_ranges[mask])) if np.any(mask) else float(np.min(obs.lidar_ranges))
