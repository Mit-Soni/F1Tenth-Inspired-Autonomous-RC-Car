from __future__ import annotations

import math

from magnetic_algorithm_final import (
    CarState as MagneticCarState,
    Magnet,
    WallSegment,
    Opponent,
    MagneticConfig,
    MagneticFieldController,
)
from .base import Controller

LOOKAHEAD_S = 0.25      # seconds of preview for the steering reference
CURVE_SAFETY = 0.78     # friction-circle safety factor for corner speed (was 0.68)
PLANNED_BRAKE_DECEL = 1.3  # m/s^2 assumed when planning braking. The speed loop only brakes in
                           # proportion to speed error (kp=2.4), so the car cannot realise the 2.4 m/s^2
                           # the stock profile assumes; planning with 2.4 made it arrive too fast.



class MagneticControllerAdapter(Controller):
    """Adapter around the user's uploaded magnetic_algorithm_final.py controller."""
    name = "Magnetic Algorithm"

    def __init__(self, track, vehicle, config):
        super().__init__(track, vehicle, config)
        # Virtual poles are software guidance points placed along the centreline.
        count = max(24, int(track.length / 0.55))
        self.magnets = []
        self._magnets_for_lane = {}
        self._magnet_count = count
        cfg = MagneticConfig(
            magnetic_gain=0.25,
            wall_repulsion_gain=0.025,
            opponent_repulsion_gain=0.30,
            wall_influence_distance=0.90,
            opponent_influence_distance=1.50,
            forward_field_strength=1.00,
            steering_gain=1.25,
            max_steering_angle=vehicle.max_steer_rad,
            base_speed=vehicle.max_speed,
            min_speed=vehicle.min_speed,
            max_speed=vehicle.max_speed,
            speed_gain=0.18,
        )
        self.controller = MagneticFieldController(cfg)

    def control(self, obs):
        self.set_observation_lane(obs)
        lane = float(obs.lane_offset_m)
        lane_key = round(lane, 3)
        if lane_key not in self._magnets_for_lane:
            self._magnets_for_lane[lane_key] = [
                Magnet(*self.track.point_at_lateral(i * self.track.length / self._magnet_count, lane)[:2],
                       polarity=-1, strength=0.020)
                for i in range(self._magnet_count)
            ]
        magnets = self._magnets_for_lane[lane_key]
        proj = self.track.project(obs.x, obs.y)
        # FIX 3: look-ahead steering reference. The 10 Hz controller + 150 deg/s servo
        # add ~0.2 s of lag; aiming the forward field at the track heading 0.3 s
        # ahead removes the lag-induced oscillation and lets the car carve corners.
        look_m = LOOKAHEAD_S * max(obs.speed, 0.5)
        _, _, lane_heading, _ = self.track.point_at_lateral(proj.s + look_m, lane)
        car = MagneticCarState(obs.x, obs.y, obs.yaw, obs.speed)
        walls = [WallSegment(*seg) for seg in self.track.nearest_wall_segments(obs.x, obs.y, 2.2)]
        opponents = [Opponent(ox, oy, 1.0) for ox, oy, _ in obs.opponents]
        result = self.controller.compute_command(
            car, magnets, walls, opponents, track_heading=lane_heading
        )
        curvature_speed = self._brake_planned_speed(proj.s + 0.6)
        command = self.clip(result.steering_angle, min(result.target_speed, curvature_speed))
        # Preserve the field decomposition for failure analysis and replay.
        command.debug = {
            "controller": "magnetic",
            "magnetic_force_xy": [float(v) for v in result.magnetic_force],
            "wall_repulsion_xy": [float(v) for v in result.wall_force],
            "opponent_repulsion_xy": [float(v) for v in result.opponent_force],
            "forward_field_xy": [float(v) for v in result.forward_force],
            "resultant_force_xy": [float(result.force_x), float(result.force_y)],
            "raw_target_speed_m_s": float(result.target_speed),
            "curvature_speed_limit_m_s": float(curvature_speed),
            "applied_steering_rad": float(command.steering_rad),
            "applied_target_speed_m_s": float(command.target_speed_m_s),
        }
        return command

from .classical import PurePursuitController


class MagneticAssistController(Controller):
    """Pure Pursuit with a bounded contribution from the uploaded magnetic controller.

    This is a comparison hybrid: Pure Pursuit supplies the main path-tracking command;
    the virtual-field controller contributes only a small steering correction.
    """
    name = "PP + Magnetic Assist"

    def __init__(self, track, vehicle, config):
        super().__init__(track, vehicle, config)
        self.pp = PurePursuitController(track, vehicle, config)
        self.mag = MagneticControllerAdapter(track, vehicle, config)

    def control(self, obs):
        pp = self.pp.control(obs)
        mag = self.mag.control(obs)
        steer = 0.82 * pp.steering_rad + 0.18 * mag.steering_rad
        speed = min(pp.target_speed_m_s, 0.90 * pp.target_speed_m_s + 0.10 * mag.target_speed_m_s)
        command = self.clip(steer, speed)
        command.debug = {
            "controller": "magnetic_assist",
            "blend": {"pure_pursuit": 0.82, "magnetic": 0.18},
            "pure_pursuit_steering_rad": float(pp.steering_rad),
            "magnetic_steering_rad": float(mag.steering_rad),
            "magnetic_component": mag.debug,
            "applied_steering_rad": float(command.steering_rad),
            "applied_target_speed_m_s": float(command.target_speed_m_s),
        }
        return command


def _brake_planned_speed(self, s, horizon_m=9.0, step=0.2):
    """Curvature speed profile that plans braking with a realistic deceleration."""
    best = self.vehicle.max_speed
    d = 0.0
    while d <= horizon_m:
        _, _, _, k = self.track.point_at_lateral(s + d, self._active_lane_offset)
        if abs(k) >= 1e-4:
            v_corner = math.sqrt(max(0.05, CURVE_SAFETY * self.vehicle.mu * self.vehicle.gravity / abs(k)))
            best = min(best, math.sqrt(v_corner * v_corner + 2.0 * PLANNED_BRAKE_DECEL * d))
        d += step
    return float(min(self.vehicle.max_speed, best))

MagneticControllerAdapter._brake_planned_speed = _brake_planned_speed
