from __future__ import annotations

import itertools
import math
import numpy as np
from .base import Controller, ControlCommand, Observation, wrap_angle


class PurePursuitController(Controller):
    """Map-based Pure Pursuit with speed reduction from upcoming curvature."""
    name = "Pure Pursuit"

    def control(self, obs: Observation) -> ControlCommand:
        self.set_observation_lane(obs)
        proj = self.track.project(obs.x, obs.y)
        lookahead = float(np.clip(0.60 + 0.38 * max(obs.speed, 0.0), 0.70, 2.50))
        tx, ty, _, _ = self.track.point_at_lateral(proj.s + lookahead, obs.lane_offset_m)
        dx, dy = tx - obs.x, ty - obs.y
        local_x = math.cos(obs.yaw) * dx + math.sin(obs.yaw) * dy
        local_y = -math.sin(obs.yaw) * dx + math.cos(obs.yaw) * dy
        ld2 = max(local_x * local_x + local_y * local_y, 1e-6)
        curvature = 2.0 * local_y / ld2
        steering = math.atan(self.vehicle.wheelbase * curvature)
        speed = min(self.speed_for_curvature(proj.s + lookahead, 0.66),
                    self.speed_for_curvature(proj.s + 0.7, 0.75))
        return self.clip(steering, speed)


class StanleyController(Controller):
    """Stanley path tracker using signed cross-track and heading errors."""
    name = "Stanley"

    def control(self, obs: Observation) -> ControlCommand:
        self.set_observation_lane(obs)
        p = self.track.project(obs.x, obs.y)
        heading_error = wrap_angle(p.heading - obs.yaw)
        cross_track_to_path = obs.lane_offset_m - p.lateral
        cte_term = math.atan2(1.2 * cross_track_to_path, max(obs.speed, 0.20) + 0.35)
        steer = heading_error + cte_term
        speed = self.speed_for_curvature(p.s + 0.8, 0.70)
        return self.clip(steer, speed)


def _widest_valid_gap(ranges: np.ndarray, angles: np.ndarray, min_open: float) -> tuple[int, int] | None:
    valid = ranges >= min_open
    # Do not choose a backwards-looking escape sector for a forward-driving car.
    valid &= np.abs(angles) <= math.radians(115.0)
    ids = np.flatnonzero(valid)
    if len(ids) == 0:
        return None
    breaks = np.where(np.diff(ids) > 1)[0]
    starts = np.r_[ids[0], ids[breaks + 1]]
    ends = np.r_[ids[breaks], ids[-1]]
    widths = ends - starts + 1
    k = int(np.argmax(widths))
    return int(starts[k]), int(ends[k])


class FollowTheGapController(Controller):
    """LiDAR-reactive Follow-the-Gap baseline (no precomputed raceline needed)."""
    name = "Follow the Gap"

    def control(self, obs: Observation) -> ControlCommand:
        r = np.asarray(obs.lidar_ranges, dtype=float).copy()
        a = obs.lidar_angles
        closest = int(np.argmin(r))
        # Bubble around the nearest obstacle, scaled by its range.
        bubble_radius_m = 0.30
        angular_radius = math.asin(min(0.98, bubble_radius_m / max(float(r[closest]), 0.08)))
        bubble = np.abs(a - a[closest]) < angular_radius
        # Handle the -pi/+pi wrap around explicitly.
        wrap_distance = np.abs((a - a[closest] + np.pi) % (2*np.pi) - np.pi)
        bubble |= wrap_distance < angular_radius
        r[bubble] = 0.05
        gap = _widest_valid_gap(r, a, min_open=0.78)
        if gap is None:
            return self.clip(0.0, 0.0)
        lo, hi = gap
        # Within the widest gap favour both range and a direction nearer straight ahead.
        ids = np.arange(lo, hi + 1)
        desired_lane_angle = math.atan2(obs.lane_offset_m, 2.0)
        score = r[ids] - 1.7 * np.abs(a[ids] - desired_lane_angle)
        target = int(ids[int(np.argmax(score))])
        target_angle = float(a[target])
        # Follow-the-Gap aims the front axle toward the selected free-space
        # direction. The steering angle is the scan bearing (clipped by the
        # shared actuator limit), rather than shrinking it by an arbitrary
        # lookahead-range denominator.
        steering = 0.90 * target_angle
        # Use the clearance measured along the selected gap bearing, not the
        # straight-ahead cone. In a bend the straight-ahead rays can hit the
        # outer wall even though the chosen gap is open and turnable.
        target_clearance = float(r[target])
        safe_clearance = max(0.0, target_clearance - 0.55)
        speed = min(self.vehicle.max_speed,
                    math.sqrt(2.0 * self.vehicle.max_brake_accel_m_s2 * safe_clearance))
        speed *= max(0.45, math.cos(min(abs(target_angle), 1.3)))
        if target_clearance < 0.45:
            speed = 0.0
        else:
            speed = max(0.35, speed)
        return self.clip(steering, speed)


class HybridController(Controller):
    """Pure Pursuit for pace; Follow-the-Gap override when the forward corridor closes."""
    name = "PP + Gap Safety"

    def __init__(self, track, vehicle, config):
        super().__init__(track, vehicle, config)
        self.pp = PurePursuitController(track, vehicle, config)
        self.gap = FollowTheGapController(track, vehicle, config)

    def control(self, obs: Observation) -> ControlCommand:
        close_car_ahead = False
        for ox, oy, _ in obs.opponents:
            dx, dy = ox - obs.x, oy - obs.y
            local_x = math.cos(obs.yaw) * dx + math.sin(obs.yaw) * dy
            local_y = -math.sin(obs.yaw) * dx + math.cos(obs.yaw) * dy
            if 0.0 < local_x < 1.5 and abs(local_y) < 0.75:
                close_car_ahead = True
                break
        if close_car_ahead:
            cmd = self.gap.control(obs)
            cmd.debug["mode"] = "gap override"
            return cmd
        cmd = self.pp.control(obs)
        cmd.debug["mode"] = "raceline tracking"
        return cmd


class WallFollowController(Controller):
    """Simple right-wall distance PID, useful as a reactive baseline."""
    name = "Wall Follow"

    def __init__(self, track, vehicle, config):
        super().__init__(track, vehicle, config)
        self.previous_error = 0.0
        self.target_distance = 0.48

    def control(self, obs: Observation) -> ControlCommand:
        self.set_observation_lane(obs)
        # Right-side (-90 deg) and front-right (-45 deg) beams estimate wall angle.
        i_side = int(np.argmin(np.abs(obs.lidar_angles + np.pi / 2.0)))
        i_front = int(np.argmin(np.abs(obs.lidar_angles + np.pi / 4.0)))
        d_side = float(obs.lidar_ranges[i_side])
        d_front = float(obs.lidar_ranges[i_front])
        root2 = math.sqrt(2.0)
        slope = root2 * d_side / max(d_front, 0.05) - 1.0
        wall_heading = math.atan(slope)
        normal_distance = d_side / math.sqrt(1.0 + slope * slope)
        target_distance = self.track.width / 2.0 + obs.lane_offset_m - self.vehicle.width_m / 2.0
        error = target_distance - normal_distance
        derivative = (error - self.previous_error) / max(float(self.config.dt), 1e-3)
        self.previous_error = error
        # Align with the wall and regulate spacing: positive error steers left/away.
        steer = wall_heading + 0.95 * error + 0.025 * derivative
        front = self.front_clearance(obs, 25.0)
        safe_clearance = max(0.0, front - 0.55)
        speed = min(self.vehicle.max_speed,
                    math.sqrt(2.0 * self.vehicle.max_brake_accel_m_s2 * safe_clearance))
        return self.clip(steer, speed)



class MPCLiteController(Controller):
    """Finite-horizon sampled predictive controller (small MPC-style shooting method).

    It searches short steering sequences with a kinematic bicycle prediction and
    penalises cross-track error, heading error, actuator effort and obstacle proximity.
    This is a compact MPC baseline, not a full QP/MPPI/NMPC implementation.
    """
    name = "MPC-Lite"

    def control(self, obs: Observation) -> ControlCommand:
        self.set_observation_lane(obs)
        p = self.track.project(obs.x, obs.y)
        steer_set = np.linspace(-self.vehicle.max_steer_rad,
                                self.vehicle.max_steer_rad, 7)
        horizon_steps = 14
        step_dt = 0.10
        best_cost = float("inf")
        best_first = 0.0
        base_speed = self.speed_for_curvature(p.s + 1.0, 0.78)
        # Three steering stages are still a small finite shooting search: 7^3
        # candidates x 14 rollout steps, feasible for a laptop at 10 Hz.
        sequences = itertools.product(steer_set, repeat=3)
        for seq in sequences:
            x, y, yaw = obs.x, obs.y, obs.yaw
            v = max(0.0, min(obs.speed, base_speed))
            steer_state = 0.0
            cost = 0.0
            previous_steer = 0.0
            travelled = 0.0
            for k in range(horizon_steps):
                steer_target = float(seq[min(2, (3 * k) // horizon_steps)])
                max_steer_step = self.vehicle.servo_rate_rad_s * step_dt
                steer_state += float(np.clip(steer_target - steer_state,
                                             -max_steer_step, max_steer_step))
                accel_request = float(np.clip((base_speed - v) * self.vehicle.speed_kp,
                                              -self.vehicle.max_brake_accel_m_s2,
                                              self.vehicle.max_drive_accel_m_s2))
                v = max(0.0, min(self.vehicle.max_speed,
                                 v + accel_request * step_dt))
                curvature = math.tan(steer_state) / self.vehicle.wheelbase_m
                yaw = wrap_angle(yaw + v * curvature * step_dt)
                x += v * math.cos(yaw) * step_dt
                y += v * math.sin(yaw) * step_dt
                travelled += v * step_dt

                predicted = self.track.project(x, y)
                lateral_error = obs.lane_offset_m - predicted.lateral
                heading_error = wrap_angle(predicted.heading - yaw)
                cost += 7.0 * lateral_error * lateral_error
                cost += 1.2 * heading_error * heading_error
                cost += 0.045 * steer_state * steer_state
                cost += 0.018 * (steer_state - previous_steer) ** 2
                previous_steer = steer_state

                edge_limit = self.track.width * 0.5 - self.vehicle.width_m * 0.5 - 0.02
                if abs(predicted.lateral) > edge_limit:
                    cost += 250.0 + 80.0 * (abs(predicted.lateral) - edge_limit) ** 2
                for ox, oy, rad in obs.opponents:
                    # Penalise the predicted car centre if it enters the other
                    # vehicle's inflated safety radius.
                    d = math.hypot(x - ox, y - oy)
                    if d < rad + 0.30:
                        cost += 65.0 * (rad + 0.30 - d) ** 2
            # Prefer smooth, modest steering if two rollouts have similar error.
            cost += 0.01 * abs(seq[0] - seq[1]) + 0.01 * abs(seq[1] - seq[2])
            if cost < best_cost:
                best_cost, best_first = cost, float(seq[0])
        return self.clip(best_first, base_speed)
