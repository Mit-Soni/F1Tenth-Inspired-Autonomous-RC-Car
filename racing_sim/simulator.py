from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import numpy as np

from .controllers import CONTROLLERS
from .controllers.base import Observation, ControlCommand
from .lidar import simulate_lidar
from .sensors import MPU6050Simulator, TwoMagnetWheelEncoder
from .slam import OccupancyGridSLAM


@dataclass
class VehicleParameters:
    # Starting estimates for a small stripped-top toy RC chassis; measure and tune these.
    mass_kg: float = 1.05
    length_m: float = 0.40
    width_m: float = 0.22
    wheelbase_m: float = 0.27
    rear_wheel_radius_m: float = 0.050
    # User-specified common vehicle speed ceiling. This is a ground speed
    # calibration target, not something derivable from 7.4 V alone.
    max_speed_m_s: float = 5.00
    min_speed_m_s: float = 0.00
    motor_voltage_v: float = 7.4
    max_steer_deg: float = 25.0       # road-wheel angle after the rack-and-pinion ratio
    servo_rate_deg_s: float = 150.0   # conservative effective steering response
    max_drive_accel_m_s2: float = 1.7
    max_brake_accel_m_s2: float = 2.4
    tire_friction_mu: float = 0.78
    rolling_resistance: float = 0.025
    drag_area_m2: float = 0.035       # Cd*A lumped aerodynamic parameter
    air_density_kg_m3: float = 1.225
    gravity_m_s2: float = 9.81
    speed_kp: float = 2.4

    def __post_init__(self):
        # A single shared ground-speed ceiling is required for fair controller
        # comparisons; it is the user's 5 m/s target, not an inferred motor RPM.
        self.max_speed_m_s = 5.0
        self.min_speed_m_s = 0.0

    @property
    def max_steer_rad(self) -> float:
        return math.radians(self.max_steer_deg)

    @property
    def servo_rate_rad_s(self) -> float:
        return math.radians(self.servo_rate_deg_s)

    @property
    def mu(self) -> float:
        return self.tire_friction_mu

    @property
    def gravity(self) -> float:
        return self.gravity_m_s2

    @property
    def wheelbase(self) -> float:
        return self.wheelbase_m

    @property
    def max_speed(self) -> float:
        return self.max_speed_m_s

    @property
    def min_speed(self) -> float:
        return self.min_speed_m_s


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    speed: float = 0.0
    steering: float = 0.0
    yaw_rate: float = 0.0
    travelled: float = 0.0


@dataclass
class RaceAgent:
    label: str
    controller: object
    state: VehicleState
    slam: OccupancyGridSLAM
    imu: MPU6050Simulator
    encoder: TwoMagnetWheelEncoder
    color_index: int
    latest_angles: np.ndarray
    latest_ranges: np.ndarray
    command: ControlCommand = field(default_factory=lambda: ControlCommand(0.0, 0.5))
    last_control_time: float = -1.0
    last_lidar_time: float = -1.0
    odom_distance_since_scan: float = 0.0
    odom_yaw_since_scan: float = 0.0
    measured_speed: float = 0.0
    progress_m: float = 0.0
    previous_s: float = 0.0
    has_crossed_start_line: bool = False
    laps: int = 0
    finish_time: float | None = None
    crashed: bool = False
    crash_reason: str = ""
    max_speed_seen: float = 0.0
    lane_offset_m: float = 0.0
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    stall_time_s: float = 0.0
    stationary_time_s: float = 0.0
    failure_logged: bool = False
    crash_snapshot_logged: bool = False


class SimulationConfig:
    def __init__(self, dt=0.02, control_period=0.10, lidar_hz=10.0,
                 lidar_beams=360, lidar_max_range=10.0, target_laps=3,
                 max_time_s=180.0, seed=7, pose_source="ground_truth",
                 start_delay_s=3.0, race_mode="competition",
                 stall_timeout_s=4.0, stall_speed_threshold_m_s=0.08,
                 stall_traffic_clearance_m=0.85,
                 individual_stall_timeout_s=10.0):
        self.dt = float(dt)
        self.control_period = float(control_period)
        self.lidar_period = 1.0 / float(lidar_hz)
        self.lidar_beams = int(lidar_beams)
        self.lidar_max_range = float(lidar_max_range)
        self.target_laps = int(target_laps)
        self.max_time_s = float(max_time_s)
        if pose_source not in ("ground_truth", "slam"):
            raise ValueError("pose_source must be 'ground_truth' or 'slam'")
        self.pose_source = pose_source
        if race_mode not in ("solo", "competition"):
            raise ValueError("race_mode must be 'solo' or 'competition'")
        self.race_mode = race_mode
        self.seed = int(seed)
        self.start_delay_s = max(0.0, float(start_delay_s))
        self.stall_timeout_s = float(stall_timeout_s)
        # Any single car that stays below the stall speed for this long is a crash,
        # whatever the other cars are doing. 0 disables the rule.
        self.individual_stall_timeout_s = float(individual_stall_timeout_s)
        self.stall_speed_threshold_m_s = float(stall_speed_threshold_m_s)
        self.stall_traffic_clearance_m = float(stall_traffic_clearance_m)
        if self.stall_timeout_s <= 0.0:
            raise ValueError("stall_timeout_s must be greater than zero")
        if self.stall_speed_threshold_m_s < 0.0:
            raise ValueError("stall_speed_threshold_m_s cannot be negative")
        if self.stall_traffic_clearance_m < 0.0:
            raise ValueError("stall_traffic_clearance_m cannot be negative")


class RacingSimulation:
    """Multi-car race: each listed algorithm drives one car on the same circuit."""
    def __init__(self, track, algorithms: list[str], vehicle: VehicleParameters | None = None,
                 config: SimulationConfig | None = None):
        self.track = track
        self.vehicle = vehicle or VehicleParameters()
        self.config = config or SimulationConfig()
        unknown = [a for a in algorithms if a not in CONTROLLERS]
        if unknown:
            raise ValueError(f"Unknown algorithms: {unknown}. Choices: {', '.join(CONTROLLERS)}")
        if not algorithms:
            raise ValueError("Select at least one controller.")
        self.time = 0.0
        self.done = False
        self.race_reason = ""
        self.agents: list[RaceAgent] = []
        self.failure_events: list[dict] = []
        # Crash snapshots include every controller, not only magnetic racers.
        self.crash_events: list[dict] = []
        self._rng = np.random.default_rng(self.config.seed)
        # A real race grid starts every car near the same start/finish line.
        # Use two columns and successive rows behind the line, rather than
        # placing competitors at unrelated points around the circuit.
        row_spacing = self.vehicle.length_m + 0.75
        lane_offset = min(0.22, max(0.0, (self.track.width - self.vehicle.width_m - 0.16) / 2.0))
        grid_columns = 2 if lane_offset >= 0.06 and len(algorithms) > 1 else 1
        for i, alg_name in enumerate(algorithms):
            if alg_name not in CONTROLLERS:
                raise ValueError(f"Controller {alg_name} is not registered")
            row = i // grid_columns
            col = i % grid_columns
            # Staggered grid: the second column sits half a row behind the first, as on a
            # real grid. Side-by-side cars made the start depend on rounding noise and on
            # which slot was the inside of the first corner.
            stagger = 0.5 * row_spacing if (grid_columns == 2 and col == 1) else 0.0
            s0 = (-(self.vehicle.length_m / 2.0 + 0.03) - row * row_spacing - stagger) % self.track.length
            cx, cy, yaw, _ = self.track.point_at(s0)
            lateral = (-lane_offset if col == 0 else lane_offset) if grid_columns == 2 else 0.0
            nx, ny = -math.sin(yaw), math.cos(yaw)
            x, y = cx + lateral * nx, cy + lateral * ny
            state = VehicleState(x, y, yaw, speed=0.0)
            controller = CONTROLLERS[alg_name](self.track, self.vehicle, self.config)
            slam = OccupancyGridSLAM(self.track.bounds, (x, y, yaw),
                                     resolution=0.08, max_range=self.config.lidar_max_range)
            imu = MPU6050Simulator(seed=self.config.seed + 10 * i + 1)
            encoder = TwoMagnetWheelEncoder(self.vehicle.rear_wheel_radius_m,
                                             magnets_per_rev=2,
                                             seed=self.config.seed + 10 * i + 2)
            angles = np.linspace(-np.pi, np.pi, self.config.lidar_beams, endpoint=False)
            ranges = np.full(self.config.lidar_beams, self.config.lidar_max_range)
            start_projection = self.track.project(x, y)
            agent = RaceAgent(alg_name, controller, state, slam, imu, encoder, i,
                              angles, ranges, previous_s=start_projection.s,
                              has_crossed_start_line=False,
                              lane_offset_m=lateral)
            self.agents.append(agent)

        # Give every car its first LiDAR scan before the first controller update.
        self._update_lidar(force=True)

    @staticmethod
    def _is_magnetic_racer(agent: RaceAgent) -> bool:
        # Also watch the PP + magnetic hybrid because its steering command
        # contains a weighted contribution from the magnetic controller.
        return agent.label in ("magnetic", "magnetic_assist")

    def _lidar_condition_summary(self, agent: RaceAgent) -> dict:
        angles = np.asarray(agent.latest_angles, dtype=float)
        ranges = np.asarray(agent.latest_ranges, dtype=float)
        if not len(angles) or not len(ranges):
            return {"available": False}
        degrees = np.degrees(angles)
        sectors = {
            "front": np.abs(degrees) <= 25.0,
            "front_left": (degrees > 25.0) & (degrees <= 90.0),
            "left": (degrees > 90.0) & (degrees <= 150.0),
            "rear": np.abs(degrees) > 150.0,
            "right": (degrees >= -150.0) & (degrees < -90.0),
            "front_right": (degrees >= -90.0) & (degrees < -25.0),
        }
        summary = {}
        for name, mask in sectors.items():
            summary[name + "_min_m"] = (float(np.min(ranges[mask]))
                                         if np.any(mask) else None)
        nearest_indices = np.argsort(ranges)[:8]
        summary["nearest_returns"] = [
            {"angle_deg": round(float(degrees[i]), 1),
             "distance_m": round(float(ranges[i]), 3)}
            for i in nearest_indices
        ]
        summary["valid_beams"] = int(len(ranges))
        summary["max_range_m"] = float(self.config.lidar_max_range)
        summary["scan_age_s"] = round(max(0.0, self.time - agent.last_lidar_time), 3)
        return summary

    def _nearby_racer_summary(self, agent: RaceAgent) -> list[dict]:
        nearby = []
        c, s = math.cos(agent.state.yaw), math.sin(agent.state.yaw)
        for other in self.agents:
            if other is agent:
                continue
            dx = other.state.x - agent.state.x
            dy = other.state.y - agent.state.y
            distance = math.hypot(dx, dy)
            if distance <= 5.0:
                nearby.append({
                    "racer": other.label,
                    "distance_m": round(distance, 3),
                    "relative_forward_m": round(c * dx + s * dy, 3),
                    "relative_left_m": round(-s * dx + c * dy, 3),
                    "speed_m_s": round(other.state.speed, 3),
                    "crashed": bool(other.crashed),
                    "finished": other.finish_time is not None,
                })
        return sorted(nearby, key=lambda item: item["distance_m"])

    def _magnetic_failure_context(self, agent: RaceAgent, failure_type: str,
                                  reason: str, extra: dict | None = None) -> dict:
        state = agent.state
        projection = self.track.project(state.x, state.y)
        half_width = self.track.width / 2.0
        half_car_width = self.vehicle.width_m / 2.0
        clearance_left = half_width - projection.lateral - half_car_width
        clearance_right = half_width + projection.lateral - half_car_width
        heading_error = (state.yaw - projection.heading + math.pi) % (2 * math.pi) - math.pi
        context = {
            "failure_type": failure_type,
            "reason": reason,
            "sim_time_s": round(self.time, 4),
            "race_time_s": round(max(0.0, self.time - self.config.start_delay_s), 4),
            "racer": agent.label,
            "track": self.track.name,
            "race_mode": self.config.race_mode,
            "pose_source": self.config.pose_source,
            "lap": int(agent.laps),
            "progress_m": round(agent.progress_m, 4),
            "car": {
                "x_m": round(state.x, 4),
                "y_m": round(state.y, 4),
                "yaw_rad": round(state.yaw, 5),
                "yaw_deg": round(math.degrees(state.yaw), 2),
                "speed_m_s": round(state.speed, 4),
                "measured_speed_m_s": round(agent.measured_speed, 4),
                "steering_rad": round(state.steering, 5),
                "steering_deg": round(math.degrees(state.steering), 2),
                "yaw_rate_rad_s": round(state.yaw_rate, 5),
            },
            "command": {
                "steering_rad": round(agent.command.steering_rad, 5),
                "target_speed_m_s": round(agent.command.target_speed_m_s, 4),
                "steering_saturated": bool(abs(agent.command.steering_rad) >=
                                            0.98 * self.vehicle.max_steer_rad),
            },
            "track_conditions": {
                "track_width_m": round(self.track.width, 3),
                "centreline_lateral_offset_m": round(projection.lateral, 4),
                "centreline_distance_m": round(projection.distance, 4),
                "distance_to_left_edge_car_body_m": round(clearance_left, 4),
                "distance_to_right_edge_car_body_m": round(clearance_right, 4),
                "heading_error_to_track_rad": round(heading_error, 5),
                "heading_error_to_track_deg": round(math.degrees(heading_error), 2),
                "local_track_curvature_per_m": round(projection.curvature, 5),
            },
            "surroundings": {
                "lidar": self._lidar_condition_summary(agent),
                "nearby_racers": self._nearby_racer_summary(agent),
            },
            "magnetic_controller_debug": agent.command.debug or {},
        }
        if extra:
            context["additional_details"] = extra
        return context

    def _record_magnetic_failure(self, agent: RaceAgent, failure_type: str,
                                 reason: str, extra: dict | None = None):
        if not self._is_magnetic_racer(agent) or agent.failure_logged:
            return
        self.failure_events.append(self._magnetic_failure_context(
            agent, failure_type, reason, extra
        ))
        agent.failure_logged = True

    def _record_crash_snapshot(self, agent: RaceAgent, failure_type: str,
                               reason: str, extra: dict | None = None):
        """Record the environment around any crashed racer for GUI screenshots."""
        if agent.crash_snapshot_logged:
            return
        details = self._magnetic_failure_context(agent, failure_type, reason, extra)
        self.crash_events.append({
            "event_id": len(self.crash_events) + 1,
            "failure_type": failure_type,
            "racer": agent.label,
            "sim_time_s": round(self.time, 4),
            "details": details,
        })
        agent.crash_snapshot_logged = True

    def _other_cars_for_lidar(self, self_agent: RaceAgent):
        others = []
        for other in self.agents:
            if other is self_agent or other.crashed or other.finish_time is not None:
                continue
            radius = math.hypot(self.vehicle.length_m, self.vehicle.width_m) * 0.43
            others.append((other.state.x, other.state.y, radius))
        return others

    def _update_lidar(self, force: bool = False):
        for idx, agent in enumerate(self.agents):
            if agent.crashed or agent.finish_time is not None:
                continue
            if not force and self.time - agent.last_lidar_time < self.config.lidar_period:
                continue
            angles, ranges, static_ranges = simulate_lidar(
                self.track, agent.state.x, agent.state.y, agent.state.yaw,
                other_cars=self._other_cars_for_lidar(agent),
                beams=self.config.lidar_beams, max_range=self.config.lidar_max_range,
                noise_std=0.006, seed=self.config.seed + idx * 10000 + int(self.time * 100),
                return_wall_only=True,
            )
            agent.latest_angles, agent.latest_ranges = angles, ranges
            # The controller gets the full scan (including moving cars). For the
            # static occupancy map, the simulator provides wall-only returns; this
            # is a perfect synthetic dynamic-object mask, not real object tracking.
            agent.slam.update(static_ranges, angles, agent.odom_distance_since_scan,
                              agent.odom_yaw_since_scan)
            agent.odom_distance_since_scan = 0.0
            agent.odom_yaw_since_scan = 0.0
            agent.last_lidar_time = self.time

    def _opponent_observations(self, agent: RaceAgent):
        # Idealised object detections with range gating and small position noise.
        # A real car needs a LiDAR clustering/object-tracking stage for this input.
        result = []
        for other in self.agents:
            if other is agent or other.crashed or other.finish_time is not None:
                continue
            dx, dy = other.state.x - agent.state.x, other.state.y - agent.state.y
            distance = math.hypot(dx, dy)
            if distance < 4.0:
                result.append((other.state.x + self._rng.normal(0, 0.025),
                               other.state.y + self._rng.normal(0, 0.025),
                               math.hypot(self.vehicle.length_m, self.vehicle.width_m) * 0.43))
        return result

    def _race_lane_target(self, agent: RaceAgent, opponents) -> float:
        """Choose a temporary passing/avoidance lane around nearby race cars.

        The grid columns are only starting positions. This shared supervisor lets
        cars return to the same centreline when clear and move laterally when a
        competitor occupies the near-forward corridor; it avoids permanent private
        racing lines for each algorithm.
        """
        max_offset = max(0.0, self.track.width / 2.0 - self.vehicle.width_m / 2.0 - 0.08)
        if max_offset < 0.12:
            return 0.0
        near_laterals = []
        for ox, oy, _ in opponents:
            dx, dy = ox - agent.state.x, oy - agent.state.y
            local_x = math.cos(agent.state.yaw) * dx + math.sin(agent.state.yaw) * dy
            distance = math.hypot(dx, dy)
            if -0.45 <= local_x <= 2.7 and distance <= 3.0:
                near_laterals.append(self.track.project(ox, oy).lateral)
        if not near_laterals:
            return 0.0
        current = float(np.clip(agent.lane_offset_m, -max_offset, max_offset))
        candidates = [-max_offset, -0.5 * max_offset, 0.0,
                      0.5 * max_offset, max_offset, current]
        # Maximise clearance from nearby cars while mildly preferring the centre
        # of the track. The shared layer is identical for every controller.
        def score(candidate):
            separation = min(abs(candidate - lateral) for lateral in near_laterals)
            centre_penalty = 0.18 * abs(candidate)
            change_penalty = 0.035 * abs(candidate - current)
            return separation - centre_penalty - change_penalty
        return float(max(candidates, key=score))

    def _update_controls(self):
        for agent in self.agents:
            if self.time < self.config.start_delay_s:
                agent.command = ControlCommand(0.0, 0.0)
                continue
            if agent.crashed or agent.finish_time is not None:
                continue
            if self.time - agent.last_control_time + 1e-9 < self.config.control_period:
                continue
            pose = agent.slam.pose if self.config.pose_source == "slam" else agent.state
            proj = self.track.project(agent.state.x, agent.state.y)
            opponents = self._opponent_observations(agent)
            desired_lane = self._race_lane_target(agent, opponents)
            # Slew the shared passing offset instead of teleporting the target line.
            agent.lane_offset_m += float(np.clip(desired_lane - agent.lane_offset_m, -0.055, 0.055))
            obs = Observation(
                x=pose.x, y=pose.y, yaw=pose.yaw,
                speed=agent.measured_speed,
                lidar_angles=agent.latest_angles,
                lidar_ranges=agent.latest_ranges,
                opponents=opponents,
                sim_time=self.time,
                track_progress_m=proj.s,
                lane_offset_m=agent.lane_offset_m,
            )
            try:
                command = agent.controller.control(obs)
                # Shared time-to-stop safety supervisor. It brakes for a simulated
                # car directly ahead; real hardware requires object tracking from LiDAR.
                safe_target = command.target_speed_m_s
                safe_steering = command.steering_rad
                for ox, oy, radius in obs.opponents:
                    dx, dy = ox - agent.state.x, oy - agent.state.y
                    local_x = math.cos(agent.state.yaw) * dx + math.sin(agent.state.yaw) * dy
                    local_y = -math.sin(agent.state.yaw) * dx + math.cos(agent.state.yaw) * dy
                    distance = math.hypot(dx, dy)
                    # Shared race rule: make a modest steering move away from a
                    # nearby opponent, and apply braking when that opponent is
                    # occupying the forward stopping corridor. This is not a
                    # replacement for LiDAR clustering in a real car.
                    if 0.05 < distance < 0.36 and abs(local_y) > 0.14:
                        side = math.copysign(1.0, local_y)
                        proximity = (0.36 - distance) / 0.31
                        safe_steering -= side * 0.28 * proximity
                    if 0.15 < local_x < 2.8 and abs(local_y) < 0.70:  # was 0.0: rounding noise on a side-by-side grid
                        safe_gap = max(0.0, local_x - (radius + 0.30))
                        safe_speed = math.sqrt(max(0.0,
                                                   2.0 * self.vehicle.max_brake_accel_m_s2 * safe_gap))
                        safe_target = min(safe_target, safe_speed)
                        if local_x < radius + 0.30:
                            safe_target = 0.0
                safe_steering = float(np.clip(safe_steering, -self.vehicle.max_steer_rad,
                                               self.vehicle.max_steer_rad))
                agent.command = ControlCommand(safe_steering, safe_target, command.debug)
            except Exception as exc:
                self._record_magnetic_failure(
                    agent, "controller_exception", f"controller error: {exc}",
                    {"exception_type": type(exc).__name__},
                )
                self._record_crash_snapshot(
                    agent, "controller_exception", f"controller error: {exc}",
                    {"exception_type": type(exc).__name__},
                )
                agent.crashed = True
                agent.crash_reason = f"controller error: {exc}"
                agent.state.speed = 0.0
                continue
            agent.last_control_time = self.time

    def _integrate_car(self, agent: RaceAgent):
        dt = self.config.dt
        p = self.vehicle
        st = agent.state
        # MG995 command -> rack-and-pinion steering is represented as a road-wheel angle.
        steer_target = float(np.clip(agent.command.steering_rad,
                                     -p.max_steer_rad, p.max_steer_rad))
        max_steer_change = p.servo_rate_rad_s * dt
        st.steering += float(np.clip(steer_target - st.steering,
                                     -max_steer_change, max_steer_change))

        v = max(0.0, st.speed)
        requested_speed = float(np.clip(agent.command.target_speed_m_s,
                                         0.0, p.max_speed_m_s))
        # Planar bicycle approximation with a tyre friction circle. On a flat
        # road N=m*g; the resultant tyre force cannot exceed mu*N. This is a
        # no-large-sideslip model, not a Pacejka/dynamic tyre model.
        curvature_request = math.tan(st.steering) / p.wheelbase_m
        normal_force = p.mass_kg * p.gravity_m_s2
        max_tire_force = p.tire_friction_mu * normal_force
        grip_accel = max_tire_force / p.mass_kg
        lateral_accel_request = v * v * abs(curvature_request)
        if lateral_accel_request > grip_accel and v > 0.10:
            # Saturate requested curvature at the available lateral grip.
            curvature = math.copysign(grip_accel / max(v * v, 1e-6), curvature_request)
        else:
            curvature = curvature_request
        lateral_accel = v * v * abs(curvature)
        available_longitudinal = math.sqrt(max(0.0, grip_accel * grip_accel - lateral_accel * lateral_accel))

        rolling_force = p.rolling_resistance * normal_force if v > 0.01 else 0.0
        aero_force = 0.5 * p.air_density_kg_m3 * p.drag_area_m2 * v * v
        resistance_accel = (rolling_force + aero_force) / p.mass_kg if v > 0.01 else 0.0

        # Brushed-DC drive is represented as a calibrated longitudinal force
        # command. The 7.4 V field is metadata: without motor R, Ke, Kt, gear
        # ratio and loaded RPM, an electrical motor model would be fabricated.
        # A feed-forward term balances the modelled road load while accelerating
        # toward or holding a higher speed setpoint. Braking requests do not get
        # this feed-forward term.
        resistance_feedforward = resistance_accel if requested_speed >= v - 1e-3 else 0.0
        drive_accel_request = (p.speed_kp * (requested_speed - v)
                               + resistance_feedforward)
        drive_accel_request = float(np.clip(drive_accel_request,
                                            -p.max_brake_accel_m_s2,
                                            p.max_drive_accel_m_s2))
        tire_accel = float(np.clip(drive_accel_request,
                                   -min(p.max_brake_accel_m_s2, available_longitudinal),
                                   min(p.max_drive_accel_m_s2, available_longitudinal)))

        net_accel = tire_accel - resistance_accel
        v_new = max(0.0, min(p.max_speed_m_s, v + net_accel * dt))
        mean_v = 0.5 * (v + v_new)
        yaw_rate = mean_v * curvature
        yaw_mid = st.yaw + 0.5 * yaw_rate * dt
        st.x += mean_v * math.cos(yaw_mid) * dt
        st.y += mean_v * math.sin(yaw_mid) * dt
        st.yaw = (st.yaw + yaw_rate * dt + np.pi) % (2 * np.pi) - np.pi
        st.speed = v_new
        st.yaw_rate = yaw_rate
        st.travelled += mean_v * dt
        agent.max_speed_seen = max(agent.max_speed_seen, v_new)

        # Pulse timing from two magnets on the rear rim, exactly 180 degrees apart.
        agent.measured_speed = agent.encoder.update(self.time + dt, st.travelled)
        imu = agent.imu.read(yaw_rate, v_new, dt)
        # For pose odometry use exact counted pulse distance (two magnets -> pi*R
        # per pulse); the pulse-timing speed is held for the controller between pulses.
        agent.odom_distance_since_scan += agent.encoder.distance_increment
        agent.odom_yaw_since_scan += imu.gyro_z_rad_s * dt

    def _cars_overlap(self, a: VehicleState, b: VehicleState) -> bool:
        """2D oriented-box collision test using the four rectangle axes."""
        half_l, half_w = self.vehicle.length_m / 2.0, self.vehicle.width_m / 2.0
        axes = [
            np.array([math.cos(a.yaw), math.sin(a.yaw)]),
            np.array([-math.sin(a.yaw), math.cos(a.yaw)]),
            np.array([math.cos(b.yaw), math.sin(b.yaw)]),
            np.array([-math.sin(b.yaw), math.cos(b.yaw)]),
        ]
        delta = np.array([b.x - a.x, b.y - a.y])
        for axis in axes:
            ra = half_l * abs(float(np.dot(axis, axes[0]))) + half_w * abs(float(np.dot(axis, axes[1])))
            rb = half_l * abs(float(np.dot(axis, axes[2]))) + half_w * abs(float(np.dot(axis, axes[3])))
            if abs(float(np.dot(delta, axis))) >= ra + rb:
                return False
        return True

    def leaderboard(self):
        """Current race order: finished first by finish time, then laps/progress."""
        return sorted(self.agents, key=lambda a: (
            0 if a.finish_time is not None else 1,
            a.finish_time if a.finish_time is not None else 0.0,
            -a.laps,
            -a.progress_m,
        ))

    def _post_field_clear_stall_context(self, agent: RaceAgent) -> dict:
        """Describe whether every opponent is done and the stalled car is unobstructed.

        Finished and crashed racers are included in the clearance check because
        their stationary bodies can still block the remaining car physically.
        A solo race has no opponents, so the all-opponents-done and clear checks
        are both true by definition.
        """
        other_statuses = []
        blocking_racers = []
        nearest_distance = None
        for other in self.agents:
            if other is agent:
                continue
            distance = math.hypot(other.state.x - agent.state.x,
                                  other.state.y - agent.state.y)
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
            if other.crashed:
                status = "crashed"
            elif other.finish_time is not None:
                status = "finished"
            else:
                status = "racing"
            other_statuses.append({
                "racer": other.label,
                "status": status,
                "distance_m": round(distance, 3),
            })
            if distance < self.config.stall_traffic_clearance_m:
                blocking_racers.append(other.label)

        all_other_racers_terminal = all(
            item["status"] in ("finished", "crashed") for item in other_statuses
        )
        traffic_clear = not blocking_racers
        return {
            "all_other_racers_terminal": all_other_racers_terminal,
            "other_racers": other_statuses,
            "traffic_clear": traffic_clear,
            "traffic_clearance_threshold_m": self.config.stall_traffic_clearance_m,
            "nearest_other_racer_distance_m": (
                round(nearest_distance, 3) if nearest_distance is not None else None
            ),
            "blocking_racers": blocking_racers,
        }

    def _update_post_field_clear_stall(self, agent: RaceAgent) -> None:
        """Crash a stationary car only after the rest of the field is done and clear."""
        if agent.crashed or agent.finish_time is not None:
            return
        if self.time < self.config.start_delay_s:
            agent.stall_time_s = 0.0
            return

        context = self._post_field_clear_stall_context(agent)
        field_is_done_and_clear = (
            context["all_other_racers_terminal"] and context["traffic_clear"]
        )
        stationary = agent.state.speed < self.config.stall_speed_threshold_m_s

        # Do not start the timer while opponents are still racing or a finished/
        # crashed vehicle remains close enough to obstruct this car.
        if field_is_done_and_clear and stationary:
            agent.stall_time_s += self.config.dt
        else:
            agent.stall_time_s = 0.0

        if agent.stall_time_s < self.config.stall_timeout_s:
            return

        stall_details = {
            **context,
            "stall_duration_s": round(agent.stall_time_s, 3),
            "stall_timeout_s": self.config.stall_timeout_s,
            "stationary_speed_m_s": round(agent.state.speed, 4),
            "stationary_speed_threshold_m_s": self.config.stall_speed_threshold_m_s,
            "requested_speed_m_s": round(agent.command.target_speed_m_s, 3),
            "stall_rule": "all other racers terminal + traffic clear + stationary timeout",
        }
        stall_reason = (
            f"car remained below {self.config.stall_speed_threshold_m_s:.2f} m/s for "
            f"{self.config.stall_timeout_s:.1f} seconds after all other racers were "
            "finished or crashed and nearby traffic was clear"
        )
        self._record_magnetic_failure(
            agent, "post_field_clear_stall", stall_reason, stall_details
        )
        self._record_crash_snapshot(
            agent, "post_field_clear_stall", stall_reason, stall_details
        )
        agent.crashed = True
        agent.crash_reason = "stalled after field cleared"
        agent.state.speed = 0.0

    def _update_group_deadlock_stall(self) -> None:
        """Crash all remaining racers if the entire active field is stationary.

        The individual post-field-clear rule cannot resolve a circular wait: each
        stationary car sees the others as still racing. If every unfinished car
        has independently remained below the speed threshold for the full timeout,
        there is no moving traffic left to wait for, so classify the group as a
        deadlock and capture a separate crash event for every participant.
        """
        active = [a for a in self.agents
                  if not a.crashed and a.finish_time is None]
        if len(active) < 2:
            return
        if not all(
            a.state.speed < self.config.stall_speed_threshold_m_s and
            a.stationary_time_s >= self.config.stall_timeout_s
            for a in active
        ):
            return

        group = [{
            "racer": a.label,
            "speed_m_s": round(a.state.speed, 4),
            "stationary_duration_s": round(a.stationary_time_s, 3),
            "laps": a.laps,
            "progress_m": round(a.progress_m, 3),
        } for a in active]
        group_reason = (
            "all remaining racers stayed below "
            f"{self.config.stall_speed_threshold_m_s:.2f} m/s for "
            f"{self.config.stall_timeout_s:.1f} seconds; group deadlock"
        )

        for agent in active:
            other_racers = []
            for other in self.agents:
                if other is agent:
                    continue
                distance = math.hypot(
                    other.state.x - agent.state.x, other.state.y - agent.state.y
                )
                other_racers.append({
                    "racer": other.label,
                    "status": ("crashed" if other.crashed else
                               "finished" if other.finish_time is not None else
                               "stationary_deadlocked"),
                    "distance_m": round(distance, 3),
                })
            details = {
                "stall_rule": (
                    "all remaining active racers stationary continuously for timeout"
                ),
                "group_deadlock": True,
                "all_remaining_active_racers_stationary": True,
                "stationary_group": group,
                "stall_duration_s": round(agent.stationary_time_s, 3),
                "stall_timeout_s": self.config.stall_timeout_s,
                "stationary_speed_m_s": round(agent.state.speed, 4),
                "stationary_speed_threshold_m_s":
                    self.config.stall_speed_threshold_m_s,
                "requested_speed_m_s": round(agent.command.target_speed_m_s, 3),
                "other_racers": other_racers,
            }
            self._record_magnetic_failure(
                agent, "group_deadlock_stall", group_reason, details
            )
            self._record_crash_snapshot(
                agent, "group_deadlock_stall", group_reason, details
            )
            agent.crashed = True
            agent.crash_reason = "stalled in group deadlock"
            agent.state.speed = 0.0

    def _update_individual_stall(self) -> None:
        """Crash any car that has not moved for individual_stall_timeout_s (default 10 s).

        Unlike the post-field-clear rule this does not wait for the other racers, so a
        car that sits still (or is held by the safety supervisor) can never keep a heat
        running forever while the rest of the field has finished.
        """
        limit = self.config.individual_stall_timeout_s
        if limit <= 0.0:
            return
        for agent in self.agents:
            if agent.crashed or agent.finish_time is not None:
                continue
            if agent.stationary_time_s < limit:
                continue
            context = self._post_field_clear_stall_context(agent)
            details = {
                **context,
                "stall_rule": "individual car stationary for the stall limit",
                "stall_duration_s": round(agent.stationary_time_s, 3),
                "stall_timeout_s": limit,
                "stationary_speed_m_s": round(agent.state.speed, 4),
                "stationary_speed_threshold_m_s": self.config.stall_speed_threshold_m_s,
                "requested_speed_m_s": round(agent.command.target_speed_m_s, 3),
            }
            reason = (f"car stayed below {self.config.stall_speed_threshold_m_s:.2f} m/s "
                      f"for {limit:.0f} seconds (stall = crash)")
            self._record_magnetic_failure(agent, "individual_stall", reason, details)
            self._record_crash_snapshot(agent, "individual_stall", reason, details)
            agent.crashed = True
            agent.crash_reason = f"stalled for {limit:.0f} s"
            agent.state.speed = 0.0

    def _update_progress_and_collisions(self):
        for agent in self.agents:
            if agent.crashed or agent.finish_time is not None:
                continue
            # Track continuous standstill independently of the post-field-clear
            # timer. This is needed to detect a group deadlock where several cars
            # are all waiting for one another to become terminal.
            if (self.time >= self.config.start_delay_s and
                    agent.state.speed < self.config.stall_speed_threshold_m_s):
                agent.stationary_time_s += self.config.dt
            else:
                agent.stationary_time_s = 0.0
            p = self.track.project(agent.state.x, agent.state.y)
            ds = p.s - agent.previous_s
            crossed_start = agent.previous_s > self.track.length - 0.25 and p.s < 0.25
            if ds < -0.5 * self.track.length:
                ds += self.track.length
            elif ds > 0.5 * self.track.length:
                ds -= self.track.length
            agent.progress_m = max(0.0, agent.progress_m + ds)
            agent.previous_s = p.s
            if self.time >= self.config.start_delay_s and crossed_start:
                if agent.has_crossed_start_line:
                    agent.laps += 1
                else:
                    # A car in a rear grid row must first pass the start line;
                    # that is the start of its first lap, not a completed lap.
                    agent.has_crossed_start_line = True
            agent.trajectory.append((agent.state.x, agent.state.y))
            if not self.track.vehicle_inside(agent.state.x, agent.state.y,
                                             agent.state.yaw, self.vehicle.length_m,
                                             self.vehicle.width_m):
                self._record_magnetic_failure(
                    agent, "track_boundary_contact", "track boundary contact"
                )
                self._record_crash_snapshot(
                    agent, "track_boundary_contact", "track boundary contact"
                )
                agent.crashed = True
                agent.crash_reason = "track boundary contact"
                agent.state.speed = 0.0
            elif agent.laps >= self.config.target_laps:
                agent.finish_time = max(0.0, self.time - self.config.start_delay_s)
                agent.state.speed = 0.0

            # A stationary racer is not penalised while other competitors are
            # still on track or another stopped car is physically close. Once
            # the field is terminal and the local traffic-clearance zone is open,
            # a persistent stall becomes a crash for every controller.
            self._update_post_field_clear_stall(agent)

        # Oriented-rectangle separating-axis test (SAT), rather than overlapping
        # enclosing circles. This avoids false contacts for parallel grid cars.
        for i, a in enumerate(self.agents):
            if a.crashed or a.finish_time is not None:
                continue
            for b in self.agents[i + 1:]:
                if b.crashed or b.finish_time is not None:
                    continue
                if self._cars_overlap(a.state, b.state):
                    self._record_magnetic_failure(
                        a, "car_to_car_collision", "car-to-car collision",
                        {"other_racer": b.label},
                    )
                    self._record_magnetic_failure(
                        b, "car_to_car_collision", "car-to-car collision",
                        {"other_racer": a.label},
                    )
                    self._record_crash_snapshot(
                        a, "car_to_car_collision", "car-to-car collision",
                        {"other_racer": b.label},
                    )
                    self._record_crash_snapshot(
                        b, "car_to_car_collision", "car-to-car collision",
                        {"other_racer": a.label},
                    )
                    a.crashed = b.crashed = True
                    a.crash_reason = b.crash_reason = "car-to-car collision"
                    a.state.speed = b.state.speed = 0.0

        self._update_individual_stall()
        self._update_group_deadlock_stall()

    def step(self):
        if self.done:
            return
        self._update_controls()
        for agent in self.agents:
            if not agent.crashed and agent.finish_time is None:
                self._integrate_car(agent)
        self.time += self.config.dt
        self._update_progress_and_collisions()
        self._update_lidar()
        active = [a for a in self.agents if not a.crashed and a.finish_time is None]
        if not active:
            self.done = True
            self.race_reason = "all cars finished or stopped"
        elif self.time >= self.config.max_time_s:
            for agent in active:
                self._record_magnetic_failure(
                    agent, "time_limit_nonfinish",
                    "race time limit reached before this racer finished",
                    {"target_laps": self.config.target_laps,
                     "completed_laps": agent.laps},
                )
            self.done = True
            self.race_reason = "time limit"

    def run(self, realtime: bool = False):
        while not self.done:
            start = time.perf_counter()
            self.step()
            if realtime:
                remaining = self.config.dt - (time.perf_counter() - start)
                if remaining > 0:
                    time.sleep(remaining)
        return self.results()

    def results(self):
        rows = []
        for a in self.agents:
            rows.append({
                "algorithm": a.label,
                "finished": a.finish_time is not None,
                "finish_time_s": a.finish_time,
                "laps": min(a.laps, self.config.target_laps),
                "progress_m": a.progress_m,
                "max_speed_m_s": a.max_speed_seen,
                "crashed": a.crashed,
                "reason": a.crash_reason,
                "magnetic_failure_logged": a.failure_logged,
                "slam_scans": a.slam.scan_count,
            })
        rows.sort(key=lambda r: (0, r["finish_time_s"]) if r["finished"] else
                  (1, 0.0 if r["crashed"] else -r["progress_m"]))
        return rows
