import unittest
import json
import tempfile
from pathlib import Path
import numpy as np

from racing_sim.track import Track
from racing_sim.slam import OccupancyGridSLAM
from racing_sim.sensors import TwoMagnetWheelEncoder
from racing_sim.lidar import simulate_lidar
from racing_sim.controllers import CONTROLLERS
from racing_sim.simulator import RacingSimulation, SimulationConfig, VehicleParameters, VehicleState
from racing_sim.controllers.base import ControlCommand
from racing_sim.failure_logging import append_magnetic_failure_log


class CoreTests(unittest.TestCase):
    def test_sample_track_is_closed_and_has_positive_length(self):
        track = Track.from_file("tracks/rounded_rect.json")
        self.assertGreater(track.length, 10.0)
        self.assertEqual(track.points.shape[1], 2)

    def test_mpu_rear_wheel_encoder_has_two_pulses_per_revolution(self):
        radius = 0.05
        encoder = TwoMagnetWheelEncoder(radius, magnets_per_rev=2)
        self.assertAlmostEqual(encoder.pulse_distance, np.pi * radius, places=8)

    def test_two_rim_magnets_generate_one_pulse_per_half_revolution(self):
        radius = 0.05
        encoder = TwoMagnetWheelEncoder(radius, magnets_per_rev=2, noise_fraction=0.0)
        pulse = np.pi * radius
        encoder.update(0.50, 1.10 * pulse)
        self.assertEqual(encoder.pulse_count, 1)
        self.assertAlmostEqual(encoder.distance_increment, pulse, places=8)
        self.assertAlmostEqual(encoder.estimated_speed, pulse / 0.50, places=8)
        encoder.update(0.70, 2.10 * pulse)
        self.assertEqual(encoder.pulse_count, 2)
        self.assertAlmostEqual(encoder.distance_increment, pulse, places=8)
        self.assertAlmostEqual(encoder.estimated_speed, pulse / 0.20, places=8)

    def test_lidar_returns_dynamic_scan_and_static_wall_scan(self):
        track = Track.from_file("tracks/rounded_rect.json")
        x, y, yaw, _ = track.point_at(0.0)
        ox = x + 0.65 * np.cos(yaw)
        oy = y + 0.65 * np.sin(yaw)
        angles, full_ranges, wall_ranges = simulate_lidar(
            track, x, y, yaw, other_cars=[(ox, oy, 0.14)],
            beams=360, max_range=10.0, noise_std=0.0, return_wall_only=True,
        )
        front_idx = int(np.argmin(np.abs(angles)))
        self.assertEqual(len(full_ranges), 360)
        self.assertEqual(len(wall_ranges), 360)
        self.assertLess(full_ranges[front_idx], wall_ranges[front_idx])

    def test_slam_inserts_scan_returns(self):
        slam = OccupancyGridSLAM((-2, 2, -2, 2), (0.0, 0.0, 0.0), resolution=0.1, max_range=5.0)
        angles = np.linspace(-np.pi, np.pi, 90, endpoint=False)
        ranges = np.full(90, 2.0)
        slam.update(ranges, angles, 0.0, 0.0)
        self.assertEqual(slam.scan_count, 1)
        self.assertGreater(int(np.count_nonzero(slam.log_odds > 0.5)), 0)

    def test_controller_registry(self):
        for name in ("pure_pursuit", "stanley", "follow_gap", "hybrid", "mpc_lite", "magnetic", "magnetic_assist"):
            self.assertIn(name, CONTROLLERS)


    def test_vehicle_has_common_5_mps_maximum_not_lower_config_cap(self):
        vehicle = VehicleParameters(max_speed_m_s=1.2, min_speed_m_s=0.5)
        self.assertEqual(vehicle.max_speed_m_s, 5.0)
        self.assertEqual(vehicle.min_speed_m_s, 0.0)

    def test_every_controller_uses_same_5_mps_actuator_ceiling(self):
        radius = 40.0
        theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
        track = Track("large radius speed check",
                      np.column_stack((radius * np.cos(theta), radius * np.sin(theta))),
                      width_m=8.0)
        vehicle = VehicleParameters()
        config = SimulationConfig()
        for name, controller_class in CONTROLLERS.items():
            with self.subTest(controller=name):
                controller = controller_class(track, vehicle, config)
                command = controller.clip(0.0, 9.0)
                self.assertEqual(command.target_speed_m_s, 5.0)

    def test_race_grid_is_behind_shared_start_and_stationary_before_green(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(dt=0.02, target_laps=1, start_delay_s=3.0)
        sim = RacingSimulation(track, ["pure_pursuit", "stanley", "magnetic_assist"],
                               VehicleParameters(), config)
        self.assertEqual(len(sim.agents), 3)
        projections = [track.project(a.state.x, a.state.y) for a in sim.agents]
        # All grid rows sit close to, but before, the shared start/finish line.
        for projection in projections:
            distance_to_line = min(projection.s, track.length - projection.s)
            self.assertLess(distance_to_line, 2.0)
            self.assertGreater(projection.s, track.length - 2.0)
        self.assertLess(projections[0].lateral, 0.0)
        self.assertGreater(projections[1].lateral, 0.0)
        self.assertTrue(all(a.state.speed == 0.0 for a in sim.agents))
        for _ in range(20):
            sim.step()
        self.assertTrue(all(a.state.speed == 0.0 for a in sim.agents))

    def test_oriented_rectangle_collision_geometry(self):
        track = Track.from_file("tracks/rounded_rect.json")
        sim = RacingSimulation(track, ["pure_pursuit"], VehicleParameters(),
                               SimulationConfig())
        a = VehicleState(0.0, 0.0, 0.0)
        overlapping = VehicleState(0.0, 0.15, 0.0)
        separated = VehicleState(0.0, 0.30, 0.0)
        self.assertTrue(sim._cars_overlap(a, overlapping))
        self.assertFalse(sim._cars_overlap(a, separated))



    def test_solo_mode_and_magnetic_debug_snapshot(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(target_laps=1, start_delay_s=0.0, race_mode="solo")
        sim = RacingSimulation(track, ["magnetic"], VehicleParameters(), config)
        sim.time = 0.2
        sim._update_controls()
        self.assertEqual(config.race_mode, "solo")
        self.assertIn("magnetic_force_xy", sim.agents[0].command.debug)
        self.assertIn("wall_repulsion_xy", sim.agents[0].command.debug)

    def test_magnetic_failure_captures_surrounding_conditions(self):
        track = Track.from_file("tracks/rounded_rect.json")
        sim = RacingSimulation(track, ["magnetic"], VehicleParameters(),
                               SimulationConfig(target_laps=1, race_mode="solo"))
        agent = sim.agents[0]
        # Force a known off-track state to exercise the real crash/failure path.
        agent.state.x = 100.0
        agent.state.y = 100.0
        sim._update_progress_and_collisions()
        self.assertTrue(agent.crashed)
        self.assertEqual(len(sim.failure_events), 1)
        event = sim.failure_events[0]
        self.assertEqual(event["failure_type"], "track_boundary_contact")
        self.assertIn("track_conditions", event)
        self.assertIn("lidar", event["surroundings"])
        self.assertIn("nearby_racers", event["surroundings"])
        self.assertIn("magnetic_controller_debug", event)

    def test_failure_log_appends_jsonl_records(self):
        track = Track.from_file("tracks/rounded_rect.json")
        sim = RacingSimulation(track, ["magnetic"], VehicleParameters(),
                               SimulationConfig(target_laps=1, race_mode="solo"))
        agent = sim.agents[0]
        agent.state.x = 100.0
        agent.state.y = 100.0
        sim._update_progress_and_collisions()
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "magnetic_failure_log.jsonl"
            count = append_magnetic_failure_log(output, sim)
            self.assertEqual(count, 1)
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["race"]["mode"], "solo")
            self.assertEqual(records[0]["failure"]["racer"], "magnetic")

    def test_stall_is_not_counted_while_another_racer_is_still_racing(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(dt=0.02, target_laps=2, start_delay_s=0.0,
                                  stall_timeout_s=0.10)
        sim = RacingSimulation(track, ["pure_pursuit", "stanley"],
                               VehicleParameters(), config)
        agent, opponent = sim.agents
        agent.state.speed = 0.0
        # Represent the opponent as genuinely moving; an unfinished but also
        # stationary group is handled by the separate group-deadlock rule.
        opponent.state.speed = 0.5
        agent.command = ControlCommand(0.0, 1.0)
        for _ in range(20):
            sim.time += config.dt
            sim._update_progress_and_collisions()
        self.assertFalse(agent.crashed)
        self.assertEqual(agent.stall_time_s, 0.0)

    def test_stall_waits_until_finished_traffic_is_physically_clear(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(dt=0.02, target_laps=2, start_delay_s=0.0,
                                  stall_timeout_s=0.10,
                                  stall_traffic_clearance_m=0.85)
        sim = RacingSimulation(track, ["pure_pursuit", "stanley"],
                               VehicleParameters(), config)
        agent, opponent = sim.agents
        agent.state.speed = 0.0
        agent.command = ControlCommand(0.0, 0.0)
        opponent.finish_time = 1.0
        # A finished car remains a physical obstruction if it is parked close.
        opponent.state.x = agent.state.x + 0.60
        opponent.state.y = agent.state.y
        for _ in range(20):
            sim.time += config.dt
            sim._update_progress_and_collisions()
        self.assertFalse(agent.crashed)
        self.assertEqual(agent.stall_time_s, 0.0)

        # Once the finished car is well clear, the stationary timeout begins.
        opponent.state.x = agent.state.x + 3.0
        for _ in range(10):
            sim.time += config.dt
            sim._update_progress_and_collisions()
            if agent.crashed:
                break
        self.assertTrue(agent.crashed)
        self.assertEqual(agent.crash_reason, "stalled after field cleared")
        self.assertTrue(sim.crash_events)
        event = sim.crash_events[-1]
        self.assertEqual(event["failure_type"], "post_field_clear_stall")
        details = event["details"]["additional_details"]
        self.assertTrue(details["all_other_racers_terminal"])
        self.assertTrue(details["traffic_clear"])
        self.assertGreaterEqual(details["stall_duration_s"], config.stall_timeout_s)

    def test_group_of_stationary_racers_is_crashed_as_deadlock(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(dt=0.02, target_laps=2, start_delay_s=0.0,
                                  stall_timeout_s=0.10,
                                  stall_speed_threshold_m_s=0.08)
        sim = RacingSimulation(
            track, ["pure_pursuit", "wall_follow", "magnetic_assist"],
            VehicleParameters(), config
        )
        # All active racers remain stationary and therefore cannot satisfy the
        # old per-car condition that every opponent must already be terminal.
        for agent in sim.agents:
            agent.state.speed = 0.0
            agent.command = ControlCommand(0.0, 0.0)
        for _ in range(10):
            sim.time += config.dt
            sim._update_progress_and_collisions()
            if all(agent.crashed for agent in sim.agents):
                break
        self.assertTrue(all(agent.crashed for agent in sim.agents))
        self.assertTrue(all(agent.crash_reason == "stalled in group deadlock"
                            for agent in sim.agents))
        self.assertEqual(len(sim.crash_events), 3)
        event = next(e for e in sim.crash_events
                     if e["racer"] == "magnetic_assist")
        self.assertEqual(event["failure_type"], "group_deadlock_stall")
        details = event["details"]["additional_details"]
        self.assertTrue(details["group_deadlock"])
        self.assertTrue(details["all_remaining_active_racers_stationary"])

    def test_solo_stationary_car_is_marked_stalled_after_timeout(self):
        track = Track.from_file("tracks/rounded_rect.json")
        config = SimulationConfig(dt=0.02, target_laps=1, start_delay_s=0.0,
                                  stall_timeout_s=0.08)
        sim = RacingSimulation(track, ["magnetic"], VehicleParameters(), config)
        agent = sim.agents[0]
        agent.state.speed = 0.0
        # A zero speed command must not suppress the post-field-clear failure:
        # with no traffic, a car that never moves is a failed solo run.
        agent.command = ControlCommand(0.0, 0.0)
        for _ in range(10):
            sim.time += config.dt
            sim._update_progress_and_collisions()
            if agent.crashed:
                break
        self.assertTrue(agent.crashed)
        self.assertEqual(agent.crash_reason, "stalled after field cleared")
        self.assertEqual(len(sim.failure_events), 1)
        self.assertEqual(sim.failure_events[0]["failure_type"], "post_field_clear_stall")

    def test_five_mps_setpoint_is_maintainable_against_modelled_road_load(self):
        radius = 40.0
        theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
        track = Track("large radius speed hold", np.column_stack((radius * np.cos(theta),
                                                                   radius * np.sin(theta))),
                      width_m=8.0)
        sim = RacingSimulation(track, ["pure_pursuit"], VehicleParameters(),
                               SimulationConfig(dt=0.02, target_laps=1, max_time_s=5.0))
        agent = sim.agents[0]
        agent.state.speed = 5.0
        agent.command = ControlCommand(steering_rad=0.0, target_speed_m_s=5.0)
        sim._integrate_car(agent)
        self.assertAlmostEqual(agent.state.speed, 5.0, places=6)


if __name__ == "__main__":
    unittest.main()

