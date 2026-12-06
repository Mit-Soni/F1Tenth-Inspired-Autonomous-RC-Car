"""Virtual Magnetic-Field Controller for an autonomous racing car.

Concept preserved from the magnetic-field design:
- Treat the car as a virtual north pole.
- Virtual north poles repel the car; virtual south poles attract it.
- Track walls and other cars create repulsive fields.
- A forward field, aligned with the track tangent, acts like a virtual
  solenoid/boost that encourages progress along the loop.

This is a software guidance algorithm. It does not create physical magnetic
forces; the returned steering angle and target speed must be sent to a vehicle
simulator or a suitable low-level motor/steering controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin
from typing import Iterable, Sequence, Tuple

Vector2 = Tuple[float, float]


@dataclass(frozen=True)
class Magnet:
    """One virtual pole belonging to a magnetic ring or track segment.

    polarity = +1: north pole (repels the north-pole car)
    polarity = -1: south pole (attracts the north-pole car)

    A ring can be represented by several Magnet points placed around it.
    """

    x: float
    y: float
    polarity: int
    strength: float = 1.0


@dataclass(frozen=True)
class WallSegment:
    """A straight track-wall segment, represented by its two endpoints."""

    x1: float
    y1: float
    x2: float
    y2: float
    strength: float = 1.0


@dataclass(frozen=True)
class Opponent:
    """The estimated position of another car that should be kept at a distance."""

    x: float
    y: float
    strength: float = 1.0


@dataclass(frozen=True)
class CarState:
    """Current estimated car pose and speed in world coordinates."""

    x: float
    y: float
    heading: float  # radians; 0 points along +x
    speed: float = 0.0


@dataclass(frozen=True)
class MagneticCommand:
    """Controller output plus force components useful for debugging/plotting."""

    steering_angle: float  # radians; positive means a left turn in the usual x-y frame
    target_speed: float    # m/s
    force_x: float
    force_y: float
    magnetic_force: Vector2
    wall_force: Vector2
    opponent_force: Vector2
    forward_force: Vector2


@dataclass(frozen=True)
class MagneticConfig:
    """Controller gains and limits; distances are metres and angles are radians."""

    magnetic_gain: float = 1.0
    wall_repulsion_gain: float = 2.5
    opponent_repulsion_gain: float = 3.0
    wall_influence_distance: float = 0.90
    opponent_influence_distance: float = 1.50
    forward_field_strength: float = 0.80
    steering_gain: float = 1.80
    max_steering_angle: float = 0.523599  # 30 degrees
    base_speed: float = 1.0
    min_speed: float = 0.25
    max_speed: float = 2.0
    speed_gain: float = 0.25
    wall_slow_gain: float = 0.12
    opponent_slow_gain: float = 0.18
    lateral_field_slow_gain: float = 0.08
    minimum_distance: float = 0.05
    # FIX 1: Plummer softening length (m) for the pole field. Poles are spaced
    # ~0.55 m apart; with a 0.05 m core the field of a pole the car drives past
    # is a violent spike. A softening length >= the pole spacing makes the sum
    # of discrete poles behave like a smooth line magnet along the centreline.
    pole_softening: float = 0.60
    # FIX 2: bounded opponent field, faded in with speed (no steering slam
    # when two cars sit side by side on a standing start).
    opponent_force_cap: float = 0.50
    opponent_fade_start_speed: float = 0.30
    opponent_fade_full_speed: float = 1.50


class MagneticFieldController:
    """Combine magnetic attraction, wall/opponent repulsion and forward guidance."""

    def __init__(self, config: MagneticConfig | None = None) -> None:
        self.config = config or MagneticConfig()

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        """Keep a steering/speed command inside the actuator's allowed range."""
        return max(low, min(high, value))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Convert heading error to the shortest signed turn in the range [-pi, pi]."""
        return (angle + pi) % (2.0 * pi) - pi

    @staticmethod
    def _closest_point_on_segment(
        px: float, py: float, wall: WallSegment
    ) -> Vector2:
        """Find the nearest point on a wall segment to the car's current position."""
        dx = wall.x2 - wall.x1
        dy = wall.y2 - wall.y1
        length_squared = dx * dx + dy * dy
        if length_squared <= 1e-12:
            return wall.x1, wall.y1
        t = ((px - wall.x1) * dx + (py - wall.y1) * dy) / length_squared
        t = max(0.0, min(1.0, t))
        return wall.x1 + t * dx, wall.y1 + t * dy

    def compute_magnetic_ring_force(
        self, car: CarState, magnets: Iterable[Magnet]
    ) -> Vector2:
        """Calculate the net virtual force from magnetic poles around the loop.

        For the car, a north pole is repelled by virtual north poles and pulled
        toward virtual south poles. The inverse-square force magnitude is
        represented by displacement / distance**3, then summed over all poles.
        """
        fx = 0.0
        fy = 0.0
        cfg = self.config

        for magnet in magnets:
            dx = car.x - magnet.x  # points from the magnet toward the car
            dy = car.y - magnet.y
            # Softened (Plummer) inverse-square law: smooth near the pole.
            soft_distance = (dx * dx + dy * dy + cfg.pole_softening ** 2) ** 0.5
            scale = (
                cfg.magnetic_gain * magnet.strength * magnet.polarity
                / (soft_distance ** 3)
            )
            fx += scale * dx
            fy += scale * dy

        return fx, fy

    def compute_wall_repulsion(
        self, car: CarState, walls: Iterable[WallSegment]
    ) -> Vector2:
        """Push the car away from nearby track boundaries.

        Each wall contributes force away from its nearest point, but only when
        the car is inside the configured wall-influence distance. This discourages
        wall contact without changing the track geometry itself.
        """
        fx = 0.0
        fy = 0.0
        cfg = self.config

        for wall in walls:
            qx, qy = self._closest_point_on_segment(car.x, car.y, wall)
            dx = car.x - qx
            dy = car.y - qy
            raw_distance = hypot(dx, dy)
            if raw_distance >= cfg.wall_influence_distance:
                continue

            # At exactly the wall, use a perpendicular to the segment as a
            # deterministic escape direction to avoid division by zero.
            if raw_distance < cfg.minimum_distance:
                wx = wall.x2 - wall.x1
                wy = wall.y2 - wall.y1
                normal_length = hypot(wx, wy)
                if normal_length < 1e-12:
                    dx, dy = 1.0, 0.0
                else:
                    dx, dy = -wy / normal_length, wx / normal_length
                distance = cfg.minimum_distance
            else:
                distance = raw_distance

            scale = (
                cfg.wall_repulsion_gain * wall.strength / (distance ** 3)
            )
            fx += scale * dx
            fy += scale * dy

        return fx, fy

    def compute_opponent_repulsion(
        self, car: CarState, opponents: Iterable[Opponent]
    ) -> Vector2:
        """Steer the car away from nearby opponent cars.

        Opponents behave like repulsive virtual poles: as the gap closes, their
        repulsive contribution grows rapidly, encouraging separation.
        """
        fx = 0.0
        fy = 0.0
        cfg = self.config

        for opponent in opponents:
            dx = car.x - opponent.x
            dy = car.y - opponent.y
            raw_distance = hypot(dx, dy)
            if raw_distance >= cfg.opponent_influence_distance:
                continue

            distance = max(raw_distance, cfg.minimum_distance)
            scale = (
                cfg.opponent_repulsion_gain * opponent.strength
                / (distance ** 3)
            )
            fx += scale * dx
            fy += scale * dy

            # If both cars have the same estimated position, choose a stable
            # fallback direction so the controller still produces a finite force.
            if raw_distance < cfg.minimum_distance:
                fx += cfg.opponent_repulsion_gain / (cfg.minimum_distance ** 2)

        magnitude = hypot(fx, fy)
        if magnitude > cfg.opponent_force_cap:
            fx *= cfg.opponent_force_cap / magnitude
            fy *= cfg.opponent_force_cap / magnitude
        span = max(cfg.opponent_fade_full_speed - cfg.opponent_fade_start_speed, 1e-6)
        fade = self._clamp((car.speed - cfg.opponent_fade_start_speed) / span, 0.0, 1.0)
        return fx * fade, fy * fade

    def compute_forward_field(self, track_heading: float) -> Vector2:
        """Create the virtual solenoid-like field that urges the car along the loop.

        The supplied track heading is the local direction of travel. This field
        biases the resultant magnetic force forward; it is not physical propulsion.
        """
        strength = self.config.forward_field_strength
        return strength * cos(track_heading), strength * sin(track_heading)

    def compute_command(
        self,
        car: CarState,
        magnets: Sequence[Magnet],
        walls: Sequence[WallSegment],
        opponents: Sequence[Opponent] = (),
        track_heading: float | None = None,
    ) -> MagneticCommand:
        """Return steering and speed commands for the car at this instant.

        The car follows the direction of the combined virtual field. Repulsion
        bends its heading away from walls/opponents; the forward field encourages
        progress around the circuit. Speed is reduced when sideways field demand
        or nearby hazards become large, and both outputs are clamped to limits.
        """
        cfg = self.config
        if track_heading is None:
            track_heading = car.heading

        magnetic_force = self.compute_magnetic_ring_force(car, magnets)
        wall_force = self.compute_wall_repulsion(car, walls)
        opponent_force = self.compute_opponent_repulsion(car, opponents)
        forward_force = self.compute_forward_field(track_heading)

        total_fx = magnetic_force[0] + wall_force[0] + opponent_force[0] + forward_force[0]
        total_fy = magnetic_force[1] + wall_force[1] + opponent_force[1] + forward_force[1]

        if hypot(total_fx, total_fy) <= 1e-12:
            desired_heading = track_heading
        else:
            desired_heading = atan2(total_fy, total_fx)

        heading_error = self._wrap_angle(desired_heading - car.heading)
        steering = self._clamp(
            cfg.steering_gain * heading_error,
            -cfg.max_steering_angle,
            cfg.max_steering_angle,
        )

        # The forward field and the part of the magnetic field along the loop
        # can raise the target speed. Large lateral corrections and nearby hazards
        # lower it so the car does not charge into a tight turn or another car.
        tx = cos(track_heading)
        ty = sin(track_heading)
        forward_drive = (
            (magnetic_force[0] + forward_force[0]) * tx
            + (magnetic_force[1] + forward_force[1]) * ty
        )
        lateral_field = abs(
            -(magnetic_force[0] + forward_force[0]) * ty
            + (magnetic_force[1] + forward_force[1]) * tx
        )
        wall_level = hypot(*wall_force)
        opponent_level = hypot(*opponent_force)

        target_speed = (
            cfg.base_speed
            + cfg.speed_gain * max(0.0, forward_drive)
            - cfg.lateral_field_slow_gain * lateral_field
            - cfg.wall_slow_gain * wall_level
            - cfg.opponent_slow_gain * opponent_level
        )
        target_speed = self._clamp(target_speed, cfg.min_speed, cfg.max_speed)

        return MagneticCommand(
            steering_angle=steering,
            target_speed=target_speed,
            force_x=total_fx,
            force_y=total_fy,
            magnetic_force=magnetic_force,
            wall_force=wall_force,
            opponent_force=opponent_force,
            forward_force=forward_force,
        )


def magnetic_car_control(
    car: CarState,
    magnets: Sequence[Magnet],
    walls: Sequence[WallSegment],
    opponents: Sequence[Opponent] = (),
    track_heading: float | None = None,
    config: MagneticConfig | None = None,
) -> MagneticCommand:
    """Convenience function: calculate the next magnetic control command for the car.

    Call this once per simulation/control update with the newest car pose,
    nearby wall segments, virtual magnet poles and opponent positions. Apply the
    returned steering_angle and target_speed through the simulator or low-level
    vehicle interface.
    """
    controller = MagneticFieldController(config)
    return controller.compute_command(
        car=car,
        magnets=magnets,
        walls=walls,
        opponents=opponents,
        track_heading=track_heading,
    )


def _smoke_test() -> None:
    """Run a tiny example to check that the controller returns finite commands."""
    car = CarState(x=0.0, y=0.0, heading=0.0, speed=0.5)
    magnets = [
        Magnet(x=1.5, y=0.0, polarity=-1, strength=1.0),  # south: pull car forward
        Magnet(x=-0.8, y=0.0, polarity=+1, strength=0.8), # north: push car forward
    ]
    walls = [
        WallSegment(x1=-2.0, y1=0.8, x2=2.0, y2=0.8),
        WallSegment(x1=-2.0, y1=-0.8, x2=2.0, y2=-0.8),
    ]
    command = magnetic_car_control(
        car=car,
        magnets=magnets,
        walls=walls,
        opponents=[],
        track_heading=0.0,
    )
    assert -pi / 2 <= command.steering_angle <= pi / 2
    assert command.target_speed > 0.0
    print("Magnetic controller smoke test passed.")
    print(f"Steering: {command.steering_angle:.4f} rad")
    print(f"Target speed: {command.target_speed:.3f} m/s")
    print(f"Net field: ({command.force_x:.3f}, {command.force_y:.3f})")


if __name__ == "__main__":
    _smoke_test()
