from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class IMUReading:
    gyro_z_rad_s: float
    accel_x_m_s2: float
    accel_y_m_s2: float


class MPU6050Simulator:
    """6-axis MPU6050-style model: 3-axis gyro + accelerometer, no compass."""
    def __init__(self, seed: int = 1, gyro_bias: float = 0.0015,
                 gyro_noise: float = 0.004, accel_noise: float = 0.035):
        self.rng = np.random.default_rng(seed)
        self.bias = gyro_bias
        self.gyro_noise = gyro_noise
        self.accel_noise = accel_noise
        self.prev_speed = 0.0

    def read(self, yaw_rate: float, speed: float, dt: float) -> IMUReading:
        ax = (speed - self.prev_speed) / max(dt, 1e-6)
        self.prev_speed = speed
        return IMUReading(
            gyro_z_rad_s=float(yaw_rate + self.bias + self.rng.normal(0.0, self.gyro_noise)),
            accel_x_m_s2=float(ax + self.rng.normal(0.0, self.accel_noise)),
            accel_y_m_s2=float(speed * yaw_rate + self.rng.normal(0.0, self.accel_noise)),
        )


class TwoMagnetWheelEncoder:
    """Wheel-speed sensor model with two rim magnets 180 degrees apart.

    One pulse occurs per half revolution. This models pulse timing rather than
    assuming a continuously available encoder count.
    """
    def __init__(self, wheel_radius_m: float = 0.05, magnets_per_rev: int = 2,
                 seed: int = 2, noise_fraction: float = 0.015):
        self.radius = wheel_radius_m
        self.magnets_per_rev = magnets_per_rev
        self.pulse_distance = 2.0 * np.pi * self.radius / self.magnets_per_rev
        self.rng = np.random.default_rng(seed)
        self.noise_fraction = noise_fraction
        self.last_pulse_number = 0
        self.last_pulse_time = 0.0
        self.estimated_speed = 0.0
        self.pulse_count = 0
        self.distance_increment = 0.0

    def update(self, time_s: float, travelled_distance_m: float) -> float:
        self.distance_increment = 0.0
        pulse_number = int(max(0.0, travelled_distance_m) / self.pulse_distance)
        if pulse_number > self.last_pulse_number:
            n_new = pulse_number - self.last_pulse_number
            self.distance_increment = n_new * self.pulse_distance
            pulse_time = max(time_s, self.last_pulse_time + 1e-6)
            elapsed = pulse_time - self.last_pulse_time
            distance = n_new * self.pulse_distance
            self.estimated_speed = distance / max(elapsed, 1e-6)
            self.estimated_speed *= 1.0 + self.rng.normal(0.0, self.noise_fraction)
            self.last_pulse_number = pulse_number
            self.last_pulse_time = pulse_time
            self.pulse_count = pulse_number
        elif time_s - self.last_pulse_time > 0.9:
            self.estimated_speed = 0.0
        return float(max(0.0, self.estimated_speed))
