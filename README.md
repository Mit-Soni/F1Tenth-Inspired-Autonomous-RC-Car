# F1TENTH-Inspired Autonomous RC Car

A low-cost autonomous RC-car development project combining a custom navigation/controller concept, a Python racing simulator, and an experimental hardware platform.

## Project overview

The project explores autonomous path following and obstacle-aware steering for a small RC vehicle. The software work includes a local 2D top-view racing simulator for comparing controller families on editable closed-loop tracks.

## Navigation and control

The custom virtual-field controller represents the desired path and nearby hazards through attractive and repulsive field components. It combines these components as vectors to determine a steering direction and target speed. The field model is a mathematical navigation method; it does not use physical magnets.

The simulator includes independently implemented controller families for comparison:

- Pure Pursuit
- Stanley
- MPC-Lite (a compact sampled finite-horizon steering search, not a full nonlinear MPC solver)
- Wall Following
- Follow-the-Gap
- A Pure Pursuit / virtual-field hybrid
- The virtual-field controller

The simulator is an independently written Python learning environment. It is not the official F1TENTH Gym or ROS simulator.

## Hardware platform

The physical RC-car platform has been assembled and integrated with the following components, as of the current development stage:

- YDLIDAR X4 Pro 2D LiDAR
- MPU6050 IMU
- Hall-effect wheel-speed sensing
- Rear drive motor and motor driver
- Servo-based steering actuation

Physical autonomous track validation is still pending. The current blocker is excessive drive-motor current triggering the battery management system (BMS); the hardware has not yet been validated in an autonomous race.

## Simulation scope and limitations

The simulator uses a simplified 2D kinematic bicycle model. It includes modelled steering limits, a friction bound, rolling resistance, aerodynamic drag approximations, LiDAR ray casting, and a local educational scan-matching / occupancy-grid mapping implementation.

It does not model full tyre dynamics, load transfer, suspension, actual motor torque-current behaviour, battery voltage sag, BMS protection, or real LiDAR object tracking. SLAM mode uses a simplified local scan-matching implementation with a known initial pose and synthetic static-wall returns. Simulation results should therefore be interpreted as controller comparisons under the stated assumptions, not as validated physical vehicle performance.

## Repository contents

The source code, track configurations, tests, benchmark logs, and validation notes will be added and organized in subsequent commits. The project documentation will distinguish simulated results from physical hardware testing.

## Current status

- Custom virtual-field navigation/controller concept: implemented in simulation
- Multiple baseline controllers: included in the simulator
- Physical sensors and actuators: integrated on the RC platform
- Autonomous physical track testing: pending

