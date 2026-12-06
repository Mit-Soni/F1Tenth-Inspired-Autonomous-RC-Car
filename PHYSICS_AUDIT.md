# Simulator assumptions and limits

The simulator uses a 2D bicycle model. I added some basic physical limits, but it is not a full model of the real RC car.

## Relationships used in the simulator

- Bicycle-model curvature: `tan(road_wheel_angle) / wheelbase`.
- Yaw rate: `speed * curvature`.
- Normal load on a flat track: `N = m*g`.
- Tyre force is limited using `mu*N` and a friction-circle calculation.
- Rolling resistance is approximated as `Crr*N`.
- Aerodynamic drag is approximated as `0.5*rho*CdA*v^2`.
- Steering follows the commanded angle with a rate limit and a maximum angle.
- Car-to-car contact uses 2D oriented rectangles. Track contact is checked using the four car corners.
- Two wheel magnets 180 degrees apart give one Hall-sensor pulse per half wheel revolution. The distance per pulse is `pi*wheel_radius`.

## Settings based on the current car setup

- Supply-voltage metadata: 7.4 V.
- Maximum simulated ground speed: 5.0 m/s for each controller.
- Rear-wheel radius in the configuration: 0.05 m. This is an estimate and should be measured.

The 5.0 m/s value is a speed limit chosen for the simulation. It is not calculated from the 7.4 V motor. The motor's winding resistance, motor constants, no-load speed, stall current, gearbox ratio and driver limits are not available, so the simulator does not calculate real motor current or torque.

The acceleration and braking limits are also estimates. They need to be measured on the physical car.

## What the model does not include

- Detailed tyre slip, cornering stiffness or transient tyre behaviour.
- Load transfer, suspension movement, chassis roll or wheel lift.
- Track slope, banking or bumps.
- Motor torque/current behaviour, PWM, battery sag, BMS cut-off, driver heating or gearbox backlash.
- Real steering-servo electrical behaviour. The servo is represented by a steering rate limit.
- Real LiDAR detection and tracking of other cars. The simulator gives controllers the other cars' approximate positions.
- LiDAR reflectivity, multiple returns, scan distortion or dropped packets.
- Full SLAM with loop closure or global relocalisation. The mapper starts from a known pose and uses simulated static-wall scans. Ground-truth mode uses the simulator's exact pose; SLAM mode uses its estimate.

## Measurements needed on the physical car

Before using the simulation to predict the real car, these values should be measured:

1. Car mass, dimensions, wheelbase and loaded wheel radius.
2. Maximum speed with the actual battery, motor, gearbox and driver.
3. Acceleration and braking on a straight track.
4. Steering range and servo response rate.
5. Tyre grip on the surface being used.
6. Motor resistance, motor constants, gear ratio and current limits if an electrical motor model is added.

The simulation is useful for comparing controller logic using the same assumptions. It does not prove real-car speed, safety or reliability.
