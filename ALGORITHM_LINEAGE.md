# Controllers and references

This project is a small Python simulator written for the RC-car work. It is not the official F1TENTH simulator or a ROS implementation of the F1TENTH labs.

## Controllers based on common F1TENTH learning topics

- `wall_follow`: uses two LiDAR measurements to estimate the wall angle and distance, then adjusts steering.
- `follow_gap`: filters nearby LiDAR points and steers toward the widest open gap.
- `slam.py`: uses wheel/gyro odometry and local scan matching to update an occupancy grid. This is a basic learning implementation.
- `pure_pursuit`: selects a look-ahead point on the track centreline and calculates steering using a bicycle model.

These topics are covered in the F1TENTH course material. The relevant course and reference links are in `REFERENCES.md`.

## Other controllers in the simulator

- `stanley`: uses cross-track error and heading error for path tracking.
- `mpc_lite`: checks a set of candidate steering inputs over a short prediction horizon. It is a simplified MPC-style controller, not a full MPC solver.
- `hybrid`: uses Pure Pursuit with a Follow-the-Gap override.
- `magnetic`: the virtual-field controller used in this project.
- `magnetic_assist`: combines Pure Pursuit with the virtual-field controller.

RRT is mentioned in some F1TENTH material, but it is not implemented as a controller in this project.

The project uses these algorithm names to describe the methods it compares against. The implementations and vehicle model are simplified for this simulator, so their results should not be treated as equivalent to results from the official F1TENTH simulator.
