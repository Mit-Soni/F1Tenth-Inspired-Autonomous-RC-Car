# F1TENTH-Inspired Autonomous RC Car

This is a two-person project. I worked on the navigation controller and the Python simulator. My teammate built the steering mechanism and helped source the parts. We worked together on integrating the sensors and drive components.

The aim is to build a low-cost RC car that can map a track and follow a path without manual steering. The controller and simulator are available here. The physical car has its main sensors and actuators connected, but autonomous driving on a real track has not been tested yet.

## My work

- Wrote a navigation controller based on a virtual-field idea.
- Built a 2D Python simulator to test the controller and compare it with other approaches.
- Worked on integrating the YDLIDAR X4 Pro, MPU6050, Hall-effect wheel-speed sensor, rear motor and driver, and steering servo.

## How the controller works

The controller uses a virtual field to guide the car. A field toward the track centreline pulls the car toward the path. Track edges and other cars create repulsive fields. A forward field encourages the car to keep moving along the track.

The controller adds these vectors and uses the result to choose a steering direction. It also uses the field strength and nearby obstacles when setting the target speed. The magnetic field is only a mathematical model; there are no physical magnets used for navigation.

## Simulation results

I compared the controller with Pure Pursuit and Stanley in the same simulator. The included runs use the rounded-rectangle track, three laps, seed 7 and ground-truth position.

| Comparison | Virtual-field controller | Other controller |
|---|---:|---:|
| Magnetic vs Pure Pursuit | 27.68 s | 31.58 s |
| Magnetic vs Stanley | 27.58 s | 30.72 s |

These are individual simulation runs, not real-car lap times. They are also only from one track and one random seed, so they do not show that the controller will be faster on every track. The raw results are in `results/`, and the run settings are in `BENCHMARK_RESULTS.md`.

The project also includes earlier four-car tests. Those use different settings and should not be compared directly with the three-lap results above.

## Current hardware status

The car has these components integrated:

- YDLIDAR X4 Pro 2D LiDAR
- MPU6050 IMU
- Hall-effect wheel-speed sensor with magnets on the rear wheel
- Rear drive motor and motor driver
- Steering servo

The car has not completed an autonomous track run. The current issue is that the rear motor draws enough current to trigger the battery BMS with the power setup tested so far.

## Run it on Windows

Install Python 3.12 or 3.13. From this folder, open PowerShell and run:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_simulator.py
```

You can also double-click `setup_windows.bat` once to install the dependencies, then use `run_windows.bat` to start the menu.

To run the tests:

```powershell
python -m unittest discover -s tests -v
```

The current test suite has 27 tests. It covers the simulator, track geometry, sensors, SLAM components, controllers, race scheduling and result logging.

## Run the two recorded comparisons again

Run these commands from the repository folder after installing the requirements:

```powershell
python main.py --track tracks/rounded_rect.json --laps 3 --algorithms magnetic,pure_pursuit --no-animation --max-time 180 --seed 7 --save-results results/three_lap_magnetic_vs_pure_pursuit.csv --save-slam "" --magnetic-failure-log ""
python main.py --track tracks/rounded_rect.json --laps 3 --algorithms magnetic,stanley --no-animation --max-time 180 --seed 7 --save-results results/three_lap_magnetic_vs_stanley.csv --save-slam "" --magnetic-failure-log ""
```

## Folder guide

- `racing_sim/` contains the simulator, sensors, SLAM code and controllers.
- `tracks/` contains the track layouts.
- `config/` contains vehicle settings.
- `results/` contains the saved CSV results.
- `tests/` contains the automated tests.
- `magnetic_algorithm_final.py` contains the standalone virtual-field controller.

## Model limitations

The simulator uses a simplified 2D bicycle model. It does not model tyre slip, suspension, load transfer, motor current, battery voltage drop, BMS protection or real LiDAR tracking of other cars. The SLAM code is a small scan-matching implementation. It starts from a known pose and uses simulated wall scans.

The simulator is useful for testing controller logic under the same conditions. It does not predict the actual speed or handling of the physical car. The assumptions are listed in `PHYSICS_AUDIT.md`.
