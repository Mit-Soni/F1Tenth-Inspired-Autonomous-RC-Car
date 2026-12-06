# Test and validation notes

I ran the automated tests on 5 December 2026 using Python 3.13.5.

## Automated tests

Command:

```powershell
python -m unittest discover -s tests -v
```

Result: **27 of 27 tests passed.**

The tests cover track geometry, the simulator, controller registration, LiDAR, occupancy-grid and scan-matching behaviour, wheel-speed estimation, collision checks, race starts, campaign scheduling and result logging.

## Three-lap runs

I also reran the two comparisons saved in `results/` using seed 7, the rounded-rectangle track, ground-truth position and a three-lap limit.

| Comparison | Magnetic | Other controller | Difference in finish time |
|---|---:|---:|---:|
| Pure Pursuit | 27.68 s | 31.58 s | 12.3% lower |
| Stanley | 27.58 s | 30.72 s | 10.2% lower |

Each result is one run on one track. The CSV files contain the raw results.

## Other test files

- `final_default_4car_1lap.csv` is a four-car run using ground-truth position.
- `final_slam_4car_1lap.csv` is a four-car run using the SLAM estimate. Magnetic Assist contacted a boundary in this run.
- `validation_all_8_wide_1lap.csv` is an eight-car stress run. It includes collisions, stalls and cars that did not finish.

These runs use different settings from the three-lap comparisons.

## Limitations

The simulator is a simplified 2D bicycle model. It does not include detailed tyre behaviour, suspension, load transfer, motor current, battery voltage drop, real servo behaviour or real LiDAR tracking of other cars. The SLAM implementation starts from a known pose and uses simulated static-wall scans.

The physical car has integrated sensors and actuators, but it has not completed an autonomous track run. The rear motor's current draw is still triggering the battery BMS with the tested power setup.
