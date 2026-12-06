# Three-lap simulation comparison

I ran the virtual-field controller against Pure Pursuit and Stanley on `tracks/rounded_rect.json`.

## Run settings

- Laps: 3
- Random seed: 7
- Position source: ground truth
- Cars in each run: 2
- Simulation time limit: 180 seconds
- Animation: off

## Results

| Run | Controller | Finished | Laps | Finish time | Maximum speed |
|---|---|---:|---:|---:|---:|
| Magnetic vs Pure Pursuit | Magnetic | Yes | 3 | 27.68 s | 4.010 m/s |
| Magnetic vs Pure Pursuit | Pure Pursuit | Yes | 3 | 31.58 s | 4.029 m/s |
| Magnetic vs Stanley | Magnetic | Yes | 3 | 27.58 s | 4.018 m/s |
| Magnetic vs Stanley | Stanley | Yes | 3 | 30.72 s | 4.364 m/s |

In these runs, the virtual-field controller finished about 12.3% sooner than Pure Pursuit and 10.2% sooner than Stanley.

These are two individual runs on one track with ground-truth position. They do not measure localization error and do not show how the controller performs across different tracks or random seeds. More runs are needed before making a general performance claim.

## Run the comparisons

```powershell
python main.py --track tracks/rounded_rect.json --laps 3 --algorithms magnetic,pure_pursuit --no-animation --max-time 180 --seed 7 --save-results results/three_lap_magnetic_vs_pure_pursuit.csv --save-slam "" --magnetic-failure-log ""
python main.py --track tracks/rounded_rect.json --laps 3 --algorithms magnetic,stanley --no-animation --max-time 180 --seed 7 --save-results results/three_lap_magnetic_vs_stanley.csv --save-slam "" --magnetic-failure-log ""
```

The CSV files in `results/` contain the recorded runs.
