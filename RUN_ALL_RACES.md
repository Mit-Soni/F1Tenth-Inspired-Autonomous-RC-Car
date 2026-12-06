# Running the simulator

## Open the menu

```powershell
python run_simulator.py
```

Choose a track, number of laps, pose source and simulation speed. The menu starts six one-versus-one tests with the Magnetic controller against the available comparison controllers.

## Run the visual test

```powershell
python main.py
```

This runs the six one-versus-one tests and then a solo Magnetic run. Results are saved under `results/campaigns/`.

## Run a headless comparison

```powershell
python main.py --track tracks/rounded_rect.json --laps 3 --algorithms magnetic,pure_pursuit --no-animation --seed 7
```

The simulator can mark a car as stalled if it stays still longer than the configured timeout. The settings are in `run_simulator.py`.
