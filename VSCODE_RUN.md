# Run the simulator in VS Code on Windows

1. Open this repository folder in VS Code.
2. Open Terminal > New Terminal.
3. Create a virtual environment and install the packages:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Start the menu:

```powershell
python run_simulator.py
```

You can also run `setup_windows.bat` once and then use `run_windows.bat`.

To run the automated tests:

```powershell
python -m unittest discover -s tests -v
```
