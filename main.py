"""VS Code entry point for the Magnetic Racing Lab.

Press F5 (or run `python main.py`): the full visual test starts immediately.
It animates 6 x (magnetic vs one opponent, 1v1) followed by 1 solo magnetic race,
each heat showing the cars, LiDAR, telemetry and live leaderboard, and moves on to
the next heat automatically. Results, crash events and crash screenshots are saved
to results/campaigns/<campaign_id>/ as the races happen. A car that stays
stationary for 10 s counts as crashed, so no race can hang.

Other uses:
    python main.py --menu                      # the original race-setup menu
    python main.py --campaign-speed 5          # speed: 1 (default, real time), 2, 5, 10 or 20
    python main.py --laps 5 --stall-limit 15   # any run_simulator option
    python main.py --track tracks/wide_oval.json --algorithms all   # custom race (no --full-test)
"""
import sys

from run_simulator import main, run_full_visual_test


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--menu" in args:
        main([])                                   # original menu
    elif not args:
        run_full_visual_test()                     # default: full visual test
    elif any(a in args for a in ("--algorithms", "--no-animation", "--campaign", "--list-algorithms", "--mode")):
        main(args)                                 # explicit custom race
    else:
        main(["--full-test"] + args)               # e.g. --campaign-speed 1 / --laps 5
