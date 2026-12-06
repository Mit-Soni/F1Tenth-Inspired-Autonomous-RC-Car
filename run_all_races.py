"""One-click full test: 6 x (magnetic vs one opponent) + 1 solo magnetic race.

Open the project folder in VS Code and press F5 (or run `python run_all_races.py`).
Everything runs headless and unattended; no window has to be closed.

Saved automatically to results/campaigns/<campaign_id>/ :
  participant_results.csv   one row per car per race (updated after EVERY race)
  race_results.jsonl        full per-race record incl. crash details
  algorithm_summary.csv     wins / crashes / completion per algorithm
  crash_events.jsonl        written the moment ANY car crashes (not only at race end)
  magnetic_failure_log.jsonl  full magnetic failure snapshots (forces, lidar, pose)
  campaign_manifest.json    status: running / completed / interrupted
  console_log.txt           everything printed to the terminal

A race can never hang: it ends when every car finished or crashed, at the race time
limit, and any car that stays stationary for 10 s is counted as a crash.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from racing_sim.campaign import CampaignStore, append_jsonl, build_magnetic_diagnostic_plan
from racing_sim.controllers import CONTROLLERS
from racing_sim.failure_logging import append_magnetic_failure_log
from racing_sim.simulator import RacingSimulation, SimulationConfig
from racing_sim.track import Track
from run_simulator import load_vehicle


class _Tee:
    """Mirror terminal output into console_log.txt."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, path.open("a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def _print_results(results):
    for rank, r in enumerate(results, 1):
        if r["finished"]:
            status, metric = "FINISHED", f"{r['finish_time_s']:.2f} s"
        else:
            status = "CRASHED" if r["crashed"] else "TIME LIMIT"
            metric = f"{r['progress_m']:.1f} m"
        note = f"  <- {r['reason']}" if r["reason"] else ""
        print(f"   {rank}. {r['algorithm']:<14}{status:<11}{metric:>10}  laps={r['laps']}{note}")


def _flush_new_crashes(sim, race, crash_log: Path, already: int) -> int:
    """Write crash events to disk as soon as they happen."""
    for event in sim.crash_events[already:]:
        append_jsonl(crash_log, {**event, "campaign_race_id": race["race_id"]})
        print(f"   !! t={event.get('sim_time_s')}s  {event.get('racer')} crashed: "
              f"{event.get('failure_type')}  (saved to crash_events.jsonl)")
    return len(sim.crash_events)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run all magnetic 1v1 heats plus a solo race.")
    parser.add_argument("--track", default=str(ROOT / "tracks" / "rounded_rect.json"))
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-time", type=float, default=180.0, help="Race time limit (simulated s).")
    parser.add_argument("--stall-limit", type=float, default=10.0,
                        help="Seconds a car may stay stationary before it counts as crashed.")
    parser.add_argument("--pose-source", choices=["ground_truth", "slam"], default="ground_truth")
    parser.add_argument("--results-root", default="results/campaigns")
    args = parser.parse_args(argv)

    all_algorithms = list(CONTROLLERS.keys())
    plan = build_magnetic_diagnostic_plan(all_algorithms)          # 6 x magnetic vs opponent
    solo_total = len(plan) + 1
    for race in plan:
        race["race_total"] = solo_total
    plan.append({
        "race_number": solo_total, "race_total": solo_total, "race_id": "S001",
        "algorithms": ["magnetic"], "participant_count": 1, "race_mode": "solo",
        "combination": "magnetic (solo)", "magnetic_racer": "magnetic", "opponents": [],
    })

    campaign_id = datetime.now(timezone.utc).strftime("magnetic_all_races_%Y%m%dT%H%M%S_%fZ")
    root = Path(args.results_root)
    campaign_dir = (root if root.is_absolute() else ROOT / root) / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, campaign_dir / "console_log.txt")

    metadata = {
        "campaign_type": "magnetic_all_1v1_plus_solo_headless",
        "track_file": str(Path(args.track).resolve()),
        "laps_per_race": args.laps,
        "pose_source": args.pose_source,
        "max_time_s": args.max_time,
        "seed": args.seed,
        "individual_stall_rule": f"any car below 0.08 m/s for {args.stall_limit:g} s is a crash",
        "race_algorithms": [a for a in all_algorithms if a != "magnetic_assist"],
        "excluded_algorithms": ["magnetic_assist"],
        "heats": [r["combination"] for r in plan],
    }
    store = CampaignStore(campaign_dir, campaign_id, all_algorithms, plan, metadata)
    track = Track.from_file(args.track)
    vehicle = load_vehicle(ROOT / "config" / "vehicle_params.json")
    crash_log = campaign_dir / "crash_events.jsonl"
    failure_log = campaign_dir / "magnetic_failure_log.jsonl"

    print(f"\nMAGNETIC FULL TEST: {len(plan)} races ({len(plan) - 1} x 1v1 + 1 solo)")
    print(f"Track: {track.name}   laps: {args.laps}   stall limit: {args.stall_limit:g} s")
    print(f"Saving to: {campaign_dir}\n")

    interrupted = False
    try:
        for race in plan:
            print(f"[{race['race_number']}/{race['race_total']}] {race['race_id']}  {race['combination']}")
            config = SimulationConfig(
                target_laps=max(1, args.laps), max_time_s=args.max_time, seed=args.seed,
                pose_source=args.pose_source, race_mode=race["race_mode"],
                individual_stall_timeout_s=args.stall_limit,
            )
            sim = RacingSimulation(track, race["algorithms"], vehicle, config)
            seen = 0
            try:
                while not sim.done:
                    sim.step()
                    if len(sim.crash_events) > seen:
                        seen = _flush_new_crashes(sim, race, crash_log, seen)
            except KeyboardInterrupt:
                interrupted = True
            except Exception as exc:  # keep the campaign alive; record what we have
                print(f"   !! simulation error: {type(exc).__name__}: {exc}")
                interrupted = True
            seen = _flush_new_crashes(sim, race, crash_log, seen)
            results = sim.results()
            if sim.failure_events:
                append_magnetic_failure_log(failure_log, sim)
            store.record_race(race, sim, results, interrupted=interrupted)
            print(f"   race ended at {sim.time:.2f} s simulated ({sim.race_reason or 'stopped'})")
            _print_results(results)
            print()
            if interrupted:
                print("Stopped early; results so far have been saved.")
                break
    finally:
        out = store.finish()
        print(f"All results saved to: {Path(out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
