"""Persistent JSON Lines logging for magnetic-controller failure snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


def append_magnetic_failure_log(path: str | Path, sim) -> int:
    """Append one self-contained JSON record for each detected magnetic failure.

    A JSONL file is used rather than a wide CSV because the LiDAR, nearby-racer
    and magnetic-force snapshots are nested structures. Existing records are
    retained so failure history accumulates across runs.
    """
    if not sim.failure_events:
        return 0

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    run_context = {
        "run_id": run_id,
        "recorded_at_utc": recorded_at,
        "race": {
            "mode": sim.config.race_mode,
            "track": sim.track.name,
            "track_width_m": round(sim.track.width, 4),
            "target_laps": sim.config.target_laps,
            "pose_source": sim.config.pose_source,
            "seed": sim.config.seed,
            "simulated_duration_s": round(sim.time, 4),
        },
    }

    with destination.open("a", encoding="utf-8") as handle:
        for event in sim.failure_events:
            record = {
                "schema_version": 1,
                **run_context,
                "failure": event,
            }
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return len(sim.failure_events)
