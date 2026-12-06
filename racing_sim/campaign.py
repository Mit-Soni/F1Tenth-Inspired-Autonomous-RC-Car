"""GUI-driven 1v1 Magnetic diagnostic campaign and persistent result summaries.

Every heat contains exactly one original ``magnetic`` racer against exactly one
non-magnetic, non-assist opponent. New solo races and magnetic_assist heats are
excluded. Prior solo results can be imported for comparison.
"""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import combinations
import csv
import json
from pathlib import Path
from typing import Iterable


PARTICIPANT_FIELDS = [
    "campaign_id", "race_id", "race_number", "race_total", "race_mode",
    "participant_count", "combination", "rank", "algorithm", "status",
    "finished", "finish_time_s", "laps", "progress_m", "max_speed_m_s",
    "crashed", "reason", "magnetic_failure_logged", "slam_scans", "track",
    "target_laps", "simulated_time_s", "winner",
]

SUMMARY_FIELDS = [
    "algorithm", "race_mode", "data_source", "races_entered", "wins", "podiums",
    "finishes", "crashes", "time_limits", "interrupted",
    "total_laps", "average_laps", "average_progress_m",
    "average_max_speed_m_s", "average_finish_time_s", "average_rank",
    "magnetic_failure_events", "completion_rate", "crash_rate", "win_rate",
]


def build_exhaustive_plan(algorithms: Iterable[str]) -> list[dict]:
    """Return each unique algorithm subset exactly once, ordered by field size."""
    names = list(dict.fromkeys(str(name) for name in algorithms))
    if not names:
        raise ValueError("An exhaustive campaign needs at least one algorithm")

    raw: list[tuple[str, ...]] = []
    for field_size in range(1, len(names) + 1):
        raw.extend(combinations(names, field_size))

    total = len(raw)
    plan = []
    for number, combo in enumerate(raw, 1):
        plan.append({
            "race_number": number,
            "race_total": total,
            "race_id": f"R{number:03d}",
            "algorithms": list(combo),
            "participant_count": len(combo),
            "race_mode": "solo" if len(combo) == 1 else "competition",
            "combination": " + ".join(combo),
        })
    return plan


def build_magnetic_diagnostic_plan(
    algorithms: Iterable[str],
    magnetic_name: str = "magnetic",
    excluded_names: Iterable[str] = ("magnetic_assist",),
) -> list[dict]:
    """Build exactly one 1v1 heat against each eligible opponent.

    Each heat contains the original Magnetic controller and one distinct
    non-magnetic, non-assist opponent. No solo, multi-opponent, or Magnetic Assist
    heat is generated.
    """
    names = list(dict.fromkeys(str(name) for name in algorithms))
    excluded = set(excluded_names)
    if magnetic_name not in names:
        raise ValueError(f"Required controller '{magnetic_name}' is not registered")
    opponents = [name for name in names if name != magnetic_name and name not in excluded]
    if not opponents:
        raise ValueError("At least one non-magnetic opponent is required")

    raw: list[tuple[str, ...]] = [(magnetic_name, opponent) for opponent in opponents]

    total = len(raw)
    plan = []
    for number, combo in enumerate(raw, 1):
        plan.append({
            "race_number": number,
            "race_total": total,
            "race_id": f"M{number:03d}",
            "algorithms": list(combo),
            "participant_count": len(combo),
            "race_mode": "competition",
            "combination": " + ".join(combo),
            "magnetic_racer": magnetic_name,
            "opponents": list(combo[1:]),
        })
    return plan


def load_previous_solo_results(results_root: str | Path
                               ) -> tuple[list[dict], list[str]]:
    """Load the newest saved solo row per algorithm from previous campaigns.

    Existing result files are read only. Newer campaign folders take precedence;
    older folders are used to fill any algorithms missing from a newer campaign.
    """
    root = Path(results_root)
    if not root.exists():
        return [], []

    candidates = []
    # A prior full campaign stores solo rows in participant_results.csv. A prior
    # Magnetic diagnostic campaign stores those imported rows separately in
    # historical_solo_results.csv, so read both to preserve the original solo
    # benchmark across repeated diagnostic campaigns.
    csv_paths = []
    for filename in ("participant_results.csv", "historical_solo_results.csv"):
        csv_paths.extend(root.glob(f"*/{filename}"))
        direct_csv = root / filename
        if direct_csv.is_file():
            csv_paths.append(direct_csv)
    for csv_path in csv_paths:
        try:
            with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            solo_rows = [row for row in rows if str(row.get("race_mode", "")).lower() == "solo"]
            if solo_rows:
                folder = csv_path.parent
                manifest_path = folder / "campaign_manifest.json"
                sort_key = folder.name
                if manifest_path.exists():
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        sort_key = manifest.get("started_at_utc", sort_key)
                    except (OSError, json.JSONDecodeError):
                        pass
                candidates.append((str(sort_key), csv_path, solo_rows))
        except (OSError, csv.Error):
            continue

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: dict[str, dict] = {}
    sources: list[str] = []
    for _, csv_path, rows in candidates:
        added_from_file = False
        for raw in rows:
            name = str(raw.get("algorithm", "")).strip()
            if not name or name in selected:
                continue
            row = dict(raw)
            for field in ("finished", "crashed", "magnetic_failure_logged", "winner"):
                row[field] = str(row.get(field, "")).strip().lower() in ("1", "true", "yes")
            for field in ("race_number", "race_total", "participant_count", "rank",
                          "laps", "slam_scans", "target_laps"):
                try:
                    if row.get(field) not in (None, ""):
                        row[field] = int(float(row[field]))
                except (TypeError, ValueError):
                    pass
            for field in ("finish_time_s", "progress_m", "max_speed_m_s", "simulated_time_s"):
                try:
                    if row.get(field) not in (None, ""):
                        row[field] = float(row[field])
                except (TypeError, ValueError):
                    pass
            row["_source_file"] = str(csv_path.resolve())
            row["_data_source"] = "historical_solo_import"
            selected[name] = row
            added_from_file = True
        if added_from_file:
            sources.append(str(csv_path.resolve()))

    # Keep any additional historical solo rows too (e.g. Magnetic Assist),
    # because the user asked to retain the prior solo benchmark unchanged.
    return list(selected.values()), sources


def physics_steps_per_frame(dt: float, speed_multiplier: float,
                            render_interval_ms: int = 40) -> int:
    """Steps per GUI refresh for an approximate simulated-time speed factor.

    Every fixed physics/control/LiDAR step still runs; only GUI redraw frequency
    is reduced. Actual acceleration depends on the laptop's compute/render speed.
    """
    if dt <= 0 or speed_multiplier <= 0 or render_interval_ms <= 0:
        raise ValueError("dt, speed_multiplier and render_interval_ms must be positive")
    return max(1, int(round(float(speed_multiplier) *
                            (float(render_interval_ms) / 1000.0) / float(dt))))


def _safe_json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def append_jsonl(path: str | Path, record: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=_safe_json_default,
                                allow_nan=False) + "\n")


class CampaignStore:
    """Incrementally persist every participant, heat and algorithm summary."""

    def __init__(self, output_dir: str | Path, campaign_id: str,
                 algorithms: list[str], plan: list[dict], metadata: dict,
                 historical_solo_rows: list[dict] | None = None,
                 historical_solo_sources: list[str] | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.campaign_id = campaign_id
        self.algorithms = list(algorithms)
        self.plan = plan
        self.metadata = dict(metadata)
        self.participant_rows: list[dict] = []
        self.historical_solo_rows = list(historical_solo_rows or [])
        self.historical_solo_sources = list(historical_solo_sources or [])
        self.historical_solo_path = self.output_dir / "historical_solo_results.csv"
        self.completed_races = 0
        self.interrupted = False
        self.started_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.participants_path = self.output_dir / "participant_results.csv"
        self.races_path = self.output_dir / "race_results.jsonl"
        self.summary_path = self.output_dir / "algorithm_summary.csv"
        self.manifest_path = self.output_dir / "campaign_manifest.json"
        self._write_participant_header()
        self._write_historical_solo_rows()
        self._write_manifest("running")

    def _write_participant_header(self):
        with self.participants_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=PARTICIPANT_FIELDS).writeheader()

    def _write_manifest(self, status: str):
        manifest = {
            "schema_version": 1,
            "campaign_id": self.campaign_id,
            "status": status,
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "planned_races": len(self.plan),
            "completed_races": self.completed_races,
            "interrupted": self.interrupted,
            "algorithms": self.algorithms,
            "metadata": self.metadata,
            "output_files": {
                "participant_results": self.participants_path.name,
                "race_results": self.races_path.name,
                "algorithm_summary": self.summary_path.name,
                "crash_events": "crash_events.jsonl",
                "crash_screenshots_directory": "crash_screenshots/",
                "slam_maps_directory": "slam_maps/",
                "historical_solo_results": self.historical_solo_path.name,
            },
            "historical_solo_import": {
                "rows_imported": len(self.historical_solo_rows),
                "algorithms_imported": sorted({r.get("algorithm", "") for r in self.historical_solo_rows}),
                "source_files": self.historical_solo_sources,
                "note": "Read-only prior solo results; no new solo races were scheduled.",
            },
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                                 default=_safe_json_default), encoding="utf-8")

    def _write_historical_solo_rows(self):
        fields = list(PARTICIPANT_FIELDS) + ["source_file", "data_source"]
        with self.historical_solo_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in self.historical_solo_rows:
                writer.writerow({**row,
                                 "source_file": row.get("_source_file", ""),
                                 "data_source": "historical_solo_import"})

    def record_race(self, race: dict, sim, results: list[dict], interrupted: bool = False):
        """Append one completed/partial heat and all of its racer rows."""
        finishers = [r for r in results if r.get("finished") and r.get("finish_time_s") is not None]
        winner_name = None
        if finishers:
            winner_name = min(finishers, key=lambda row: row["finish_time_s"])["algorithm"]

        rows = []
        for rank, result in enumerate(results, 1):
            if result.get("finished"):
                status = "finished"
            elif result.get("crashed"):
                status = "crashed"
            elif interrupted:
                status = "interrupted"
            else:
                status = "time_limit"
            rows.append({
                "campaign_id": self.campaign_id,
                "race_id": race["race_id"],
                "race_number": race["race_number"],
                "race_total": race["race_total"],
                "race_mode": race["race_mode"],
                "participant_count": race["participant_count"],
                "combination": race["combination"],
                "rank": rank,
                "algorithm": result["algorithm"],
                "status": status,
                "finished": bool(result.get("finished")),
                "finish_time_s": result.get("finish_time_s"),
                "laps": result.get("laps", 0),
                "progress_m": result.get("progress_m", 0.0),
                "max_speed_m_s": result.get("max_speed_m_s", 0.0),
                "crashed": bool(result.get("crashed")),
                "reason": result.get("reason", ""),
                "magnetic_failure_logged": bool(result.get("magnetic_failure_logged", False)),
                "slam_scans": result.get("slam_scans", 0),
                "track": sim.track.name,
                "target_laps": sim.config.target_laps,
                "simulated_time_s": round(float(sim.time), 3),
                "winner": winner_name == result["algorithm"] if winner_name else False,
            })

        with self.participants_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=PARTICIPANT_FIELDS)
            writer.writerows(rows)
        self.participant_rows.extend(rows)

        append_jsonl(self.races_path, {
            "campaign_id": self.campaign_id,
            "race": race,
            "track": sim.track.name,
            "target_laps": sim.config.target_laps,
            "pose_source": sim.config.pose_source,
            "simulated_time_s": round(float(sim.time), 3),
            "race_done": bool(sim.done),
            "interrupted": bool(interrupted),
            "winner": winner_name,
            "participants": rows,
            "crash_events": getattr(sim, "crash_events", []),
            "magnetic_failure_events": getattr(sim, "failure_events", []),
        })

        self.completed_races += 1
        if interrupted:
            self.interrupted = True
        self._write_summary()
        self._write_manifest("interrupted" if interrupted else "running")

    def _write_summary(self):
        summary_rows = []
        all_rows = self.historical_solo_rows + self.participant_rows
        for algorithm in self.algorithms:
            for mode in ("solo", "competition"):
                records = [r for r in all_rows
                           if r.get("algorithm") == algorithm and r.get("race_mode") == mode]
                if not records:
                    continue
                races = len(records)
                finished = [r for r in records if r.get("status") == "finished"]
                crashes = sum(r.get("status") == "crashed" for r in records)
                timed_out = sum(r.get("status") == "time_limit" for r in records)
                interrupted = sum(r.get("status") == "interrupted" for r in records)
                podiums = sum(int(r.get("rank") or 0) <= 3 and mode == "competition"
                              and r.get("status") == "finished" for r in records)
                wins = sum(str(r.get("winner", "")).strip().lower() in ("1", "true", "yes")
                           for r in records)
                average_finish_values = []
                for r in finished:
                    try:
                        value = float(r.get("finish_time_s"))
                        if value == value:
                            average_finish_values.append(value)
                    except (TypeError, ValueError):
                        pass
                average_finish = (sum(average_finish_values) / len(average_finish_values)
                                  if average_finish_values else None)
                def number(row, key):
                    try:
                        return float(row.get(key) or 0)
                    except (TypeError, ValueError):
                        return 0.0
                source = "historical_solo_import" if mode == "solo" else "current_campaign"
                summary_rows.append({
                    "algorithm": algorithm,
                    "race_mode": mode,
                    "data_source": source,
                    "races_entered": races,
                    "wins": wins,
                    "podiums": podiums,
                    "finishes": len(finished),
                    "crashes": crashes,
                    "time_limits": timed_out,
                    "interrupted": interrupted,
                    "total_laps": sum(int(number(r, "laps")) for r in records),
                    "average_laps": round(sum(number(r, "laps") for r in records) / races, 4),
                    "average_progress_m": round(sum(number(r, "progress_m") for r in records) / races, 4),
                    "average_max_speed_m_s": round(sum(number(r, "max_speed_m_s") for r in records) / races, 4),
                    "average_finish_time_s": round(average_finish, 4) if average_finish is not None else "",
                    "average_rank": round(sum(number(r, "rank") for r in records) / races, 4),
                    "magnetic_failure_events": sum(
                        str(r.get("magnetic_failure_logged", "")).strip().lower() in ("1", "true", "yes")
                        for r in records),
                    "completion_rate": round(len(finished) / races, 4),
                    "crash_rate": round(crashes / races, 4),
                    "win_rate": round(wins / races, 4),
                })
        with self.summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary_rows)

    def finish(self):
        status = "interrupted" if self.interrupted else "completed"
        self._write_manifest(status)
        return self.output_dir
