"""Tests for campaign planning and persistence; these do not execute races."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from racing_sim.campaign import (
    CampaignStore,
    build_exhaustive_plan,
    build_magnetic_diagnostic_plan,
    load_previous_solo_results,
    physics_steps_per_frame,
)
from racing_sim.controllers import CONTROLLERS


class CampaignPlanTests(unittest.TestCase):
    def test_legacy_exhaustive_plan_still_has_255_combinations(self):
        plan = build_exhaustive_plan(CONTROLLERS.keys())
        self.assertEqual(len(CONTROLLERS), 8)
        self.assertEqual(len(plan), 255)
        counts = [sum(row["participant_count"] == size for row in plan)
                  for size in range(1, 9)]
        self.assertEqual(counts, [8, 28, 56, 70, 56, 28, 8, 1])
        self.assertEqual(len({tuple(row["algorithms"]) for row in plan}), 255)

    def test_magnetic_diagnostic_plan_is_six_1v1_heats(self):
        plan = build_magnetic_diagnostic_plan(CONTROLLERS.keys())
        self.assertEqual(len(plan), 6)
        self.assertEqual(len({tuple(row["algorithms"]) for row in plan}), 6)
        for race in plan:
            self.assertEqual(race["race_mode"], "competition")
            self.assertEqual(race["participant_count"], 2)
            self.assertEqual(race["algorithms"].count("magnetic"), 1)
            self.assertNotIn("magnetic_assist", race["algorithms"])
            self.assertEqual(len(race["opponents"]), 1)
            self.assertEqual(race["algorithms"][0], "magnetic")

    def test_magnetic_plan_runs_each_eligible_opponent_once_and_only_1v1(self):
        plan = build_magnetic_diagnostic_plan(CONTROLLERS.keys())
        expected_opponents = [
            name for name in CONTROLLERS
            if name not in {"magnetic", "magnetic_assist"}
        ]
        self.assertEqual([race["opponents"][0] for race in plan], expected_opponents)
        self.assertEqual([race["race_number"] for race in plan], list(range(1, 7)))
        self.assertTrue(all(len(race["algorithms"]) == 2 for race in plan))

    def test_magnetic_plan_requires_original_controller_and_opponent(self):
        with self.assertRaises(ValueError):
            build_magnetic_diagnostic_plan(["pure_pursuit"])
        with self.assertRaises(ValueError):
            build_magnetic_diagnostic_plan(["magnetic", "magnetic_assist"])

    def test_campaign_speed_batches_fixed_steps_without_changing_dt(self):
        self.assertEqual(physics_steps_per_frame(0.02, 10.0, 40), 20)
        self.assertEqual(physics_steps_per_frame(0.02, 5.0, 40), 10)
        self.assertEqual(physics_steps_per_frame(0.02, 2.0, 40), 4)
        self.assertEqual(physics_steps_per_frame(0.02, 1.0, 40), 2)
        with self.assertRaises(ValueError):
            physics_steps_per_frame(0.0, 10.0)

    def test_previous_solo_loader_reads_latest_existing_rows_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old = root / "campaign_older"
            new = root / "campaign_newer"
            old.mkdir(); new.mkdir()
            header = ["campaign_id", "race_id", "race_number", "race_total",
                      "race_mode", "participant_count", "combination", "rank",
                      "algorithm", "status", "finished", "finish_time_s", "laps",
                      "progress_m", "max_speed_m_s", "crashed", "reason",
                      "magnetic_failure_logged", "slam_scans", "track", "target_laps",
                      "simulated_time_s", "winner"]
            for folder, campaign_id, started, time in (
                (old, "older", "2026-01-01T00:00:00+00:00", 12.0),
                (new, "newer", "2026-02-01T00:00:00+00:00", 10.0),
            ):
                (folder / "campaign_manifest.json").write_text(
                    '{"started_at_utc": "' + started + '"}', encoding="utf-8")
                with (folder / "participant_results.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=header)
                    writer.writeheader()
                    writer.writerow({"campaign_id": campaign_id, "race_mode": "solo",
                                     "algorithm": "magnetic", "status": "finished",
                                     "finished": "True", "crashed": "False",
                                     "winner": "True", "finish_time_s": time,
                                     "laps": 1, "rank": 1})
                    writer.writerow({"campaign_id": campaign_id, "race_mode": "competition",
                                     "algorithm": "magnetic", "status": "finished"})
            rows, sources = load_previous_solo_results(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["campaign_id"], "newer")
            self.assertTrue(rows[0]["finished"])
            self.assertEqual(rows[0]["finish_time_s"], 10.0)
            self.assertEqual(len(sources), 1)

    def test_previous_solo_loader_carries_forward_historical_solo_imports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            campaign = root / "magnetic_diagnostic_previous"
            campaign.mkdir()
            (campaign / "campaign_manifest.json").write_text(
                '{"started_at_utc": "2026-11-27T10:00:00+00:00"}', encoding="utf-8"
            )
            (campaign / "participant_results.csv").write_text(
                "race_mode,algorithm,status\ncompetition,pure_pursuit,finished\n",
                encoding="utf-8",
            )
            (campaign / "historical_solo_results.csv").write_text(
                "race_mode,algorithm,status,finished,crashed,winner,finish_time_s,laps,rank\n"
                "solo,magnetic,finished,True,False,True,11.5,1,1\n",
                encoding="utf-8",
            )
            rows, sources = load_previous_solo_results(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["algorithm"], "magnetic")
            self.assertEqual(rows[0]["finish_time_s"], 11.5)
            self.assertIn("historical_solo_results.csv", sources[0])

    def test_previous_solo_loader_accepts_a_single_campaign_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            campaign_dir = Path(temp_dir) / "old_campaign"
            campaign_dir.mkdir()
            path = campaign_dir / "participant_results.csv"
            path.write_text(
                "race_mode,algorithm,status,finished,crashed,winner,finish_time_s,laps,rank\n"
                "solo,magnetic,finished,True,False,True,12.5,1,1\n",
                encoding="utf-8",
            )
            rows, sources = load_previous_solo_results(campaign_dir)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["algorithm"], "magnetic")
            self.assertEqual(Path(sources[0]), path.resolve())

    def test_campaign_writer_combines_imported_solo_with_new_competition_data(self):
        plan = build_magnetic_diagnostic_plan(["magnetic", "pure_pursuit"])
        race = plan[0]
        fake_sim = SimpleNamespace(
            track=SimpleNamespace(name="synthetic-track"),
            config=SimpleNamespace(target_laps=1, pose_source="ground_truth"),
            time=12.5,
            done=True,
            crash_events=[],
            failure_events=[],
        )
        results = [
            {"algorithm": name, "finished": True, "finish_time_s": 9.5,
             "laps": 1, "progress_m": 20.0, "max_speed_m_s": 3.2,
             "crashed": False, "reason": "", "magnetic_failure_logged": False,
             "slam_scans": 5}
            for name in race["algorithms"]
        ]
        historical = [{
            "campaign_id": "old", "race_id": "S001", "race_number": 1,
            "race_total": 8, "race_mode": "solo", "participant_count": 1,
            "combination": "magnetic", "rank": 1, "algorithm": "magnetic",
            "status": "finished", "finished": True, "finish_time_s": 8.0,
            "laps": 1, "progress_m": 20.0, "max_speed_m_s": 3.4,
            "crashed": False, "reason": "", "magnetic_failure_logged": False,
            "slam_scans": 0, "track": "old-track", "target_laps": 1,
            "simulated_time_s": 8.0, "winner": True,
            "_source_file": "previous/participant_results.csv",
        }]
        with tempfile.TemporaryDirectory() as temp_dir:
            store = CampaignStore(temp_dir, "synthetic", list(CONTROLLERS), plan, {},
                                  historical_solo_rows=historical,
                                  historical_solo_sources=["previous/participant_results.csv"])
            store.record_race(race, fake_sim, results)
            store.finish()
            self.assertTrue((Path(temp_dir) / "participant_results.csv").exists())
            self.assertTrue((Path(temp_dir) / "historical_solo_results.csv").exists())
            with (Path(temp_dir) / "algorithm_summary.csv").open(encoding="utf-8") as handle:
                summary = list(csv.DictReader(handle))
            solo = next(r for r in summary if r["algorithm"] == "magnetic" and r["race_mode"] == "solo")
            competition = next(r for r in summary if r["algorithm"] == "magnetic" and r["race_mode"] == "competition")
            self.assertEqual(solo["races_entered"], "1")
            self.assertEqual(solo["data_source"], "historical_solo_import")
            self.assertEqual(competition["races_entered"], "1")
            self.assertEqual(competition["data_source"], "current_campaign")


if __name__ == "__main__":
    unittest.main()
