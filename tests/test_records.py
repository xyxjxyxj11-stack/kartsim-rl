"""Standard-library regression tests for the public replay benchmark."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import records as rec


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.runs = rec.catalog()

    def test_whole_snapshot(self):
        self.assertEqual(len(self.runs), 10)
        keys = {(r["kart"], r["track"], len(r["laps_ms"])) for r in self.runs.values()}
        self.assertEqual(len(keys), 9)
        self.assertEqual(len({t for _, t, _ in keys}), 4)
        total = events = 0
        for name, row in self.runs.items():
            with self.subTest(run=name):
                data = rec.trajectory(row)
                self.assertEqual(
                    data["race"]["raceMs"] + row["tick_ms"], row["finish_ms"]
                )
                self.assertIs(data["race"]["dualBoostAuto"], False)
                self.assertEqual(len(data["ticks"]), row["ticks"])
                total += len(data["ticks"])
                events += sum(len(t["edges"]) for t in data["ticks"])
        self.assertEqual((total, events), (78628, 39029))

    def test_released_policy_and_ordered_keys(self):
        row = self.runs["practice"]
        p = rec.ROOT / "checkpoints"
        record = json.loads((p / "pulse.fingering.json").read_text(encoding="utf8"))
        self.assertEqual(
            record["model"]["checkpointSha256"], rec.sha(rec.read(p / "pulse.pt"))
        )
        actions = json.loads(rec.read(p / "pulse.actions.json"))["actions"]
        self.assertEqual(len(actions), row["ticks"])
        self.assertEqual(
            rec.sha("".join(f"{a}\n" for a in actions).encode()), row["actions_sha256"]
        )
        rec.compare(rec.trajectory(row), record)
        self.assertEqual(record["race"]["dualBoostTaps"], 28)
        self.assertEqual(record["race"]["raceMs"], 95696)
        self.assertEqual(row["finish_ms"], 95712)

    def test_legal_action_range(self):
        for action in range(96):
            held, _, changes = rec.decode(action, (False,) * 7)
            self.assertEqual(len(held), 7)
            self.assertEqual(len(changes), sum(held))
        for bad in (-1, 96, True, 4.0):
            with self.assertRaises(ValueError):
                rec.decode(bad, (False,) * 7)

    def test_lift_and_press_in_same_frame(self):
        held, pulse, changes = rec.decode(3, (False,) * 7)
        self.assertEqual((pulse, changes), (False, [5]))
        same, pulse, changes = rec.decode(0, held)
        self.assertTrue(pulse)
        self.assertEqual(same, held)
        self.assertFalse(changes)

    def test_trace_corruption(self):
        row = self.runs["practice"]
        body = rec.read(rec.DATA / "inputs/practice.txt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            rec.frames(body[:-1], row)

    def test_swapped_edges_even_with_new_digest(self):
        row = self.runs["practice"]
        body = rec.read(rec.DATA / "inputs/practice.txt")
        changed = body.replace(b" 4 5\n", b" 5 4\n", 1)
        self.assertNotEqual(body, changed)
        with self.assertRaisesRegex(ValueError, "ordered keys"):
            rec.frames(changed, dict(row, trace_sha256=rec.sha(changed)))

    def test_cannot_omit_a_boost_tap(self):
        row = self.runs["practice"]
        body = rec.read(rec.DATA / "inputs/practice.txt")
        changed = body.replace(b" 11 10", b"", 1)
        self.assertNotEqual(body, changed)
        with self.assertRaisesRegex(ValueError, "totals"):
            rec.frames(changed, dict(row, trace_sha256=rec.sha(changed)))

    def test_cross_vehicle_rejected(self):
        a = rec.trajectory(self.runs["highway-1449"])
        b = rec.trajectory(self.runs["highway-1587"])
        with self.assertRaisesRegex(ValueError, "itemId"):
            rec.compare(a, b)

    def test_boost_assist_rejected(self):
        a = rec.trajectory(self.runs["beach-1587"])
        b = dict(a, race=dict(a["race"], dualBoostAuto=True))
        with self.assertRaisesRegex(ValueError, "dualBoostAuto"):
            rec.compare(a, b)

    def test_non_stock_race_rejected(self):
        a = rec.trajectory(self.runs["mine-1449"])
        for field in ("build", "trainingMap", "dualBoostTaps"):
            race = dict(a["race"])
            race[field] = 1
            with self.assertRaisesRegex(ValueError, field):
                rec.compare(a, dict(a, race=race))

    def test_first_different_tick_reported(self):
        a = rec.trajectory(self.runs["mine-1449"])
        b = json.loads(rec.encode(a))
        b["ticks"][8]["timeMs"] += 16
        with self.assertRaisesRegex(ValueError, "frame 8"):
            rec.compare(a, b)

    def test_boolean_edge_required(self):
        a = rec.trajectory(self.runs["wall-1449"])
        b = json.loads(rec.encode(a))
        b["ticks"][0]["edges"][0]["down"] = 1
        with self.assertRaisesRegex(ValueError, "frame 0"):
            rec.compare(a, b)

    def test_splits_are_whole_runs(self):
        s = rec.mine_splits(self.meta, self.runs)
        self.assertEqual(len(s), 264)
        self.assertEqual(s[109], (109, 83312, 82224))
        self.assertEqual(s[-1], (263, 183984, 181744))
        gains = [a - b for _, a, b in s]
        self.assertEqual(
            sum(gains[i] - gains[i - 1] for i in range(1, len(gains))), 2240
        )

    def test_mine_replay_compares_every_gate(self):
        s = rec.mine_splits(self.meta, self.runs)
        for name, column in (("mine-1449", 2), ("mine-baseline", 1)):
            row = self.runs[name]
            result = dict(row, gate_ms=[values[column] for values in s[1:]])
            rec.verify_result(row, result, s)
            result["gate_ms"][108] += 16
            with self.assertRaisesRegex(ValueError, "gate 109"):
                rec.verify_result(row, result, s)

    def test_scene_mismatch(self):
        row = self.runs["mine-1449"]
        self.assertEqual(rec.scene_name(row), "mine_R05-1449.page.kns")
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / rec.scene_name(row)
            scene.write_bytes(b"wrong scene")
            with self.assertRaisesRegex(ValueError, "scene checksum"):
                rec.check_scene(scene, row)

    def test_unexpected_build_output_is_not_saved(self):
        row = self.runs["mine-1449"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / rec.scene_name(row)
            build = patch.object(
                rec.record_scenes, "build_scene", return_value=b"wrong"
            )
            with build, self.assertRaisesRegex(ValueError, "freshly built"):
                rec.prepare(row, folder, folder, folder)
            self.assertFalse(target.exists())
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "checksum"):
                rec.prepare(row, folder, folder, folder)
            self.assertEqual(target.read_bytes(), b"existing")

    def test_replay_checks_laps_and_event_counts(self):
        row = self.runs["practice"]
        for field in ("finish_ms", "events", "laps_ms", "gate_ms"):
            result = dict(row)
            result[field] = []
            with self.assertRaises(ValueError):
                rec.verify_result(row, result, [])

    def test_skipped_gate_detected_after_rehash(self):
        body = rec.read(rec.DATA / "mine-splits.csv")
        lines = body.splitlines(keepends=True)
        del lines[9]
        changed = b"".join(lines)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "mine-splits.csv").write_bytes(changed)
            meta = dict(self.meta, mine_splits_sha256=rec.sha(changed))
            with self.assertRaisesRegex(ValueError, "gate 9"):
                rec.mine_splits(meta, self.runs, path)

    def test_export_repeatable_and_non_destructive(self):
        obj = rec.trajectory(self.runs["carton-reverse"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.json"
            rec.export_file(p, obj)
            rec.export_file(p, obj)
            rec.compare(obj, json.loads(rec.read(p)))
            p.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                rec.export_file(p, obj)
            self.assertEqual(p.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
