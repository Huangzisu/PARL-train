import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uitars_gigpo import bridge
from uitars_gigpo.fixed_plan import read_plan
from uitars_gigpo.shuffle import migrate, shuffled


class ShuffleTests(unittest.TestCase):
    def test_partial_round_coverage_and_materials(self):
        base = read_plan()
        new, _ = shuffled(base, 14, 42)
        self.assertEqual(list(base.batches.items())[:14], list(new.batches.items())[:14])
        for kind, ids in list(base.batches.values())[:14]:
            for t in ids:
                self.assertEqual(base.conditions[t, kind], new.conditions[t, kind])
        self.assertEqual(new.conditions.keys(), base.conditions.keys())
        for kind in base.spec["perturbations_list"]:
            self.assertCountEqual(*([v for (_, k), v in p.conditions.items() if k == kind] for p in (base, new)))
        rows = list(new.batches.values())
        for i in range(0, 240, 12):
            self.assertEqual(len(set(t for _, tasks in rows[i:i+12] for t in tasks)), 96)
            self.assertCountEqual([k for k, _ in rows[i:i+12]], base.spec["perturbations_list"])
        self.assertTrue(all(a[0] != b[0] for a, b in zip(rows, rows[1:])))
        self.assertNotEqual([k for k, _ in rows[12:24]], [k for k, _ in rows[:12]])

    def test_resume_preserves_active_batch_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "queue.sqlite3"
            manifest = root / "shuffle.json"
            def init():
                bridge.initialize(db, list(read_plan().tasks.values()), schedule="split", reward_mode="verified")
            init()
            original = bridge.open_batch(db, "base")
            config = migrate(root, 42)
            self.assertEqual(config["frozen"], 1)
            with self.assertRaises(ValueError):
                init()
            with patch.dict(os.environ, MG_SHUFFLE_PLAN=str(manifest)):
                init()
                self.assertEqual(bridge.current(db)["task_ids"], original["task_ids"])
                self.assertEqual(bridge.current(db)["input_fingerprint"], config["fingerprint"])
                manifest.write_text(json.dumps(dict(config, seed=43)))
                with self.assertRaisesRegex(ValueError, "manifest"):
                    init()
