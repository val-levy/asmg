import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asmg import router, router_train, shell, stub


class RouterTrain(unittest.TestCase):
    def test_export_weights_filters_and_swap(self):
        ns = {n.id: n for n in stub.nodes()}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"ASMG_HOME": d}):
            be, nl = stub.StubBackend(), list(ns.values())
            rows = []
            for msg, ov in [("write sql queries", None), ("write sql queries", None), ("write unit tests", "test-writer"),
                            ("write unit tests", "test-writer"), ("write docstrings", None)]:
                plan, row = router.route(msg, nl, be, "teacher-stub", ov)
                rows.append(row)
            for r, o in zip(rows, ["applied", "declined", "applied", "error: x", "applied"]):
                router.set_outcome(r, o)
            router.route("write sql queries", nl, be, "other-teacher")  # filtered out by teacher
            res = router_train.export(Path(d) / "out", "teacher-stub", ns, valid_every=5)
            train = [json.loads(x) for x in (Path(d) / "out" / "train.jsonl").read_text().splitlines()]
            valid = (Path(d) / "out" / "valid.jsonl").read_text().splitlines()
            # applied no-override = 1; declined no-override = 0; override applied = 3; override errored = 1; row 5 -> valid
            self.assertEqual((res["rows"], res["train"], len(valid)), (5, 1 + 3 + 1, 1))
            self.assertEqual([m["role"] for m in train[0]["messages"]], ["user", "assistant"])
            self.assertEqual(json.loads(train[1]["messages"][1]["content"])["steps"][0]["reason"], "user /node override")
            self.assertIn("-m mlx_lm.lora", router_train.train_cmd("data"))

            # swap: no router node -> None; good local plan skips the teacher; bad/low-confidence falls back
            self.assertIsNone(router_train.local_router())
            good = lambda p: json.dumps({"steps": [{"id": "a", "node": "sql-helper", "depends_on": [],
                                                    "instruction": "i", "confidence": 0.9}], "escalate": False})
            boom = mock.Mock(side_effect=RuntimeError)
            plan, row = router.route("write sql queries", nl, boom, "teacher-stub", local=good)
            self.assertEqual(plan.steps[0].node, "sql-helper")
            boom.complete.assert_not_called()
            for bad in (lambda p: "garbage", (lambda p: 1 / 0), lambda p: good(p).replace("0.9", "0.1")):
                plan, _ = router.route("write sql queries", nl, be, "teacher-stub", local=bad)
                self.assertTrue(plan.steps)  # teacher answered
            from asmg import library
            who = [r[0] for r in library.connect().execute("SELECT teacher_model FROM router_log ORDER BY id")]
            self.assertEqual(who.count("local:router"), 1)


if __name__ == "__main__":
    unittest.main()
