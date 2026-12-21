import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asmg import router, scheduler, shell, stub
from asmg.router import PlanError, Step


def nodes():
    return {n.id: n for n in stub.nodes()}


class Shell(unittest.TestCase):
    def test_scheduler_order(self):
        ns = nodes()
        a = Step("a", "sql-helper", [], "x", 1)
        b = Step("b", "py-refactor", [], "x", 1)
        c = Step("c", "sql-helper", ["b"], "x", 1)
        d = Step("d", "doc-writer", [], "x", 1)
        # cold: cheapest load first (doc 0.8); then same node/lower load; c waits on b
        self.assertEqual([s.id for s in scheduler.order([a, b, c, d], set(), ns)], ["d", "a", "b", "c"])
        # warm py-refactor wins, then sql grouping
        self.assertEqual([s.id for s in scheduler.order([a, b, c, d], {"py-refactor"}, ns)], ["b", "d", "a", "c"])

    def test_eviction(self):
        ns = nodes()
        mem = scheduler.Memory(budget=4 * 10**9)
        for i in ("py-refactor", "test-writer"):
            mem.ensure(ns[i], ns)
        # needed node survives even though the other is warmer
        self.assertEqual(mem.ensure(ns["sql-helper"], ns, needed={"py-refactor"}), ["test-writer"])
        # nothing needed: lowest score (older use, cheaper reload per byte) goes
        self.assertEqual(len(mem.ensure(ns["test-writer"], ns)), 1)
        with self.assertRaises(MemoryError):
            scheduler.Memory(10).ensure(ns["doc-writer"], ns)

    def test_plan_validation(self):
        ok = '{"steps":[{"id":"a","node":"n1","depends_on":[],"instruction":"i","confidence":0.9}],"escalate":false}'
        self.assertFalse(router.parse_plan(ok, {"n1"}).escalate)
        self.assertTrue(router.parse_plan(ok.replace("0.9", "0.1"), {"n1"}).escalate)  # low confidence
        for bad in ("nope", ok.replace("n1", "zz"), ok.replace('"depends_on":[]', '"depends_on":["a"]'),
                    ok.replace("0.9", "7"), '{"steps":[]}'):
            with self.assertRaises(PlanError):
                router.parse_plan(bad, {"n1"})

    def test_override_is_one_shot_and_logged(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"ASMG_HOME": d}):
            out = []
            sh = shell.Shell(stub.nodes(), stub.StubBackend(), cwd=d, say=out.append, ask=lambda q: False)
            sh.command("/node sql-helper")
            sh.turn("write unit tests")
            self.assertEqual(sh.active, "sql-helper")
            self.assertIsNone(sh.pending)
            sh.turn("write unit tests")
            self.assertEqual(sh.active, "test-writer")  # router resumed
            from asmg import library
            rows = library.connect().execute("SELECT override_node, outcome FROM router_log").fetchall()
            self.assertEqual(rows, [("sql-helper", "declined"), (None, "declined")])

    def test_bare_node_lists_and_ctrl_c_cancels(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"ASMG_HOME": d}):
            out = []
            def interrupt(q):
                raise KeyboardInterrupt
            sh = shell.Shell(stub.nodes(), stub.StubBackend(), cwd=d, say=out.append, ask=interrupt)
            self.assertTrue(sh.command("/node"))
            self.assertTrue(any("py-refactor" in x for x in out))
            sh.turn("clear")  # stub proposes an edit -> ask() raises KeyboardInterrupt
            self.assertIn("cancelled", out)

    def test_harness_refuses_escape(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
            os.symlink(outside, Path(d) / "link")
            msgs = []
            p = "```file:../x.txt\nhi\n```\n```file:link/y.txt\nhi\n```\n```file:ok.txt\nhi\n```"
            self.assertEqual(shell.harness(p, d, lambda q: True, msgs.append), 1)
            self.assertFalse((Path(outside) / "y.txt").exists())
            self.assertEqual((Path(d) / "ok.txt").read_text(), "hi\n")


if __name__ == "__main__":
    unittest.main()
