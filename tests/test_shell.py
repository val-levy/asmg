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

    def test_harness_refuses_control_characters_and_unparseable_commands(self):
        with tempfile.TemporaryDirectory() as d:
            msgs = []
            p = ("```sh\ntouch pwned\x1b[2K\rls\n```\n"      # ESC and CR in a command: could rewrite the approval prompt
                 "```file:a\x1b[31m.txt\nhi\n```\n"        # ESC in a path
                 "```sh\necho 'unbalanced\n```\n")          # shlex cannot parse it
            self.assertEqual(shell.harness(p, d, lambda q: True, msgs.append), 0)
            self.assertFalse((Path(d) / "pwned").exists())
            self.assertEqual(len(msgs), 3)
            self.assertTrue(all(m.startswith("refused") for m in msgs))

    def test_harness_shows_exact_argv_and_strips_controls_from_what_it_shows(self):
        with tempfile.TemporaryDirectory() as d:
            msgs = []
            self.assertEqual(shell.harness("```sh\necho 'a b'\n```", d, lambda q: True, msgs.append), 1)
            self.assertEqual(msgs[0], "$ echo 'a b'")
            msgs.clear()
            p = "```file:ok.txt\nhi\x1b]0;title\x07there \u202eevil\n```"
            self.assertEqual(shell.harness(p, d, lambda q: False, msgs.append), 0)   # declined, only displayed
            self.assertFalse(shell.CTRL.search("".join(msgs)))


if __name__ == "__main__":
    unittest.main()
