import tempfile
import unittest
from unittest import mock

from asmg import cli, lib_match, library
from asmg.backend import Reply
from asmg.graph import ModelNode


class Fake:
    def __init__(self, text): self.text, self.calls = text, 0
    def complete(self, *a, **k):
        self.calls += 1
        return Reply(self.text)


class TestLibrary(unittest.TestCase):
    def test_library_match_flow(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"ASMG_HOME": d}):
            library.init_library()
            library.init_library()  # idempotent
            library.add_node(ModelNode("tw", "1", domain="tests", capabilities=["write unit tests"]))
            self.assertEqual({n.id for n, _ in library.list_nodes()}, {"probe-student", "tw"})
            self.assertEqual(list(library.load_graph().graph), ["tw"])  # meta excluded
            caps = [{"name": "Unit  Tests"}, {"name": "UI"}]
            be = Fake('{"A1": {"b": "B1", "grade": "partial"}, "A2": null}')
            r = lib_match.match_caps(caps, be)
            self.assertEqual([e["cap"] for e in r["partial"]], ["Unit  Tests"])
            self.assertEqual([e["cap"] for e in r["missing"]], ["UI"])
            r = lib_match.match_caps(caps, be)  # table hit: no second judge call
            self.assertEqual(be.calls, 1)
            cli.ask_partials(r["partial"], "repo", input_fn=lambda _: "r")
            with library.connect() as c:
                self.assertEqual(c.execute("SELECT decision FROM capability_match WHERE node_id='tw'").fetchone()[0], "retrain")
                self.assertEqual(c.execute("SELECT count(*) FROM retrain_requests").fetchone()[0], 1)
            library.remove_node("tw")
            with library.connect() as c:
                self.assertEqual(c.execute("SELECT count(*) FROM capability_match WHERE node_id='tw'").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
