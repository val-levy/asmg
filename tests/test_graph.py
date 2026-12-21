import unittest

from asmg.graph import Edge, EdgeKind, ModelNode, adaptiveSpecializedModelGraph

E = EdgeKind.ESCALATES_TO


def graph(*ids):
    g = adaptiveSpecializedModelGraph()
    for i in ids:
        g.pushASMG(ModelNode(id=i, version="1"))
    return g


class TestGraph(unittest.TestCase):
    def test_push_duplicate_raises(self):
        g = graph("a")
        with self.assertRaises(ValueError):
            g.pushASMG(ModelNode(id="a", version="2"))

    def test_edge_is_directed(self):
        g = graph("a", "b")
        g.add_edge("a", "b", E)
        self.assertIn(Edge("a", "b", E), g.edges)
        self.assertNotIn(Edge("b", "a", E), g.edges)

    def test_add_edge_unknown_node_raises(self):
        g = graph("a")
        with self.assertRaises(KeyError):
            g.add_edge("a", "missing", E)
        with self.assertRaises(KeyError):
            g.add_edge("missing", "a", E)

    def test_duplicate_edge_is_noop(self):
        g = graph("a", "b")
        g.add_edge("a", "b", E)
        g.add_edge("a", "b", E)
        self.assertEqual(len(g.edges), 1)

    def test_pop_removes_attached_edges(self):
        g = graph("a", "b", "c")
        g.add_edge("a", "b", E)
        g.add_edge("c", "a", E)
        g.add_edge("b", "c", E)
        g.popASMG("a")
        self.assertEqual(g.edges, {Edge("b", "c", E)})

    def test_remove_edge(self):
        g = graph("a", "b")
        g.add_edge("a", "b", E)
        g.remove_edge("a", "b", E)
        self.assertEqual(g.edges, set())


    def test_push_rejects_non_node(self):
        g = graph()
        for bad in (None, {"id": "a"}, "a"):
            with self.assertRaises(TypeError):
                g.pushASMG(bad)

    def test_push_rejects_bad_id_and_version(self):
        g = graph()
        for field in ("id", "version"):
            for bad, exc in (("", ValueError), (None, TypeError), (5, TypeError)):
                kw = {"id": "a", "version": "1", field: bad}
                with self.assertRaises(exc):
                    g.pushASMG(ModelNode(**kw))
        self.assertEqual(g.graph, {})

    def test_pop_unknown_raises_and_changes_nothing(self):
        g = graph("a", "b")
        g.add_edge("a", "b", E)
        with self.assertRaises(KeyError):
            g.popASMG("missing")
        self.assertEqual(set(g.graph), {"a", "b"})
        self.assertEqual(g.edges, {Edge("a", "b", E)})

    def test_remove_missing_edge_raises(self):
        g = graph("a", "b")
        with self.assertRaises(KeyError):
            g.remove_edge("a", "b", E)

    def test_failed_add_edge_leaves_no_edge(self):
        g = graph("a")
        with self.assertRaises(KeyError):
            g.add_edge("a", "missing", E)
        self.assertEqual(g.edges, set())


    def test_pop_rejects_bad_id(self):
        g = graph("a")
        for bad, exc in (("", ValueError), (None, TypeError), (5, TypeError)):
            with self.assertRaises(exc):
                g.popASMG(bad)
        self.assertEqual(set(g.graph), {"a"})

    def test_edge_rejects_bad_ids_and_kind(self):
        g = graph("a", "b")
        for method in (g.add_edge, g.remove_edge):
            for src, dst, kind, exc in (
                ("", "b", E, ValueError),
                ("a", None, E, TypeError),
                (5, "b", E, TypeError),
                ("a", "b", "escalates_to", TypeError),
                ("a", "b", None, TypeError),
            ):
                with self.assertRaises(exc):
                    method(src, dst, kind)
        self.assertEqual(g.edges, set())

    def test_self_loop_rejected(self):
        g = graph("a")
        with self.assertRaises(ValueError):
            g.add_edge("a", "a", E)
        self.assertEqual(g.edges, set())


if __name__ == "__main__":
    unittest.main()
