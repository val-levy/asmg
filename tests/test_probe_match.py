import unittest

from asmg.backend import Reply
from asmg.probe_match import match, score


class Fake:
    def __init__(self, text): self.text = text
    def complete(self, *a, **k): return Reply(self.text)


A = [{"name": "unit tests", "weight": .9, "distillable": .8}, {"name": "ui", "weight": .5, "distillable": .2}]
B = [{"name": "test writing", "weight": .7, "distillable": .6}]


class TestMatch(unittest.TestCase):
    def test_parse_and_clamp(self):
        self.assertEqual(match(A, B, Fake('{"A1": {"b": "B1", "grade": "partial"}, "A2": "B7"}')),
                         [(0, "partial"), (None, "none")])  # out-of-range -> no match

    def test_wrong_length_raises(self):
        with self.assertRaises(RuntimeError):
            match(A, B, Fake('{"A1": "B1"}'))

    def test_score(self):
        s = score(A, B, [0, None])
        self.assertEqual(s["name_match"], .5)
        self.assertAlmostEqual(s["weight_err"], .2)
        self.assertEqual(s["top3"], .5)


if __name__ == "__main__":
    unittest.main()
