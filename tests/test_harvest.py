import json
import os
import tempfile
import unittest
from pathlib import Path

from asmg.backend import Reply
from asmg.harvest import harvest
from asmg.probe import census

REPLY = '[{"name":"x","weight":0.5,"rationale":"r","paths":["a.py"]}]'


class Fake:
    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True):
        return Reply(REPLY, cost=1.0)


def fake_clone(name, dest):
    if name == "bad/repo":
        raise RuntimeError("clone failed")
    dest.mkdir()
    (dest / "a.py").write_text("x = 1\n")


class TestHarvest(unittest.TestCase):
    def test_skips_done_survives_failures_respects_budget(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "p.jsonl"
            s = harvest(["o/one", "bad/repo", "o/two", "o/three"], Fake(), "m", log, max_cost=2.0,
                        workers=1, clone=fake_clone)
            self.assertEqual((s["probed"], s["failed"], s["skipped_budget"]), (2, 1, 1))
            self.assertEqual(s["cost"], 2.0)
            sources = [json.loads(l)["source"] for l in log.read_text().splitlines()]
            self.assertEqual(sources, ["o/one", "o/two"])
            s2 = harvest(["o/one", "o/two", "o/three"], Fake(), "m", log, max_cost=9, workers=1, clone=fake_clone)
            self.assertEqual((s2["already_done"], s2["probed"]), (2, 1))

    def test_other_models_rows_do_not_block(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "p.jsonl"
            harvest(["o/one"], Fake(), "sonnet", log, max_cost=9, workers=1, clone=fake_clone)
            s = harvest(["o/one"], Fake(), "haiku", log, max_cost=9, workers=1, clone=fake_clone)
            s2 = harvest(["o/one"], Fake(), "haiku", log, max_cost=9, workers=1, clone=fake_clone)
        self.assertEqual((s["probed"], s2["already_done"]), (1, 1))

    def test_rejects_malformed_names_before_doing_anything(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                harvest(["o/one", "HTTP 403: rate limit"], Fake(), "m", Path(d) / "p.jsonl", clone=fake_clone)
            self.assertFalse((Path(d) / "p.jsonl").exists())

    def test_old_version_rows_are_reprobed(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "p.jsonl"
            log.write_text(json.dumps({"source": "o/one", "probe_version": "0-old", "model": "m"}) + "\n"
                           + json.dumps({"source": "o/two"}) + "\n")  # no version field = also old
            s = harvest(["o/one", "o/two"], Fake(), "m", log, max_cost=9, workers=1, clone=fake_clone)
        self.assertEqual((s["already_done"], s["probed"]), (0, 2))


class TestCensusSafety(unittest.TestCase):
    def test_symlinks_and_huge_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "secret.txt"
            secret.write_text("TOP SECRET")
            repo = Path(d) / "repo"
            repo.mkdir()
            (repo / "ok.py").write_text("x = 1\n")
            os.symlink(secret, repo / "link.txt")
            (repo / "huge.txt").write_text("a" * 1_100_000)
            c = census(repo)
        self.assertEqual(c.files, ["ok.py"])
        self.assertNotIn("TOP SECRET", json.dumps(c.__dict__))


if __name__ == "__main__":
    unittest.main()
