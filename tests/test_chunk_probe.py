import json
import tempfile
import unittest
from pathlib import Path

from asmg.backend import Reply
from asmg.chunk_probe import MAX_CHUNKS, OTHER, chunk_probe, split


class Fake:
    """Chunk calls cite the first file listed in the prompt; the merge call cites a path from a chunk list."""
    def __init__(self, bad_merge=False):
        self.prompts, self.bad_merge = [], bad_merge

    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True):
        self.prompts.append(prompt)
        if "ONE DIRECTORY" in prompt:
            path = prompt.split("FILES (", 1)[1].split("\n")[1]
            cap = {"name": "sql work", "weight": .5, "distillable": .8, "distill_reason": "r", "rationale": "x", "paths": [path]}
            return Reply(json.dumps([cap]), cost=.01)
        if self.bad_merge:
            return Reply("")
        path = json.loads(prompt.split("CHUNK ", 1)[1].split("\n")[1])["paths"][0]
        return Reply(json.dumps([{"name": "sql", "weight": .9, "distillable": .8, "distill_reason": "r",
                                  "rationale": "x", "paths": [path]}]), cost=.02)


def repo(d, dirs):
    root = Path(d, "env")
    for i in range(dirs):
        (root / f"d{i}").mkdir(parents=True)
        for j in range(dirs - i):   # d0 has the most files
            (root / f"d{i}" / f"f{j}.sql").write_text("select 1;\n")
    return root


class Flaky:
    def __init__(self, replies): self.replies = list(replies)
    def complete(self, *a, **k): return Reply(self.replies.pop(0))


class TestAsk(unittest.TestCase):
    def test_retries_invalid_json_once(self):
        from asmg.chunk_probe import _ask
        self.assertEqual(_ask(Flaky(['[{"name": "a" "x"}]', "[]"]), "m", "p", 0)[1], [])
        with self.assertRaises(RuntimeError):
            _ask(Flaky(["", "oops"]), "m", "p", 0)


class TestChunkProbe(unittest.TestCase):
    def test_split_caps_chunks_and_keeps_every_file(self):
        with tempfile.TemporaryDirectory() as d:
            v = split(repo(d, 12))
        self.assertEqual(len(v.chunks), MAX_CHUNKS)
        self.assertEqual(v.chunks[-1].name, OTHER)
        self.assertEqual(v.chunks[0].name, "d0")
        self.assertEqual(sum(len(c.files) for c in v.chunks), v.total_useful)

    def test_probe_logs_chunks_then_merge_atomically(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "log.jsonl")
            caps = chunk_probe(repo(d, 3), Fake(), log_path=log, source="o/r")
            rows = [json.loads(l) for l in log.read_text().splitlines()]
        self.assertEqual([r["kind"] for r in rows], ["chunk"] * 3 + ["merge"])
        self.assertEqual(caps[0].name, "sql")
        self.assertEqual(rows[-1]["source"], "o/r")
        self.assertIn("CHUNK d0", rows[-1]["prompt"])  # merge sees the chunk labels

    def test_failed_merge_logs_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "log.jsonl")
            with self.assertRaises(RuntimeError):
                chunk_probe(repo(d, 3), Fake(bad_merge=True), log_path=log)
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
