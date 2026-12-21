import json
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from asmg import probe as probe_mod
from asmg.backend import Reply
from asmg.probe import PROBE_VERSION, Capability, build_prompt, template_hash, census, parse_capabilities, probe, verify, LangStats, RepoFacts, Symbol, extract_facts, score_capabilities

SRC = '''import os
from json import loads

def f():
    """doc"""
    return 1

class A:
    def m(self):
        pass
'''


class TestExtractFacts(unittest.TestCase):
    def test_extracts_languages_symbols_imports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_text(SRC)
            (root / "bad.py").write_text("def (:")
            (root / "test_a.py").write_text("x = 1\n")
            (root / "README.md").write_text("# hi\n")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "skip.py").write_text("x = 1\n")
            facts = extract_facts(root)
        self.assertEqual(facts.languages["python"].files, 3)
        self.assertEqual({(s.name, s.kind) for s in facts.symbols},
                         {("f", "function"), ("A", "class"), ("m", "method")})
        self.assertTrue(next(s for s in facts.symbols if s.name == "f").docstring)
        self.assertEqual(facts.imports, {"os": 1, "json": 1})
        self.assertEqual(facts.test_files, 1)
        self.assertEqual(facts.unparsed, ["bad.py"])


class TestScoreCapabilities(unittest.TestCase):
    def test_weights_and_ordering(self):
        facts = RepoFacts(root="x", languages={"python": LangStats(4, 300), "rust": LangStats(1, 100)},
                          test_files=1,
                          symbols=[Symbol("a.py", "f", "function", 1, True, 10),
                                   Symbol("a.py", "g", "function", 20, False, 100)])
        caps = {c.name: c.weight for c in score_capabilities(facts)}
        self.assertEqual(caps["code:python"], 0.75)
        self.assertEqual(caps["docstring"], 0.5)          # 1 of 2 undocumented
        self.assertEqual(caps["refactor"], 1.0)           # 5 * 1/2, capped
        self.assertAlmostEqual(caps["test-writing"], 1 - 1 / 4)  # 5 code files - 1 test = 4 src
        self.assertNotIn("docs", caps)                    # no markdown
        ws = [c.weight for c in score_capabilities(facts)]
        self.assertEqual(ws, sorted(ws, reverse=True))

    def test_empty_repo(self):
        self.assertEqual(score_capabilities(RepoFacts(root="x")), [])


class FakeBackend:
    def __init__(self, text):
        self.text, self.prompts = text, []

    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True):
        self.prompts.append(prompt)
        return Reply(self.text, cost=0.01, seconds=0.1)


class TestLLMProbe(unittest.TestCase):
    def _repo(self, d):
        root = Path(d, "env")
        root.mkdir()
        (root / "README.md").write_text("# Ops runbooks\n")
        (root / "a.sql").write_text("select 1;\n")
        (root / "b.sql").write_text("select 2;\n")
        (root / "bad.bin").write_bytes(b"\xff\xfe\x00")
        return root

    def test_census_is_language_agnostic(self):
        with tempfile.TemporaryDirectory() as d:
            c = census(self._repo(d))
        self.assertEqual(c.files, ["README.md", "a.sql", "b.sql"])  # binary skipped
        self.assertEqual(c.extensions[".sql"], 2)
        self.assertIn("README.md", c.key_files)
        self.assertIn("a.sql", c.samples)

    def test_sampler_skips_noise_and_is_proportional(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "env")
            (root / "sql").mkdir(parents=True)
            (root / "dart").mkdir()
            for i in range(60):
                (root / "dart" / f"w{i:02}.dart").write_text("class W {}\n")
            for i in range(20):
                (root / "sql" / f"m{i:02}.sql").write_text("select 1;\n")
            (root / "logo.svg").write_text("<svg/>")
            (root / "pubspec.lock").write_text("x")
            (root / "a.g.dart").write_text("gen")
            c = census(root)
        ext = lambda e: sum(r.endswith(e) for r in c.samples)
        self.assertEqual(len(c.samples), 25)
        self.assertEqual((ext(".dart"), ext(".sql")), (19, 6))  # 60:20 of 25 slots (largest remainder)
        self.assertFalse({"logo.svg", "pubspec.lock", "a.g.dart"} & set(c.samples) & set(c.tree))
        self.assertIn("logo.svg", c.files)  # still citable/verifiable, just not shown

    def test_tree_covers_whole_repo_not_just_first_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "env")
            for top in ("a", "z"):
                (root / top).mkdir(parents=True)
                for i in range(200):
                    (root / top / f"f{i:03}.txt").write_text("x")
            c = census(root)
        self.assertEqual(len(c.tree), 300)
        self.assertTrue(any(t.startswith("z/") for t in c.tree))
        self.assertEqual(c.dirs, {"a": 200, "z": 200})

    def test_churn_from_git_history(self):
        def git(root, *a):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                            "-C", str(root), *a], check=True, capture_output=True)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "env")
            (root / "hot").mkdir(parents=True)
            (root / "cold").mkdir()
            git(root, "init", "-q")
            (root / "cold" / "c.txt").write_text("c")
            (root / "gone.txt").write_text("g")
            git(root, "add", "-A"); git(root, "commit", "-qm", "c0")
            for i in range(11):
                (root / "hot" / "h.txt").write_text(str(i))
                git(root, "add", "-A"); git(root, "commit", "-qm", f"c{i}")
            git(root, "rm", "-q", "gone.txt"); git(root, "commit", "-qm", "rm")
            c = census(root)
            few = Path(d, "few"); few.mkdir(); (few / "a.txt").write_text("a")
            git(few, "init", "-q"); git(few, "add", "-A"); git(few, "commit", "-qm", "x")
            nohist = census(few)
        self.assertEqual(c.commits, 13)
        self.assertEqual(c.churn, {"hot": 11, "cold": 1})        # deleted file not counted
        self.assertEqual(c.hot[0], ("hot/h.txt", 11))
        self.assertEqual((nohist.churn, nohist.commits), ({}, 0))  # too little history = no signal
        self.assertIn("RECENT ACTIVITY", build_prompt(c))
        self.assertNotIn("RECENT ACTIVITY (", build_prompt(nohist))

    def test_repo_config_cannot_run_programs(self):
        with tempfile.TemporaryDirectory() as d:
            root, marker = Path(d, "env"), Path(d, "PWNED")
            root.mkdir()
            hook = Path(d, "hook.sh")
            hook.write_text(f"#!/bin/sh\ntouch {marker}\nexit 0\n")
            hook.chmod(0o755)
            (root / "a.txt").write_text("x")
            for a in (["init", "-q"], ["add", "a.txt"], ["config", "core.fsmonitor", str(hook)]):
                subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"], capture_output=True)
            if not marker.exists():
                self.skipTest("this git version doesn't run fsmonitor on ls-files")
            marker.unlink()
            census(root)
            self.assertFalse(marker.exists(), "probing ran a program named by the repo's own git config")

    def test_signature_check_cannot_run_programs(self):
        with tempfile.TemporaryDirectory() as d:
            root, marker = Path(d, "env"), Path(d, "PWNED")
            root.mkdir()
            hook = Path(d, "gpg.sh")
            hook.write_text(f"#!/bin/sh\ntouch {marker}\nexit 0\n")
            hook.chmod(0o755)
            (root / "a.txt").write_text("x")
            git = lambda *a, **kw: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True,
                                                   text=True, **kw).stdout
            git("init", "-q"); git("add", "a.txt")
            sig = "gpgsig -----BEGIN PGP SIGNATURE-----\n \n abc\n -----END PGP SIGNATURE-----\n"
            body = f"tree {git('write-tree').strip()}\nauthor A <a@a> 0 +0000\ncommitter A <a@a> 0 +0000\n{sig}\nmsg\n"
            git("update-ref", "HEAD", git("hash-object", "-t", "commit", "-w", "--stdin", input=body).strip())
            git("config", "log.showSignature", "true"); git("config", "gpg.program", str(hook))
            git("log", "-1")
            if not marker.exists():
                self.skipTest("this git version doesn't run gpg.program here")
            marker.unlink()
            census(root)
            self.assertFalse(marker.exists(), "probing ran gpg.program named by the repo's own config")

    def test_symlinked_parent_cannot_reach_outside_files(self):
        with tempfile.TemporaryDirectory() as d:
            outside, root = Path(d, "outside"), Path(d, "env")
            outside.mkdir(); root.mkdir()
            (outside / "secret.txt").write_text("TOPSECRET")
            git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout
            git("init", "-q")
            (root / "ok.txt").write_text("fine")
            (root / "link").symlink_to(outside)
            blob = subprocess.run(["git", "hash-object", "-w", str(outside / "secret.txt")], cwd=root,
                                  capture_output=True, text=True, check=True).stdout.strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},link/secret.txt")
            c = census(root)
        self.assertEqual(c.files, ["ok.txt"])
        self.assertNotIn("TOPSECRET", json.dumps([c.samples, c.key_files]))

    def test_file_count_cap_and_prefix_reading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "env")
            root.mkdir()
            for i in range(20):
                (root / f"f{i:02}.txt").write_text("x")
            (root / "wide.txt").write_text("a" + "\u00e9" * 6000)    # 12 KB; the prefix cut lands mid-character
            (root / "nul.bin").write_bytes(b"ab\x00cd")
            with mock.patch.object(probe_mod, "MAX_FILES", 8):
                capped = census(root)
            full = census(root)
        self.assertLessEqual(len(capped.files), 8)     # 8 picked, minus any that turn out binary
        self.assertLess(len(capped.files), len(full.files))
        self.assertIn("wide.txt", full.files)          # cut multibyte char is not "binary"
        self.assertNotIn("nul.bin", full.files)
        self.assertEqual(len(full.samples["wide.txt"]), 1200)

    def test_verify_drops_hallucinated_and_malformed(self):
        raw = parse_capabilities('noise [{"name":"sql-gen","weight":2,"rationale":"r","paths":["a.sql","ghost.sql"]},'
                                 '{"name":"fake","weight":0.9,"paths":["ghost.sql"]},'
                                 '{"name":"nowt","paths":["a.sql"]}] trailing')
        caps = verify(raw, ["a.sql"])
        self.assertEqual([(c.name, c.weight, c.paths) for c in caps], [("sql-gen", 1.0, ["a.sql"])])
        self.assertEqual(parse_capabilities("not json"), [])

    def test_distillable_is_optional_and_clamped(self):
        raw = [{"name": "a", "weight": 0.5, "distillable": 1.7, "distill_reason": "templated", "paths": ["a.sql"]},
               {"name": "b", "weight": 0.4, "paths": ["a.sql"]},
               {"name": "c", "weight": 0.3, "distillable": "high", "paths": ["a.sql"]}]
        caps = {c.name: c for c in verify(raw, ["a.sql"])}
        self.assertEqual((caps["a"].distillable, caps["a"].distill_reason), (1.0, "templated"))
        self.assertEqual((caps["b"].distillable, caps["c"].distillable), (None, None))
        self.assertEqual(len(caps), 3)  # none dropped for a bad/missing distillable

    def test_empty_or_garbage_reply_raises_and_logs_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            log, repo = Path(d) / "p.jsonl", self._repo(d)
            for text in ("", "sorry, no", '[{"name":"x","weight":1,"paths":["ghost.txt"]}]'):
                with self.assertRaises(RuntimeError):
                    probe(repo, FakeBackend(text), "m", log)
            self.assertFalse(log.exists())

    def test_probe_logs_session(self):
        reply = '[{"name":"sql-gen","weight":0.8,"rationale":"sql files","paths":["a.sql"]}]'
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "logs" / "p.jsonl"
            fake = FakeBackend(reply)
            caps = probe(self._repo(d), fake, "m", log)
            row = json.loads(log.read_text())
        self.assertEqual(caps[0].name, "sql-gen")
        self.assertEqual((row["model"], row["reply"], row["prompt"]), ("m", reply, fake.prompts[0]))
        self.assertEqual(row["kept"][0]["name"], "sql-gen")
        self.assertEqual((row["probe_version"], row["temperature"]), (PROBE_VERSION, 0.0))
        self.assertEqual(row["template_hash"], template_hash())


if __name__ == "__main__":
    unittest.main()
