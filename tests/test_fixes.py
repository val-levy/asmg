"""Regressions for the review findings that the adversarial suite does not cover. Stub backends, temp ASMG_HOME, no network."""
import dataclasses
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from asmg import api_probe, api_run, cli, hub, library, probe, server, stub
from asmg.graph import ModelNode
from tests.test_api_run import Base

ROOT = str(Path(__file__).resolve().parent.parent)


class Validate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"ASMG_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.home = Path(tmp.name)

    def test_bad_nodes_rejected_before_install(self):
        ok = ModelNode(id="n", version="1", domain="d", capabilities=["c"], model_ref="o/m")
        for field, val in (("capabilities", [1]), ("capabilities", "abc"), ("domain", None), ("domain", ""), ("weights_bytes", -1),
                           ("weights_bytes", True), ("weights_bytes", 2**60), ("kv_bytes_per_token", -5), ("load_seconds", "x"),
                           ("load_seconds", float("nan")), ("tokens_per_second", float("inf")), ("input_schema", []), ("stats", {"a": 1}),
                           ("id", "../x"), ("version", "A"), ("model_ref", 5), ("limitations", [None])):
            with self.assertRaises(ValueError, msg=(field, val)):
                library.add_node(dataclasses.replace(ok, **{field: val}))
        self.assertEqual(library.list_nodes(), [])
        library.add_node(ok)

    def test_corrupt_node_json_does_not_break_the_rest(self):
        library.add_node(ModelNode(id="good", version="1", domain="d"))
        library.add_node(ModelNode(id="bad", version="1", domain="d"))
        p = self.home / "library" / "bad" / "1" / "node.json"
        d = json.loads(p.read_text())
        d["capabilities"] = [1]
        p.write_text(json.dumps(d))
        with mock.patch("sys.stderr"):
            self.assertEqual([n.id for n, _ in library.list_nodes()], ["good"])
        p.write_text("{not json")
        with mock.patch("sys.stderr"):
            self.assertEqual([n.id for n, _ in library.list_nodes()], ["good"])

    def test_install_is_atomic(self):
        def boom(t):
            (t / "half").write_text("x")
            raise RuntimeError("convert failed")
        with self.assertRaises(RuntimeError):
            library.add_node(ModelNode(id="n", version="1"), build=boom)
        self.assertEqual(library.list_nodes(), [])
        self.assertFalse((self.home / "library" / "n" / "1").exists())
        self.assertEqual([p.name for p in self.home.iterdir() if p.name.startswith(".add-")], [])

    def test_remote_model_ref_must_be_a_repo_id(self):
        base = dataclasses.asdict(ModelNode(id="n", version="1", domain="d"))
        for ref in ("/etc/passwd", "../x", "~/m", "a/b/c", "file:///x", "o/..", "x" * 300):
            with self.assertRaises(ValueError, msg=ref):
                hub._node_from_json({**base, "model_ref": ref})
        hub._node_from_json({**base, "model_ref": "mlx-community/Qwen2.5-7B-Instruct-4bit"})

    def test_home_is_private(self):
        shutil_home = self.home / "fresh"
        with mock.patch.dict(os.environ, {"ASMG_HOME": str(shutil_home)}):
            library.connect().close()
            self.assertEqual(stat.S_IMODE(os.stat(shutil_home).st_mode), 0o700)

    def test_partial_hub_install_is_redone(self):
        d = self.home / "library" / "n" / "1"
        (d / "adapter_peft").mkdir(parents=True)
        (d / "provenance.json").write_text(json.dumps({"hub": {"repo": "o/n"}}))
        self.assertEqual(hub._pinned_repo(d), "o/n")
        self.assertIsNone(hub._pinned_repo(self.home))


class Secrets(unittest.TestCase):
    def test_secret_files_are_never_read(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for rel in (".env", ".env.local", ".aws/credentials", ".ssh/id_rsa", "id_ed25519", "k.pem", ".netrc", "config/credentials.json", ".npmrc"):
                (t / rel).parent.mkdir(parents=True, exist_ok=True)
                (t / rel).write_text("SECRETVALUE")
            (t / "app.py").write_text("print('hello')\n")
            texts = probe.read_texts(t)
            self.assertEqual(list(texts), ["app.py"])
            self.assertNotIn("SECRETVALUE", probe.build_prompt(probe.census(t)))
            (t / "id_utils.py").write_text("x = 1\n")
            self.assertIn("id_utils.py", probe.read_texts(t))


class Cli(unittest.TestCase):
    def test_lib_list_strips_terminal_escapes(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"ASMG_HOME": t}):
            library.add_node(ModelNode(id="n", version="1", domain="\x1b]0;PWNED\x07\x1b[2J\x9b31m", model_ref="o/m"))
            out = StringIO()
            with redirect_stdout(out):
                cli._lib(["list"])
            for bad in ("\x1b", "\x9b", "\x07"):
                self.assertNotIn(bad, out.getvalue())


class Stop(unittest.TestCase):
    def test_stale_pid_file_never_kills_an_unrelated_process(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"ASMG_HOME": t}):
            victim = subprocess.Popen(["sleep", "60"])
            try:
                server.pid_path().write_text(str(victim.pid))
                with self.assertRaises(SystemExit):
                    server.main(["stop"])
                time.sleep(0.2)
                self.assertIsNone(victim.poll(), "stop signalled a process that is not the asmg server")
                self.assertFalse(server.pid_path().exists())   # stale file cleaned up
                for junk in ("0", "-1", "1", "x"):
                    server.pid_path().write_text(junk)
                    with mock.patch("os.kill") as k, self.assertRaises(SystemExit):
                        server.main(["stop"])
                    k.assert_not_called()
            finally:
                victim.kill()
                victim.wait()

    def test_python_m_asmg_server_serves_the_registered_routes(self):
        with tempfile.TemporaryDirectory() as t:
            env = {**os.environ, "ASMG_HOME": t, "PYTHONPATH": ROOT}
            p = subprocess.Popen([sys.executable, "-m", "asmg.server"], cwd=t, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(100):
                    if (Path(t) / "asmg.sock").exists():
                        break
                    time.sleep(0.1)
                time.sleep(0.3)
                with mock.patch.dict(os.environ, {"ASMG_HOME": t}):
                    self.assertEqual(server._call("GET", "/v1/models")[0], 200)
            finally:
                p.terminate()
                p.wait(10)


class Idle(unittest.TestCase):
    def test_background_job_keeps_the_server_alive(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"ASMG_HOME": t}):
            srv = server.Server(server.sock_path())
            self.addCleanup(srv.server_close)
            srv.last -= 100
            server._bg.update(n=0, last=0.0)   # other tests' jobs leave a timestamp
            self.assertGreater(srv.idle_for(), 50)
            server.bg(1)
            try:
                self.assertEqual(srv.idle_for(), 0)
            finally:
                server.bg(-1)
            self.assertLess(srv.idle_for(), 1)   # the clock restarts when the job ends, so the client can still poll its result

    def test_job_thread_counts_as_activity(self):
        gate = threading.Event()
        api_probe._jobs.clear()
        self.addCleanup(api_probe._jobs.clear)
        n0 = server._bg["n"]
        jid = api_probe._start("x", lambda say: gate.wait(5))
        self.assertEqual(server._bg["n"], n0 + 1)
        gate.set()
        for _ in range(100):
            if server._bg["n"] == n0:
                break
            time.sleep(0.02)
        self.assertEqual(server._bg["n"], n0)
        self.assertEqual(api_probe._jobs[jid]["state"], "done")


class StaleHandle(Base):
    def test_new_version_of_a_loaded_node_reloads(self):
        self.events("write sql queries", "sql-helper")
        self.assertEqual(api_run._sig["sql-helper"][0], "1")
        old, _ = library.get_node("sql-helper")
        library.add_node(dataclasses.replace(old, version="2"))
        self.assertTrue(self.local.live)
        evs = self.events("write sql queries", "sql-helper")
        self.assertEqual(evs[-1][1]["status"], "ok")
        self.assertEqual(api_run._sig["sql-helper"][0], "2")
        self.assertEqual(api_run._memory().loaded.keys(), {"sql-helper"})
        self.assertEqual(len(api_run._handles), 1)


if __name__ == "__main__":
    unittest.main()
