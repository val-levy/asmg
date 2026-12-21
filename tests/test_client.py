import os
import signal
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock

from asmg import cli, client, server


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = mock.patch.dict(os.environ, {"ASMG_HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)
        self.home = server.asmg_home()


class InProcess(Base):
    def setUp(self):
        super().setUp()
        n = len(server.ROUTES)

        @server.route("POST", r"/v1/t/stream")
        def _s(ctx):
            ctx.json()   # read the body: closing with it unread can RST the client mid-send
            emit = ctx.sse()
            emit("step", {"text": "hello\x1b[31m", "node": "n1"})
            emit("done", {"ok": True})

        @server.route("POST", r"/v1/t/bad")
        def _b(ctx):
            ctx.json()
            ctx.sse()
            ctx.h.wfile.write(b"event: x\ndata: not-json\n\n")

        @server.route("POST", r"/v1/t/echo")
        def _e(ctx):
            return 200, ctx.json()

        self.addCleanup(lambda: server.ROUTES.__delitem__(slice(n, None)))
        self.t = threading.Thread(target=server.serve, kwargs={"idle": 3})
        self.t.start()
        self.addCleanup(self.t.join, 10)
        for _ in range(50):
            if server.sock_path().exists():
                break
            time.sleep(0.1)

    def test_call_and_stream(self):
        self.assertEqual(client.call("GET", "/v1/status")[0], 200)
        self.assertEqual(client.call("POST", "/v1/t/echo", {"a": 1}), (200, {"a": 1}))
        self.assertEqual(client.call("GET", "/v1/nope")[0], 404)
        self.assertEqual(list(client.stream("POST", "/v1/t/stream", {})),
                         [("step", {"text": "hello\x1b[31m", "node": "n1"}), ("done", {"ok": True})])
        with self.assertRaisesRegex(RuntimeError, "malformed"):
            list(client.stream("POST", "/v1/t/bad", {}))
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            list(client.stream("POST", "/v1/missing", {}))

    def test_cli_run_strips_escapes_and_nodes_path_is_quoted(self):
        with mock.patch("builtins.print") as p:
            with mock.patch.object(client, "stream", return_value=iter([("step", {"text": "a\x1b[31mb", "node": "n"})])):
                cli.main(["run", "hi"])
        out = " ".join(str(c.args[0]) for c in p.call_args_list)
        self.assertNotIn("\x1b", out)
        self.assertIn("a?[31mb", out)
        with mock.patch.object(client, "call", return_value=(404, {"error": "no node"})) as c:
            with self.assertRaises(SystemExit):
                cli.main(["nodes", "../x"])
        self.assertEqual(c.call_args.args[1], "/v1/nodes/..%2Fx")


class Autostart(Base):
    def test_spawns_once_releases_lock_and_log_is_private(self):
        os.environ["ASMG_IDLE"] = "3"
        self.addCleanup(os.environ.pop, "ASMG_IDLE", None)
        try:
            ths = [threading.Thread(target=client.ensure_server) for _ in range(3)]
            [t.start() for t in ths]
            [t.join(30) for t in ths]
            self.assertEqual(client.call("GET", "/v1/status")[0], 200)
            self.assertFalse((self.home / "server.lock").exists())
            self.assertEqual(stat.S_IMODE(os.stat(self.home / "server.log").st_mode), 0o600)
            pid = int((self.home / "asmg.pid").read_text())
        finally:
            try:
                os.kill(int((self.home / "asmg.pid").read_text()), signal.SIGTERM)
            except (OSError, ValueError):
                pass
        for _ in range(50):
            if not server.sock_path().exists():
                break
            time.sleep(0.1)
        self.assertFalse(server.sock_path().exists())
        self.assertTrue(pid)

    def test_stale_lock_recovered(self):
        self.home.mkdir(exist_ok=True)
        (self.home / "server.lock").write_text("2999999")   # no such pid
        with mock.patch.object(client, "_spawn") as sp, mock.patch.object(client, "_alive", side_effect=[False] * 4 + [True] * 3):
            client.ensure_server()
        sp.assert_called_once()
        self.assertFalse((self.home / "server.lock").exists())

    def test_start_failure_raises_and_releases_lock(self):
        with mock.patch.object(client, "_spawn"), mock.patch.object(client, "START_WAIT", 0.3):
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                client.ensure_server()
        self.assertFalse((self.home / "server.lock").exists())

    def test_mcp_missing_module(self):
        with mock.patch.dict("sys.modules", {"asmg.mcp": None}):   # None = import blocked
            with self.assertRaises(SystemExit):
                cli.main(["mcp"])


if __name__ == "__main__":
    unittest.main()
