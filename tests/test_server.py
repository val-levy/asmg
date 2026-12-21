import os
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock

from asmg import library, server, stub


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = mock.patch.dict(os.environ, {"ASMG_HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)
        for n in stub.nodes():
            library.add_node(n)

    def run_server(self, idle):
        t = threading.Thread(target=server.serve, kwargs={"idle": idle})
        t.start()
        for _ in range(50):
            if server.sock_path().exists() and stat.S_ISSOCK(os.stat(server.sock_path()).st_mode):
                break
            time.sleep(0.1)
        return t

    def test_endpoints_then_idle_exit_cleans_up(self):
        t = self.run_server(idle=2)
        self.assertEqual(stat.S_IMODE(os.stat(server.sock_path()).st_mode), 0o600)
        code, st = server._call("GET", "/v1/status")
        self.assertEqual((code, st["ok"], st["nodes"]), (200, True, len(stub.nodes())))
        self.assertEqual({n["id"] for n in server._call("GET", "/v1/nodes")[1]}, {n.id for n in stub.nodes()})
        self.assertEqual(server._call("GET", "/v1/nodes/sql-helper")[1]["id"], "sql-helper")
        self.assertEqual(server._call("GET", "/v1/nodes/nope")[0], 404)
        self.assertEqual(server._call("GET", "/v1/bogus")[0], 404)
        with self.assertRaises(RuntimeError):   # a second server must not take over
            server.serve(idle=1)
        t.join(10)   # no more requests: the idle timer ends it
        self.assertFalse(t.is_alive())
        self.assertFalse(server.sock_path().exists())
        self.assertFalse(server.pid_path().exists())

    def test_stale_socket_is_replaced(self):
        server.sock_path().touch()   # leftover file, nobody listening
        t = self.run_server(idle=1)
        self.assertEqual(server._call("GET", "/v1/status")[0], 200)
        t.join(10)
        self.assertFalse(t.is_alive())


if __name__ == "__main__":
    unittest.main()
