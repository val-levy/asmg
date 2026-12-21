import http.client
import json
import os
import socket
import stat
import threading
import time
import unittest
from unittest import mock

from asmg import server
from tests.test_api_run import Base


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Tcp(Base):
    idle = 30

    def setUp(self):
        super().setUp()
        self.port = free_port()
        made = []
        real = server.Server
        p = mock.patch.object(server, "Server", lambda path: made.append(real(path)) or made[-1])
        p.start()
        self.addCleanup(p.stop)
        self.made = made
        self.t = threading.Thread(target=server.serve, kwargs={"idle": self.idle, "tcp": self.port})
        self.t.start()
        for _ in range(50):
            if server.token_path().exists() and server.sock_path().exists():
                break
            time.sleep(0.1)
        time.sleep(0.2)
        self.addCleanup(self.stop)
        self.token = server.token_path().read_text()

    def stop(self):
        self.made[0].shutdown()
        self.t.join(10)

    def get(self, path="/v1/status", headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Host": host or f"127.0.0.1:{self.port}"}
        h.update(headers if headers is not None else {"Authorization": f"Bearer {self.token}"})
        c.request("GET", path, headers=h)
        r = c.getresponse()
        out = r.status, r.read(), r
        c.close()
        return out

    def tcp_addr(self):
        import gc
        return next(o for o in gc.get_objects() if isinstance(o, server.TCPServer) and o.server_address[1] == self.port).server_address

    def test_token_file_private_and_stable(self):
        self.assertEqual(stat.S_IMODE(os.stat(server.token_path()).st_mode), 0o600)
        self.assertGreaterEqual(len(self.token), 32)
        self.assertEqual(server.load_token(), self.token)

    def test_auth(self):
        self.assertEqual(self.get()[0], 200)
        self.assertEqual(self.get(host=f"localhost:{self.port}")[0], 200)
        self.assertEqual(self.get(headers={"Authorization": f"bearer {self.token}"})[0], 200)
        for h in ({}, {"Authorization": "Bearer nope"}, {"Authorization": self.token}, {"Authorization": "Basic " + self.token},
                  {"Authorization": "Bearer "}, {"Authorization": "Bearer \u00e9"}):
            try:
                code, body, r = self.get(headers=h)
            except UnicodeEncodeError:
                continue   # http.client refuses to send it at all
            self.assertEqual(code, 401, h)
            self.assertEqual(json.loads(body), {"error": "unauthorized"})
        self.assertEqual(self.get(f"/v1/status?token={self.token}", headers={})[0], 401)   # never from the URL

    def test_host_and_origin(self):
        ok = {"Authorization": f"Bearer {self.token}"}
        for host in ("evil.com", f"evil.com:{self.port}", "127.0.0.1", f"127.0.0.1:{self.port + 1}", f"[::1]:{self.port}"):
            self.assertEqual(self.get(headers=ok, host=host)[0], 403, host)
        code, _, r = self.get(headers={**ok, "Origin": "http://evil.com"})
        self.assertEqual(code, 403)
        self.assertEqual(self.get(headers={**ok, "Origin": "null"})[0], 403)
        self.assertFalse([k for k, _ in r.getheaders() if k.lower().startswith("access-control")])
        self.assertEqual(self.get(headers=ok)[0], 200)   # 403s above did not hurt the listener

    def test_unix_socket_needs_no_token_and_serves_same_routes(self):
        self.assertEqual(server._call("GET", "/v1/status")[0], 200)
        self.assertEqual(self.get("/v1/models")[0], 200)
        self.assertEqual(self.get("/v1/nodes")[0], 404)   # TCP serves only models, chat completions and status

    def test_only_loopback(self):
        self.assertEqual(self.tcp_addr()[0], "127.0.0.1")   # never 0.0.0.0: there is no host option

    def test_rejected_probes_do_not_reset_idle(self):
        before = self.made[0].last
        time.sleep(0.05)
        self.get(headers={})
        self.assertEqual(self.made[0].last, before)
        self.get()
        self.assertGreater(self.made[0].last, before)


class Lifecycle(Base):
    def test_idle_counts_tcp_and_stop_closes_both(self):
        port = free_port()
        t = threading.Thread(target=server.serve, kwargs={"idle": 2, "tcp": port})
        t.start()
        for _ in range(50):
            if server.sock_path().exists():
                break
            time.sleep(0.1)
        time.sleep(0.3)
        tok = server.token_path().read_text()
        end = time.time() + 3   # keep the server alive past idle=2 using only the TCP listener
        while time.time() < end:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/v1/status", headers={"Authorization": f"Bearer {tok}"})
            self.assertEqual(c.getresponse().status, 200)
            c.close()
            time.sleep(0.5)
        self.assertTrue(t.is_alive())
        t.join(10)   # now idle: both listeners go
        self.assertFalse(t.is_alive())
        self.assertFalse(server.sock_path().exists())
        self.assertFalse(server.pid_path().exists())
        self.assertTrue(server.token_path().exists())   # the token persists
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1)

    def test_bad_port_and_busy_port(self):
        for bad in (0, 70000, -1, True, "80"):
            with self.assertRaises(ValueError):
                server.serve(idle=1, tcp=bad)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        with self.assertRaises(OSError):
            server.serve(idle=1, tcp=s.getsockname()[1])
        s.close()
        self.assertFalse(server.sock_path().exists())   # a failed bind leaves nothing behind
        self.assertFalse(server.pid_path().exists())


if __name__ == "__main__":
    unittest.main()
