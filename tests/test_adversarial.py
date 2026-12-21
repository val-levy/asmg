"""Attacks and protocol checks against a live in-process server (Unix socket and the TCP listener). Stub backends only."""
import http.client
import io
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from asmg import api_probe, api_run, client, library, mcp, server, stub
from asmg.backend import Reply
from asmg.home import library_dir
from tests import test_api_probe as tap
from tests import test_tcp as tt


def sse(raw):
    """Parse a text/event-stream body -> list of (event|None, data str)."""
    out = []
    for block in raw.decode().split("\n\n"):
        if not block:
            continue
        ev, data = None, []
        for line in block.split("\n"):
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
            else:
                raise AssertionError(f"bad SSE line {line!r}")
        out.append((ev, "\n".join(data)))
    return out


class Attack(tt.Tcp):
    """Real server on the Unix socket and 127.0.0.1:port, stub teacher and local backend."""

    def setUp(self):
        super().setUp()
        api_probe._jobs.clear()
        for name in ("BACKEND", "HUB"):
            self.addCleanup(setattr, api_probe, name, None)
        self.addCleanup(api_probe._jobs.clear)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    # raw transport -----------------------------------------------------------------------------
    def sock(self, kind="unix", timeout=5):
        if kind == "unix":
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(timeout)
            s.connect(str(server.sock_path()))
        else:
            s = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
        return s

    def hdrs(self, kind, extra=""):
        return (f"Host: 127.0.0.1:{self.port}\r\nAuthorization: Bearer {self.token}\r\n" if kind == "tcp" else "") + extra

    def raw(self, data, kind="unix", timeout=5):
        s = self.sock(kind, timeout)
        try:
            s.sendall(data if isinstance(data, bytes) else data.encode())
            buf = b""
            try:
                while True:
                    b = s.recv(65536)
                    if not b:
                        break
                    buf += b
            except (socket.timeout, ConnectionResetError):
                pass
            return buf
        finally:
            s.close()

    def status(self, buf):
        return int(buf.split(b" ", 2)[1]) if buf.startswith(b"HTTP/") else None

    def body(self, buf):
        return buf.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in buf else b""

    def post(self, path, body, kind="unix", extra=""):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        buf = self.raw(f"POST {path} HTTP/1.1\r\n{self.hdrs(kind, extra)}Content-Length: {len(data)}\r\n\r\n".encode() + data, kind)
        b = self.body(buf)
        try:
            return self.status(buf), json.loads(b) if b.startswith((b"{", b"[")) else b
        except ValueError:
            return self.status(buf), b

    def alive(self):
        self.assertEqual(self.get()[0], 200)
        self.assertEqual(server._call("GET", "/v1/status")[0], 200)

    def wait_unlocked(self, secs=5):
        end = time.time() + secs
        while time.time() < end:
            if not api_run._lock.locked():
                return True
            time.sleep(0.05)
        return False

    def quiesce(self, secs=5):
        """No request thread is running any more (disconnected clients may still have a handler finishing)."""
        end = time.time() + secs
        while time.time() < end:
            if self.made[0].active == 0 and not api_run._lock.locked():
                return True
            time.sleep(0.05)
        return False

    def wait_job(self, jid):
        for _ in range(200):
            _, j = server._call("GET", "/v1/jobs/" + jid)
            if j["state"] in ("done", "error"):
                return j
            time.sleep(0.05)
        self.fail("job did not finish")


class Bodies(Attack):
    def path(self, kind):   # TCP serves only the OpenAI chat route (see server.TCP_ROUTES); /v1/run is Unix-socket only
        return "/v1/run" if kind == "unix" else "/v1/chat/completions"

    def test_content_length_attacks(self):
        for kind in ("unix", "tcp"):
            for cl, want in (("-1", 413), ("-99999999999", 413), ("99999999999999999999", 413), (str(1 << 21), 413),
                             ("abc", 400), ("1e3", 400), ("", 400), ("0x10", 400), ("5 5", 400)):
                buf = self.raw(f"POST {self.path(kind)} HTTP/1.1\r\n{self.hdrs(kind)}Content-Length: {cl}\r\n\r\n", kind)
                self.assertEqual(self.status(buf), want, (kind, cl, buf[:80]))
        self.alive()

    def test_chunked_rejected(self):
        for kind in ("unix", "tcp"):
            buf = self.raw(f"POST {self.path(kind)} HTTP/1.1\r\n{self.hdrs(kind)}Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n", kind)
            self.assertEqual(self.status(buf), 411)
        self.alive()

    def test_content_length_and_chunked_smuggling(self):
        # both headers: chunked wins in RFC 7230; the server must refuse rather than guess
        buf = self.raw(f"POST /v1/run HTTP/1.1\r\n{self.hdrs('unix')}Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{{}}")
        self.assertEqual(self.status(buf), 411)

    def test_bad_json_bodies(self):
        deep = b"[" * 200000 + b"]" * 200000
        for body in (b"{", b"nope", b"[]", b"1", b"null", b'"x"', b"{}garbage", b"\xff\xfe", deep, b"9" * 5000, b'{"message": NaN}',
                     b'{"message": "' + b"\xff" + b'"}'):
            for kind in ("unix", "tcp"):
                code, _ = self.post(self.path(kind), body, kind)
                self.assertEqual(code, 400, (kind, body[:30]))
        self.alive()
        self.assertTrue(self.wait_unlocked(1))

    def test_oversized_body_not_read(self):
        buf = self.raw(f"POST /v1/run HTTP/1.1\r\nContent-Length: {1 << 20}\r\n\r\n".encode() + b"x" * (1 << 20))
        self.assertEqual(self.status(buf), 400)   # exactly MAX_BODY is read, and is not JSON
        buf = self.raw(f"POST /v1/run HTTP/1.1\r\nContent-Length: {(1 << 20) + 1}\r\n\r\n")   # refused on the header alone
        self.assertEqual(self.status(buf), 413)

    def test_truncated_body_and_dropped_client(self):
        s = self.sock("unix")
        s.sendall(b"POST /v1/run HTTP/1.1\r\nContent-Length: 100\r\n\r\n{\"mes")
        s.close()
        s = self.sock("tcp")
        s.sendall(f"POST /v1/run HTTP/1.1\r\n{self.hdrs('tcp')}Content-Length: 100\r\n\r\n{{".encode())
        s.close()
        time.sleep(0.3)
        self.alive()
        self.assertFalse(api_run._lock.locked())

    def test_huge_and_many_headers(self):
        for kind in ("unix", "tcp"):
            buf = self.raw(f"GET /v1/status HTTP/1.1\r\n{self.hdrs(kind)}X: {'a' * 70000}\r\n\r\n", kind)
            self.assertIn(self.status(buf), (431, 400), kind)
            buf = self.raw(f"GET /v1/status HTTP/1.1\r\n{self.hdrs(kind)}" + "".join(f"X{i}: v\r\n" for i in range(500)) + "\r\n", kind)
            self.assertIn(self.status(buf), (431, 400), kind)
            buf = self.raw("GET /" + "a" * 70000 + " HTTP/1.1\r\n\r\n", kind)
            self.assertIn(self.status(buf), (414, 400, None), kind)
        self.alive()

    def test_slow_clients_do_not_block_others(self):
        idle = [self.sock("tcp") for _ in range(40)] + [self.sock("unix") for _ in range(40)]
        for s in idle[:10]:
            s.sendall(b"GET /v1/st")   # half a request line
        t0 = time.time()
        self.alive()
        self.assertLess(time.time() - t0, 3)
        for s in idle:
            s.close()

    def test_weird_request_lines(self):
        for kind in ("unix", "tcp"):
            for line in ("GET http://evil.example/v1/status HTTP/1.1", "GET /v1/status/ HTTP/1.1",
                         "GET /v1/%73tatus HTTP/1.1", "GET /v1/status\x00 HTTP/1.1", "GET /v1/nodes/.. HTTP/1.1", "GET * HTTP/1.1",
                         "BREW /v1/status HTTP/1.1", "GET /v1/status HTTP/9.9", "GARBAGE"):
                buf = self.raw(f"{line}\r\n{self.hdrs(kind)}\r\n", kind)
                code = self.status(buf)
                self.assertNotIn(code, (200, 500), (kind, line, buf[:100]))
                self.assertNotIn(b"Traceback", buf)
                self.assertNotIn(self.dir.name.encode(), buf)
        self.alive()

    def test_http09_request_on_tcp_does_not_crash_the_handler(self):
        import contextlib
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.raw("GET /v1/status\r\n", "tcp")
            time.sleep(0.3)
        self.assertNotIn("Traceback", err.getvalue(), "an HTTP/0.9 request (no headers) hits an unhandled AttributeError in _tcp_guard")
        self.assertEqual(self.raw("GET /v1/status\r\n", "tcp"), b"")   # and it must not be answered unauthenticated

    def test_error_bodies_leak_nothing(self):
        for path in ("/v1/nope", "/v1/nodes/x%00y", "/v1/jobs/" + "a" * 65):
            code, body = self.post(path, {})
            self.assertIn(code, (404, 405))
            self.assertNotIn(os.environ["ASMG_HOME"].encode(), json.dumps(body).encode())


class Auth(Attack):
    def test_token_variants(self):
        t = self.token
        bad = [t[:-1], t[:10], t + "x", t.upper(), t[::-1], "", " ", "null", "Bearer", "Bearer" + t, f"Bearer  x{t}"]
        for tok in bad:
            buf = self.raw(f"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nAuthorization: Bearer {tok}\r\n\r\n", "tcp")
            self.assertEqual(self.status(buf), 401, tok)
            self.assertNotIn(t.encode(), buf)
        for hdr in (f"Authorization: Token {t}", f"Authorization: bearer\t{t}", f"X-Authorization: Bearer {t}", f"Proxy-Authorization: Bearer {t}"):
            buf = self.raw(f"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n{hdr}\r\n\r\n", "tcp")
            self.assertEqual(self.status(buf), 401, hdr)

    def test_non_ascii_and_duplicate_auth(self):
        raw = f"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nAuthorization: Bearer ".encode() + "é\x80".encode("latin-1") + b"\r\n\r\n"
        self.assertEqual(self.status(self.raw(raw, "tcp")), 401)
        buf = self.raw(f"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nAuthorization: Bearer bad\r\nAuthorization: Bearer {self.token}\r\n\r\n", "tcp")
        self.assertEqual(self.status(buf), 401)   # first header decides; an attacker cannot smuggle a second

    def test_host_variants(self):
        auth = f"Authorization: Bearer {self.token}\r\n"
        for hosts in ([], [f"127.0.0.1:{self.port}", f"127.0.0.1:{self.port}"], ["evil.com", f"127.0.0.1:{self.port}"],
                      [f"127.0.0.1:{self.port}.evil.com"], [f"127.0.0.1:{self.port} "[:-1] + "@evil.com"], [f"localhost.:{self.port}"],
                      [f"0.0.0.0:{self.port}"], [f"[::1]:{self.port}"], ["127.0.0.1"], [f"127.0.0.1:{self.port}\t"]):
            buf = self.raw("GET /v1/status HTTP/1.1\r\n" + "".join(f"Host: {h}\r\n" for h in hosts) + auth + "\r\n", "tcp")
            self.assertEqual(self.status(buf), 403, hosts)
        buf = self.raw("GET /v1/status HTTP/1.0\r\n" + auth + "\r\n", "tcp")   # HTTP/1.0 without Host
        self.assertEqual(self.status(buf), 403)
        buf = self.raw(f"GET /v1/status HTTP/1.1\r\nHost: LOCALHOST:{self.port}\r\n{auth}\r\n", "tcp")   # names are case-insensitive
        self.assertEqual(self.status(buf), 200)

    def test_origin_variants(self):
        for o in ("http://evil.com", "null", "", "http://127.0.0.1:%d" % self.port):
            buf = self.raw(f"GET /v1/status HTTP/1.1\r\n{self.hdrs('tcp')}Origin: {o}\r\n\r\n", "tcp")
            self.assertEqual(self.status(buf), 403, o)
            self.assertNotIn(b"Access-Control", buf)

    def test_every_route_needs_the_token(self):
        for method, path, body in (("POST", "/v1/run", {"message": "x"}), ("POST", "/v1/plan", {"message": "x"}),
                                   ("POST", "/v1/probe", {"path": str(self.root)}), ("POST", "/v1/pull", {"repo": "a/b"}),
                                   ("POST", "/v1/nodes/sql-helper/load", {}), ("POST", "/v1/nodes/sql-helper/unload", {}),
                                   ("GET", "/v1/nodes", None), ("GET", "/v1/models", None), ("GET", "/v1/jobs/abc", None),
                                   ("POST", "/v1/chat/completions", {"model": "asmg", "messages": [{"role": "user", "content": "x"}]}),
                                   ("DELETE", "/v1/status", None)):
            data = json.dumps(body).encode() if body is not None else b""
            buf = self.raw(f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data, "tcp")
            self.assertEqual(self.status(buf), 401, (method, path))
        self.assertEqual(len(api_probe._jobs), 0)
        self.assertEqual(len(list(library_dir().iterdir())), len(stub.nodes()) + 1)   # + probe-student

    def test_unsupported_methods_without_token(self):
        for m in ("OPTIONS", "PUT", "HEAD", "PATCH", "TRACE", "CONNECT"):
            buf = self.raw(f"{m} /v1/status HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n\r\n", "tcp")
            self.assertNotEqual(self.status(buf), 200, m)
            self.assertNotIn(self.token.encode(), buf)
            self.assertNotIn(b"pid", buf)

    def test_rebinding_host_with_valid_token_rejected_even_on_post(self):
        code, _ = self.post("/v1/chat/completions", {"model": "asmg", "messages": [{"role": "user", "content": "x"}]}, "tcp", extra="")
        self.assertEqual(code, 200)
        buf = self.raw(f"POST /v1/chat/completions HTTP/1.1\r\nHost: evil.com\r\nAuthorization: Bearer {self.token}\r\nContent-Length: 2\r\n\r\n{{}}", "tcp")
        self.assertEqual(self.status(buf), 403)


class Probe(Attack):
    def test_path_attacks_never_start_a_job(self):
        home = Path(os.environ["ASMG_HOME"])
        link = self.root / "lnk"
        link.symlink_to(home)
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "up").symlink_to(home / "library")
        up = self.root / "up2"
        up.symlink_to(home.parent)
        for p in (str(home), str(home / "library"), str(link), str(link / "library"), str(sub / "up"), str(home / ".." / home.name),
                  str(up / home.name), str(home.parent), "/", "//", "", "rel", "./x", "~", "$HOME", "a\0b", str(self.root / "nope"),
                  str(self.root / "..") + "/" + self.root.name + "/nope", "/dev/null", "x" * 5000):
            code, _ = self.post("/v1/probe", {"path": p})
            self.assertEqual(code, 400, p)
        for p in (None, True, 5, [], {}, ["/tmp"]):
            self.assertEqual(self.post("/v1/probe", {"path": p})[0], 400, p)
        self.assertEqual(len(api_probe._jobs), 0)

    def test_symlinks_in_repo_cannot_exfiltrate(self):
        out = self.root / "outside"
        out.mkdir()
        (out / "secret.py").write_text("SECRET_TOKEN = 'hunter2-top-secret'\n")
        repo = self.root / "repo"
        (repo / "d").mkdir(parents=True)
        (repo / "a.py").write_text("print(1)\n")
        (repo / "leak.py").symlink_to(out / "secret.py")
        (repo / "dirlink").symlink_to(out)
        (repo / "d" / "rel.py").symlink_to("../../outside/secret.py")
        (repo / "README.md").symlink_to(out / "secret.py")
        prompts = []

        class Spy(tap.Judge):
            def complete(self, model, prompt, *a, **k):
                prompts.append(prompt)
                return super().complete(model, prompt, *a, **k)
        api_probe.BACKEND = Spy()
        code, r = self.post("/v1/probe", {"path": str(repo)})
        self.assertEqual(code, 202)
        self.assertEqual(self.wait_job(r["job"])["state"], "done")
        self.assertTrue(prompts)
        self.assertFalse([p for p in prompts if "hunter2" in p or "secret.py" in p and "SECRET" in p])

    def test_hostile_git_config_runs_nothing(self):
        repo = self.root / "repo"
        repo.mkdir()
        marker = self.root / "pwned"
        for i in range(12):
            (repo / f"f{i}.py").write_text(f"x = {i}\n")
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        run = lambda *a: subprocess.run(["git", *a], cwd=repo, env=env, check=True, capture_output=True)
        run("init", "-q")
        run("-c", "user.name=a", "-c", "user.email=a@b", "add", ".")
        for i in range(12):
            (repo / "f0.py").write_text(f"x = {i + 100}\n")
            run("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qam", f"c{i}")
        hook = self.root / "hook.sh"
        hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
        hook.chmod(0o755)
        for key in ("core.fsmonitor", "core.pager", "gpg.program", "diff.external", "core.sshCommand", "core.editor", "core.askPass"):
            run("config", key, str(hook))
        (repo / "new.py").write_text("untracked\n")   # ls-files -o is what triggers fsmonitor
        api_probe.BACKEND = tap.Judge()
        code, r = self.post("/v1/probe", {"path": str(repo)})
        self.assertEqual(code, 202)
        self.wait_job(r["job"])
        self.assertFalse(marker.exists(), "git ran a program named by the probed repo's config")

    def test_job_flood(self):
        gate = threading.Event()
        api_probe.BACKEND = tap.Judge(gate=gate)
        (self.root / "a.py").write_text("x=1\n")
        codes = [self.post("/v1/probe", {"path": str(self.root)})[0] for _ in range(12)]
        self.assertEqual(codes.count(202), api_probe.MAX_RUNNING)
        self.assertEqual(codes.count(429), 12 - api_probe.MAX_RUNNING)
        for _ in range(5):   # pulls share the slots
            self.assertEqual(self.post("/v1/pull", {"repo": "o/n"})[0], 429)
        gate.set()
        for j in list(api_probe._jobs):
            self.wait_job(j)
        self.assertEqual(self.post("/v1/probe", {"path": str(self.root)})[0], 202)

    def test_finished_jobs_are_bounded(self):
        api_probe.BACKEND = tap.Judge()
        (self.root / "a.py").write_text("x=1\n")
        for _ in range(api_probe.KEEP + 30):
            for _ in range(200):
                code, r = self.post("/v1/probe", {"path": str(self.root)})
                if code == 202:
                    break
                time.sleep(0.02)
            self.assertEqual(code, 202)
            self.wait_job(r["job"])
        self.assertLessEqual(len(api_probe._jobs), api_probe.KEEP + 1)

    def test_job_lookup_hostile_ids(self):
        for jid in ("../status", "a%2fb", "x" * 65, "%00", "a%20b"):
            self.assertIn(server._call("GET", "/v1/jobs/" + jid)[0], (404, 405))


class Pull(Attack):
    def pull(self, files, repo="o/n"):
        api_probe.HUB = tap.FakeHub(files)
        with mock.patch("traceback.print_exc"), mock.patch("asmg.hub.convert", lambda s, d: d.mkdir()):
            code, r = self.post("/v1/pull", {"repo": repo})
            self.assertEqual(code, 202, r)
            return self.wait_job(r["job"])

    def test_hostile_repo_and_revision_names(self):
        for repo in ("../x", "x/..", "a/b/c", "a/b\n", "a/b c", "/a/b", "a//b", ".a/b", "a/.b", "a/b?x=1", "a/b#f", "a/b;ls", "a/b$(id)",
                     "http://x/y", "a:b/c", "a\\b/c", "é/b", "a/b\x00", "o/" + "n" * 300, "o/n/", "-a/b"):
            self.assertEqual(self.post("/v1/pull", {"repo": repo})[0], 400, repo)
        for rev in ("..", "a..b", "-x", "--help", "a b", "a/b", "refs/pr/1", "a\n", "x" * 101, "$(id)", "a;b", "\x00", "%2e%2e", ".x", "@{u}", "HEAD~1"):
            self.assertEqual(self.post("/v1/pull", {"repo": "o/n", "revision": rev})[0], 400, rev)
        self.assertEqual(len(api_probe._jobs), 0)

    def test_pulled_node_with_bad_types_cannot_poison_the_server(self):
        # one hostile hub repo must not make every later /v1/run, /v1/plan and /v1/chat/completions fail
        results = {}
        for field, val in (("domain", 5), ("capabilities", [1, 2]), ("weights_bytes", "big"), ("load_seconds", "x"), ("kv_bytes_per_token", None)):
            files = tap.remote(f"poison-{field.replace('_', '-')}")
            files["node.json"] = json.dumps({**json.loads(files["node.json"]), field: val}).encode()
            j = self.pull(files)
            results[field] = j["state"]
        accepted = [f for f, s in results.items() if s == "done"]
        code, r = self.post("/v1/plan", {"message": "write sql queries"})
        self.assertEqual(code, 200, f"pulling nodes with bad field types ({accepted}) broke /v1/plan: {code} {r}")
        self.assertFalse(accepted, f"the pull job accepted nodes with bad types in {accepted}")

    def test_pulled_node_cannot_lie_negative_size(self):
        files = tap.remote("neg-size")
        files["node.json"] = json.dumps({**json.loads(files["node.json"]), "weights_bytes": -10**13}).encode()
        j = self.pull(files)
        self.assertEqual(j["state"], "error", "a pulled node with weights_bytes < 0 was installed; it makes the memory budget meaningless")

    def test_cannot_shadow_local_node_without_provenance(self):
        j = self.pull(tap.remote("sql-helper", "9"))
        self.assertEqual(j["state"], "error")
        self.assertNotIn("sql-helper", j["error"] or "")
        self.assertFalse((library_dir() / "sql-helper" / "9").exists())

    def test_job_error_has_no_paths(self):
        j = self.pull({})   # every download fails
        self.assertEqual(j["state"], "error")
        self.assertNotIn("/", j["error"])
        self.assertEqual(j["result"], None)


class Runs(Attack):
    def run_req(self, kind="unix", node=None, message="write sql queries then write unit tests"):
        body = {"message": message, **({"node": node} if node is not None else {})}
        data = json.dumps(body).encode()
        return f"POST /v1/run HTTP/1.1\r\n{self.hdrs(kind)}Content-Length: {len(data)}\r\n\r\n".encode() + data

    def test_tcp_serves_only_models_chat_and_status(self):
        """A token holder (an OpenAI-compatible client) must not reach pull, probe, load, plan, run or the node list."""
        self.assertEqual(self.get("/v1/models")[0], 200)
        code, body, _ = self.get("/v1/status")
        self.assertEqual(code, 200)
        self.assertNotIn("home", json.loads(body))
        self.assertIn("home", server._call("GET", "/v1/status")[1])   # the owner still sees it on the socket
        before = len(api_probe._jobs)
        for method, path in (("GET", "/v1/nodes"), ("GET", "/v1/nodes/sql-helper"), ("GET", "/v1/jobs/abc"), ("POST", "/v1/plan"), ("POST", "/v1/run"),
                             ("POST", "/v1/probe"), ("POST", "/v1/pull"), ("POST", "/v1/nodes/sql-helper/load"), ("POST", "/v1/nodes/sql-helper/unload"),
                             ("POST", "/v1/models"), ("GET", "/v1/chat/completions")):
            body = json.dumps({"path": str(self.root), "repo": "o/n", "message": "x"}).encode()
            buf = self.raw(f"{method} {path} HTTP/1.1\r\n{self.hdrs('tcp')}Content-Length: {len(body)}\r\n\r\n".encode() + body, "tcp")
            self.assertEqual(self.status(buf), 404, (method, path))
        self.assertEqual(len(api_probe._jobs), before)

    def test_sse_framing_and_event_order(self):
        for kind in ("unix",):
            buf = self.raw(self.run_req(kind), kind)
            head, _, body = buf.partition(b"\r\n\r\n")
            self.assertTrue(head.startswith(b"HTTP/1."), head)
            self.assertIn(b"200", head.split(b"\r\n")[0])
            self.assertIn(b"text/event-stream", head)
            self.assertNotIn(b"Content-Length", head)
            evs = sse(body)
            self.assertEqual([e for e, _ in evs], ["plan", "step_start", "step_output", "step_start", "step_output", "done"])
            for _, d in evs:
                self.assertIsInstance(json.loads(d), dict)

    def test_concurrent_runs_get_429_then_recover(self):
        gate = threading.Event()
        self.local.gate = gate
        first = {}
        t = threading.Thread(target=lambda: first.update(buf=self.raw(self.run_req("unix"), "unix", timeout=15)))
        t.start()
        for _ in range(100):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        for kind in ("unix", "tcp"):
            for _ in range(5):
                code, r = self.post("/v1/run", {"message": "hi"}, kind) if kind == "unix" else \
                    self.post("/v1/chat/completions", {"model": "asmg", "messages": [{"role": "user", "content": "hi"}]}, kind)
                self.assertEqual(code, 429, (kind, r))
        self.assertEqual(self.post("/v1/nodes/sql-helper/load", {})[0], 429)
        self.assertEqual(self.post("/v1/nodes/sql-helper/unload", {})[0], 429)
        self.assertEqual(self.post("/v1/plan", {"message": "x"})[0], 200)   # plan has its own lock
        self.alive()
        gate.set()
        t.join(10)
        self.assertIn(b"event: done", first["buf"])
        code, buf = self.post("/v1/run", {"message": "hi"})   # a plain POST gets an SSE stream: parse it
        self.assertTrue(self.wait_unlocked())

    def test_plan_lock_contention(self):
        gate = threading.Event()
        orig = self.teacher.complete

        def slow(*a, **k):
            gate.wait(10)
            return orig(*a, **k)
        self.teacher.complete = slow
        res = []
        ts = [threading.Thread(target=lambda: res.append(self.post("/v1/plan", {"message": "write sql queries"})[0])) for _ in range(6)]
        for t in ts:
            t.start()
        time.sleep(0.5)
        gate.set()
        for t in ts:
            t.join(10)
        self.assertEqual(sorted(res), [200] + [429] * 5)

    def test_disconnect_mid_stream_then_new_run(self):
        for kind in ("unix",):
            gate = threading.Event()
            self.local.gate = gate
            s = self.sock(kind)
            s.sendall(self.run_req(kind))
            for _ in range(100):
                if api_run._lock.locked():
                    break
                time.sleep(0.05)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")   # RST on close
            s.close()
            gate.set()
            self.assertTrue(self.wait_unlocked(10), f"{kind}: lock leaked after the client disconnected")
            self.local.gate = None
            t0 = time.time()
            buf = self.raw(self.run_req(kind), kind, timeout=10)
            self.assertIn(b"event: done", buf)
            self.assertLess(time.time() - t0, 5)
        with library.connect() as c:
            outcomes = {r[0] for r in c.execute("SELECT outcome FROM router_log")}
        self.assertTrue(outcomes <= {"proposed", "cancelled", "planned", "escalated"} or any(o.startswith("error") for o in outcomes), outcomes)
        self.assertNotIn(None, outcomes)

    def test_disconnect_before_any_read_many_times(self):
        for _ in range(20):
            s = self.sock("unix")
            s.sendall(self.run_req("unix"))
            s.close()
        self.assertTrue(self.quiesce(10))
        self.assertIn(b"event: done", self.raw(self.run_req("unix"), "unix", timeout=10))

    def test_node_override_attacks(self):
        for node in ("probe-student", "nope", "", " ", "x" * 300, "../x", "sql-helper/../x", "\0", 5, True, [], {}, ["sql-helper"], {"a": 1}, 1.5, False):
            code, r = self.post("/v1/run", {"message": "hi", "node": node})
            self.assertIn(code, (400, 404), (node, code))
            self.assertNotIn(b"Traceback", json.dumps(r).encode())
        for path in ("/v1/nodes/probe-student/load", "/v1/nodes/nope/load", "/v1/nodes/%00/load", "/v1/nodes/" + "x" * 300 + "/load",
                     "/v1/nodes/probe-student/unload", "/v1/nodes/nope/unload"):
            self.assertIn(self.post(path, {})[0], (400, 404), path)
        self.assertEqual(self.local.live, set())
        self.assertFalse(api_run._lock.locked())

    def test_bad_message_fields(self):
        for m in (None, 5, True, [], {}, "", "   ", "\n", "x" * 32001, ["a"]):
            self.assertEqual(self.post("/v1/run", {"message": m})[0], 400, repr(m)[:30])
            self.assertEqual(self.post("/v1/plan", {"message": m})[0], 400, repr(m)[:30])
        self.assertTrue(self.wait_unlocked(1))

    def test_nul_and_unicode_messages_are_data(self):
        for m in ("hi\0there", "a" * 32000, "$(touch /tmp/x)", "'; DROP TABLE router_log; --", "{{7*7}}", "%s%n"):
            code, r = self.post("/v1/plan", {"message": m})
            self.assertEqual(code, 200, (m[:20], code))
        with library.connect() as c:
            self.assertGreater(c.execute("SELECT count(*) FROM router_log").fetchone()[0], 0)

    def test_lone_surrogate_in_message_is_400_not_500(self):
        for path, body in (("/v1/plan", {"message": "\ud800"}), ("/v1/run", {"message": "\ud800"}),
                           ("/v1/chat/completions", {"model": "asmg", "messages": [{"role": "user", "content": "\ud800"}]}),
                           ("/v1/probe", {"path": "/\ud800"}), ("/v1/pull", {"repo": "o/\ud800"})):
            data = json.dumps(body).encode()   # ensure_ascii: the wire bytes are the pure-ASCII escape \\ud800
            code, r = self.post(path, data)
            self.assertIn(code, (400, 404, 503), f"{path} answered {code}")

    def test_hostile_teacher_output_fails_closed(self):
        failed = []
        steps = lambda **kw: json.dumps({"steps": [{"id": "s1", "node": "sql-helper", "depends_on": [], "instruction": "x", "confidence": 0.9, **kw}]})
        for name, reply in (("node is a list", steps(node=["sql-helper"])), ("node is a dict", steps(node={"a": 1})),
                            ("depends_on holds a dict", steps(depends_on=[{}])), ("depends_on holds a list", steps(depends_on=[[]])),
                            ("id is a list", steps(id=["s1"])), ("confidence is huge", steps(confidence=10**400)),
                            ("steps is a string", '{"steps": "abc"}'), ("steps hold ints", '{"steps": [1, 2]}'),
                            ("instruction too long", steps(instruction="x" * 40000)), ("not json", "nope"), ("empty", "")):
            self.teacher.complete = lambda model, prompt, *a, _r=reply, **k: Reply(_r)
            for path, body in (("/v1/plan", {"message": "write sql queries"}), ("/v1/run", {"message": "write sql queries"}),
                               ("/v1/chat/completions", {"model": "asmg", "messages": [{"role": "user", "content": "write sql queries"}]})):
                if self.post(path, body)[0] == 500:
                    failed.append((name, path))
            self.assertTrue(self.wait_unlocked(2), name)
        self.assertEqual(failed, [], "teacher output that router.parse_plan does not reject cleanly answered 500")

    def test_cyclic_and_dangling_plans_do_not_hang(self):
        def steps(*ss):
            return json.dumps({"steps": [{"id": i, "node": "sql-helper", "depends_on": d, "instruction": "x", "confidence": 0.9} for i, d in ss]})
        for reply in (steps(("a", ["b"]), ("b", ["a"])), steps(("a", ["zz"])), steps(("a", ["a"])), steps(("a", []), ("a", []))):
            self.teacher.complete = lambda model, prompt, *a, _r=reply, **k: Reply(_r)
            buf = self.raw(self.run_req("unix"), "unix", timeout=5)
            self.assertIn(b"event: done", buf)
            self.assertIn(b'"escalated"', buf)
            self.assertTrue(self.wait_unlocked(2))

    def test_step_failure_does_not_leak_paths_or_lock(self):
        self.local.fail_load = True
        buf = self.raw(self.run_req("unix"), "unix", timeout=5)
        self.assertIn(b"event: error", buf)
        self.assertNotIn(b"/secret/path", buf)
        self.assertTrue(self.wait_unlocked(2))
        self.local.fail_load = False
        self.assertIn(b"event: done", self.raw(self.run_req("unix"), "unix", timeout=5))

    def test_budget_garbage_env(self):
        for v in ("nan", "inf", "-5", "0", "abc", "", "1e999", "0x10"):
            api_run.reset()
            with mock.patch.dict(os.environ, {"ASMG_BUDGET_GB": v}):
                code, _ = self.post("/v1/nodes/sql-helper/load", {})
                self.assertEqual(code, 200, v)


class OpenAI(Attack):
    def chat(self, body, kind="unix", raw_out=False):
        data = json.dumps(body).encode()
        buf = self.raw(f"POST /v1/chat/completions HTTP/1.1\r\n{self.hdrs(kind)}Content-Length: {len(data)}\r\n\r\n".encode() + data, kind, timeout=10)
        return buf if raw_out else (self.status(buf), json.loads(self.body(buf)))

    U = [{"role": "user", "content": "write sql queries then write unit tests"}]

    def test_completion_schema(self):
        for kind in ("unix", "tcp"):
            code, r = self.chat({"model": "asmg", "messages": self.U}, kind)
            self.assertEqual(code, 200)
            self.assertEqual(set(r), {"id", "object", "created", "model", "choices", "usage"})
            self.assertEqual(r["object"], "chat.completion")
            self.assertTrue(r["id"].startswith("chatcmpl-"))
            self.assertIsInstance(r["created"], int)
            self.assertEqual(r["model"], "asmg")
            (c,) = r["choices"]
            self.assertEqual((c["index"], c["finish_reason"], c["message"]["role"]), (0, "stop", "assistant"))
            self.assertIsInstance(c["message"]["content"], str)
            self.assertEqual(set(r["usage"]), {"prompt_tokens", "completion_tokens", "total_tokens"})

    def test_stream_schema_and_done(self):
        for kind in ("unix", "tcp"):
            buf = self.chat({"model": "asmg", "messages": self.U, "stream": True}, kind, raw_out=True)
            head, _, body = buf.partition(b"\r\n\r\n")
            self.assertIn(b"text/event-stream", head)
            evs = sse(body)
            self.assertTrue(all(e is None for e, _ in evs), "OpenAI streams use data-only events")
            self.assertEqual(evs[-1][1], "[DONE]")
            chunks = [json.loads(d) for _, d in evs[:-1]]
            self.assertEqual(len({c["id"] for c in chunks}), 1)
            for c in chunks:
                self.assertEqual(set(c), {"id", "object", "created", "model", "choices"})
                self.assertEqual(c["object"], "chat.completion.chunk")
            self.assertEqual(chunks[0]["choices"][0]["delta"].get("role"), "assistant")
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            self.assertTrue(all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1]))
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            self.assertIn("out[", text)
            self.assertEqual(body.count(b"[DONE]"), 1)

    def test_stream_is_incremental(self):
        """Step 1's text must reach the client before step 2 runs; a long multi-step run otherwise looks hung to an idle-timeout client."""
        gate = threading.Event()
        calls = []
        orig = self.local.generate

        def gen(handle, prompt, *a, **k):
            calls.append(prompt)
            if len(calls) == 2:
                gate.wait(8)
            return orig(handle, prompt, *a, **k)
        self.local.generate = gen
        s = self.sock("unix", timeout=6)
        data = json.dumps({"model": "asmg", "messages": self.U, "stream": True}).encode()
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        got = b""
        try:
            while b"out[" not in got:
                b = s.recv(65536)
                if not b:
                    break
                got += b
        except socket.timeout:
            pass
        finally:
            gate.set()
            s.close()
        self.assertIn(b"out[", got, "no content chunk arrived while step 2 was still running: the stream is buffered until the run ends")

    def test_disconnect_mid_chat_stream_releases_lock(self):
        gate = threading.Event()
        self.local.gate = gate
        s = self.sock("unix")
        data = json.dumps({"model": "asmg", "messages": self.U, "stream": True}).encode()
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        for _ in range(100):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        s.close()
        gate.set()
        self.assertTrue(self.wait_unlocked(10))
        self.local.gate = None
        self.assertEqual(self.chat({"model": "asmg", "messages": self.U})[0], 200)

    def test_node_forced_and_errors(self):
        code, r = self.chat({"model": "sql-helper", "messages": self.U})
        self.assertEqual((code, r["model"]), (200, "sql-helper"))
        for model, want in (("probe-student", 400), ("nope", 404)):
            code, r = self.chat({"model": model, "messages": self.U})
            self.assertEqual(code, want)
            self.assertEqual(set(r["error"]), {"message", "type", "param", "code"})
        code, r = self.chat({"model": "asmg", "messages": self.U})
        self.assertEqual(code, 200)
        buf = self.chat({"model": "asmg", "messages": self.U}, raw_out=True)
        self.assertNotIn(b"Traceback", buf)

    def test_models_listing(self):
        for kind in ("unix", "tcp"):
            buf = self.raw(f"GET /v1/models HTTP/1.1\r\n{self.hdrs(kind)}\r\n", kind)
            r = json.loads(self.body(buf))
            self.assertEqual(r["object"], "list")
            ids = [m["id"] for m in r["data"]]
            self.assertEqual(ids[0], "asmg")
            self.assertNotIn("probe-student", ids)
            self.assertTrue(all(set(m) == {"id", "object", "created", "owned_by"} for m in r["data"]))

    def test_request_validation(self):
        U = self.U
        bad = [{}, {"model": "asmg"}, {"messages": U}, {"model": 5, "messages": U}, {"model": "", "messages": U}, {"model": "asmg", "messages": []},
               {"model": "asmg", "messages": "hi"}, {"model": "asmg", "messages": [None]}, {"model": "asmg", "messages": ["hi"]},
               {"model": "asmg", "messages": [{"role": "user"}]}, {"model": "asmg", "messages": [{"role": "bot", "content": "x"}]},
               {"model": "asmg", "messages": [{"role": "user", "content": None}]},
               {"model": "asmg", "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
               {"model": "asmg", "messages": [{"role": "user", "content": 5}]},
               {"model": "asmg", "messages": [{"role": "system", "content": "x"}]},
               {"model": "asmg", "messages": [{"role": "user", "content": "x" * 32001}]},
               {"model": "asmg", "messages": [{"role": "user", "content": "x"}] * 101},
               {"model": "asmg", "messages": [{"role": "user", "content": "x" * 30000}] * 8},
               {"model": "asmg", "messages": [{"role": "assistant", "tool_calls": [{}], "content": "x"}, U[0]]},
               {"model": "asmg", "messages": U, "stream": "yes"}, {"model": "asmg", "messages": U, "stream": 1}, {"model": "asmg", "messages": U, "stream": None, "n": 2},
               {"model": "asmg", "messages": U, "tools": [{"type": "function"}]}, {"model": "asmg", "messages": U, "tool_choice": "auto"},
               {"model": "asmg", "messages": U, "functions": []}, {"model": "asmg", "messages": U, "n": 0}, {"model": "asmg", "messages": U, "n": True},
               {"model": "asmg", "messages": U, "n": 1.0}, {"model": "asmg", "messages": U, "temperature": True},
               {"model": "asmg", "messages": U, "temperature": "0"}, {"model": "asmg", "messages": U, "temperature": -1},
               {"model": "asmg", "messages": U, "temperature": 3}, {"model": "asmg", "messages": U, "max_tokens": 0},
               {"model": "asmg", "messages": U, "max_tokens": 1.5}, {"model": "asmg", "messages": U, "max_tokens": 10**9},
               {"model": "asmg", "messages": U, "max_completion_tokens": -1}]
        for b in bad:
            code, r = self.chat(b)
            self.assertEqual(code, 400, json.dumps(b)[:120])
            self.assertEqual(r["error"]["type"], "invalid_request_error")
        for raw in (b'{"model":"asmg","messages":[{"role":"user","content":"x"}],"temperature":NaN}',
                    b'{"model":"asmg","messages":[{"role":"user","content":"x"}],"temperature":Infinity}',
                    b'{"model":"asmg","messages":[{"role":"user","content":"x"}],"temperature":1e999}',
                    b'{"model":"asmg","messages":[{"role":"user","content":"x"}],"max_tokens":-Infinity}'):
            self.assertEqual(self.post("/v1/chat/completions", raw)[0], 400, raw)

    def test_huge_integer_params_are_400_not_500(self):
        for k in ("temperature", "max_tokens", "max_completion_tokens", "n"):
            code, r = self.chat({"model": "asmg", "messages": self.U, k: 10**400})
            self.assertEqual(code, 400, f"{k}=10**400 answered {code}: {r}")
        self.assertTrue(self.wait_unlocked(1))

    def test_unknown_and_extra_fields_tolerated(self):
        code, _ = self.chat({"model": "asmg", "messages": self.U, "top_p": 0.9, "stop": ["x"], "user": "u", "stream_options": {"include_usage": True},
                             "temperature": 0.5, "max_tokens": 100, "n": 1, "response_format": {"type": "text"}, "tools": None})
        self.assertEqual(code, 200)

    def test_control_chars_in_model_output_stay_inside_json(self):
        self.local.generate = lambda h, p, *a, **k: Reply("a\r\nb\u2028c\x00\x1b[31m data: x\n\n")
        buf = self.chat({"model": "asmg", "messages": self.U, "stream": True}, raw_out=True)
        evs = sse(self.body(buf))
        self.assertEqual(evs[-1][1], "[DONE]")
        text = "".join(json.loads(d)["choices"][0]["delta"].get("content", "") for _, d in evs[:-1])
        self.assertIn("\x1b[31m data: x", text)   # the payload survived as data, it did not forge events
        self.assertTrue(all(e is None for e, _ in evs))

    def test_error_mid_stream_is_schema_valid(self):
        self.local.fail_load = True
        buf = self.chat({"model": "asmg", "messages": self.U, "stream": True}, raw_out=True)
        evs = sse(self.body(buf))
        self.assertEqual(evs[-1][1], "[DONE]")
        self.assertIn("error", json.loads(evs[-2][1]))
        self.assertNotIn(b"/secret/path", buf)
        self.assertTrue(self.wait_unlocked(2))

    def test_escalate_plan_reply(self):
        """A plan the teacher marks low-confidence (escalate=true) must not run on the local node."""
        self.teacher.complete = lambda *a, **k: Reply(json.dumps({"steps": [{"id": "s1", "node": "sql-helper", "depends_on": [], "instruction": "x", "confidence": 0.1}]}))
        for stream in (False, True):
            buf = self.chat({"model": "asmg", "messages": self.U, "stream": stream}, raw_out=True)
            self.assertEqual(self.status(buf), 200)
            self.assertIn(b"no local node covers", buf)
            if stream:
                self.assertTrue(buf.rstrip().endswith(b"data: [DONE]"))


class Mcp(Attack):
    def session(self, lines, raw=False):
        src = io.StringIO("".join(l if raw else json.dumps(l) + "\n" for l in lines))
        out = io.StringIO()
        mcp.main(src, out)
        return [json.loads(l) for l in out.getvalue().splitlines()]

    def test_full_session(self):
        rs = self.session([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": "three", "method": "tools/call", "params": {"name": "asmg_nodes", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "asmg_run", "arguments": {"message": "write sql queries"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "asmg_plan", "arguments": {"message": "write sql queries"}}},
            {"jsonrpc": "2.0", "id": 0, "method": "ping"}])
        self.assertEqual([r["id"] for r in rs], [1, 2, "three", 4, 5, 0])   # the notification got no reply
        self.assertTrue(all(r["jsonrpc"] == "2.0" and ("result" in r) != ("error" in r) for r in rs))
        self.assertEqual(rs[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(set(rs[0]["result"]["capabilities"]), {"tools"})
        tools = rs[1]["result"]["tools"]
        self.assertEqual({t["name"] for t in tools}, {"asmg_nodes", "asmg_plan", "asmg_run", "asmg_probe"})
        for t in tools:
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertFalse(t["inputSchema"]["additionalProperties"])
        for r in rs[2:5]:
            self.assertFalse(r["result"]["isError"], r)
            self.assertEqual(r["result"]["content"][0]["type"], "text")
            self.assertIn("untrusted", r["result"]["content"][0]["text"])
        self.assertIn("out[", rs[3]["result"]["content"][0]["text"])

    def test_malformed_and_out_of_order(self):
        L = ['{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"asmg_nodes"}}\n',   # before initialize: served, not a crash
             "not json\n", "\n", "   \n", "[]\n", '[{"jsonrpc":"2.0","id":1,"method":"ping"}]\n', "1\n", "null\n", '"x"\n', "{\n", "NaN\n",
             "[" * 100000 + "\n", '{"jsonrpc":"1.0","id":1,"method":"ping"}\n', '{"id":1,"method":"ping"}\n',
             '{"jsonrpc":"2.0","id":true,"method":"ping"}\n', '{"jsonrpc":"2.0","id":null,"method":"ping"}\n', '{"jsonrpc":"2.0","id":1.5,"method":"ping"}\n',
             '{"jsonrpc":"2.0","id":[1],"method":"ping"}\n', '{"jsonrpc":"2.0","id":{},"method":"ping"}\n',
             '{"jsonrpc":"2.0","id":1,"method":5}\n', '{"jsonrpc":"2.0","id":1}\n', '{"jsonrpc":"2.0","id":1,"result":{}}\n',
             '{"jsonrpc":"2.0","id":1,"method":"ping","params":[]}\n', '{"jsonrpc":"2.0","id":1,"method":"ping","params":5}\n',
             '{"jsonrpc":"2.0","id":1,"method":"nope"}\n', '{"jsonrpc":"2.0","method":"nope"}\n', '{"jsonrpc":"2.0","method":"ping"}\n',
             '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n', '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":5}}\n',
             '{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}\n',
             '{"jsonrpc":"2.0","id":3,"method":"ping"}\n']
        rs = self.session(L, raw=True)
        self.assertEqual(rs[-1], {"jsonrpc": "2.0", "id": 3, "result": {}})   # survived everything and still answers
        self.assertEqual(rs[-2]["result"]["protocolVersion"], mcp.VERSIONS[0])
        for r in rs:
            self.assertEqual(r["jsonrpc"], "2.0")
            self.assertTrue(("result" in r) != ("error" in r))
            if "error" in r:
                self.assertIsInstance(r["error"]["code"], int)
                self.assertNotIn("Traceback", r["error"]["message"])
        self.assertTrue(all(r.get("id") in (None, 1, 2, 3, 0) for r in rs))

    def test_tool_call_validation(self):
        calls = [("asmg_nope", {}), ("", {}), (5, {}), (["asmg_run"], {}), (None, {}), ("asmg_run", {}), ("asmg_run", {"message": ""}), ("asmg_run", {"message": 5}),
                 ("asmg_run", {"message": "x" * 32001}), ("asmg_run", {"message": "x", "node": ""}), ("asmg_run", {"message": "x", "extra": 1}),
                 ("asmg_run", {"message": "a\0b"}), ("asmg_run", [1]), ("asmg_run", "x"), ("asmg_nodes", {"x": 1}), ("asmg_plan", {"message": None}),
                 ("asmg_probe", {}), ("asmg_probe", {"path": ""}), ("asmg_probe", {"path": 5}), ("asmg_probe", {"path": "a\0"})]
        rs = self.session([{"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)])
        self.assertEqual(len(rs), len(calls))
        for (n, a), r in zip(calls, rs):
            self.assertEqual(r["error"]["code"], -32602, (n, a, r))
        self.assertFalse(api_run._lock.locked())

    def test_tools_call_bad_params_shapes(self):
        rs = self.session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}},
                           {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "asmg_nodes", "arguments": None}},
                           {"jsonrpc": "2.0", "id": 3, "method": "tools/call"}])
        self.assertEqual(rs[0]["error"]["code"], -32602)
        self.assertFalse(rs[1]["result"]["isError"])
        self.assertEqual(rs[2]["error"]["code"], -32602)

    def test_oversize_line_then_recovery(self):
        big = '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":"' + "a" * (mcp.MAX_LINE + 10) + '"}}\n'
        rs = self.session([big, big.replace("a" * 100, "b" * 100), '{"jsonrpc":"2.0","id":9,"method":"ping"}\n'], raw=True)
        self.assertEqual([r.get("error", {}).get("code") for r in rs[:2]], [-32700, -32700])
        self.assertEqual(rs[-1]["id"], 9)
        self.assertEqual(len(rs), 3)

    def test_eof_without_newline_and_empty_stdin(self):
        self.assertEqual(self.session([], raw=True), [])
        rs = self.session(['{"jsonrpc":"2.0","id":1,"method":"ping"}'], raw=True)   # last line with no newline
        self.assertEqual(rs, [{"jsonrpc": "2.0", "id": 1, "result": {}}])

    def test_output_is_neutralised_and_capped(self):
        self.local.generate = lambda h, p, *a, **k: Reply("x\x1b[2J\x00\u2028\u0085\r" + "y" * 50000)
        (r,) = self.session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "asmg_run", "arguments": {"message": "write sql queries"}}}])
        text = r["result"]["content"][0]["text"]
        self.assertLessEqual(len(text), mcp.MAX_OUT)
        for bad in ("\x1b", "\x00", "\u2028", "\u0085", "\r"):
            self.assertNotIn(bad, text)
        self.assertTrue(text.startswith("NOTICE"))

    def test_server_down_and_errors_do_not_leak(self):
        self.teacher.complete = mock.Mock(side_effect=RuntimeError("secret /Users/x key sk-or-123"))
        (r,) = self.session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "asmg_plan", "arguments": {"message": "hi"}}}])
        self.assertNotIn("sk-or", json.dumps(r))
        self.assertNotIn("/Users", json.dumps(r))

    def test_probe_confinement(self):
        cwd = self.root / "proj"
        (cwd / "sub").mkdir(parents=True)
        (cwd / "a.py").write_text("x=1\n")
        (cwd / "sub" / "a.py").write_text("x=1\n")
        out = self.root / "outside"
        out.mkdir()
        (cwd / "esc").symlink_to(out)
        (cwd / "sub" / "esc2").symlink_to("../../outside")
        old = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, old)
        for p in ("..", "../outside", str(out), "esc", "sub/esc2", "esc/..", "/", "/etc", "sub/../..", str(self.root), "nope", "a.py", "~"):
            (r,) = self.session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "asmg_probe", "arguments": {"path": p}}}])
            self.assertTrue(r["result"]["isError"], p)
            self.assertIn("inside the current working directory", r["result"]["content"][0]["text"], p)
        self.assertEqual(len(api_probe._jobs), 0)
        api_probe.BACKEND = tap.Judge()
        with mock.patch.object(mcp, "POLL_EVERY", 0.05):
            for p in (".", "sub", str(cwd), "./sub/.."):
                (r,) = self.session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "asmg_probe", "arguments": {"path": p}}}])
                self.assertFalse(r["result"]["isError"], (p, r))

    def test_stdout_stays_clean(self):
        # a stray print inside a tool must not reach the protocol stream
        real_out, real_in = __import__("sys").stdout, __import__("sys").stdin
        with mock.patch("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\n')), mock.patch("sys.stdout", io.StringIO()) as so:
            with mock.patch.object(mcp, "handle", lambda m: (print("stray"), {"jsonrpc": "2.0", "id": 1, "result": {}})[1]):
                mcp.main()
        self.assertEqual(so.getvalue().count("\n"), 2 if "stray" in so.getvalue() else 1)   # stdout was swapped to stderr and restored by main


class ClientRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"ASMG_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.home = Path(tmp.name)

    def test_garbage_lock_file_is_recoverable(self):
        spawned, bad = [], []
        for content in ("", "abc", "0", "-5", "9" * 30, "1" * 400, "\x00\x01", "12 34", "\u0663\u0664"):
            (self.home / "server.lock").write_text(content)
            os.utime(self.home / "server.lock", (time.time() - 60, time.time() - 60))
            with mock.patch.object(client, "_spawn", lambda h: spawned.append(h)), mock.patch.object(client, "START_WAIT", 0.3), \
                    mock.patch.object(client, "_alive", lambda: False):
                try:
                    client.ensure_server()
                except RuntimeError:
                    pass   # the documented failure
                except Exception as e:
                    bad.append((content[:12], type(e).__name__))
            (self.home / "server.lock").unlink(missing_ok=True)
        self.assertEqual(bad, [], "ensure_server raised something other than RuntimeError for a junk server.lock")


if __name__ == "__main__":
    unittest.main()
