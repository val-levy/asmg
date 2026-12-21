import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from asmg import api_run, library, router, server, stub
from asmg.backend import OpenRouterBackend, Reply


class Local(stub.StubBackend):
    """Stub with the MLX-style load/generate/unload surface so handle bookkeeping is visible."""
    def __init__(self):
        self.live, self.gate, self.fail_load = set(), None, False

    def load(self, node):
        if self.fail_load:
            raise RuntimeError("/secret/path blew up")
        self.live.add(node.id)
        return node.id

    def generate(self, handle, prompt, max_tokens=1000, temperature=0.0):
        if self.gate:
            self.gate.wait(5)
        return Reply(f"out[{handle}] {prompt}")

    def unload(self, handle):
        self.live.discard(handle)


class Base(unittest.TestCase):
    budget = "8"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"ASMG_HOME": tmp.name, "ASMG_BUDGET_GB": self.budget})
        env.start()
        self.addCleanup(env.stop)
        for n in stub.nodes():
            library.add_node(n)
        library.add_node(library.PROBE_STUDENT, meta=True)
        self.local = Local()
        self.teacher = stub.StubBackend()
        p = mock.patch.object(api_run, "make_runtime", lambda: (self.teacher, "teacher-stub", self.local))
        p.start()
        self.addCleanup(p.stop)
        api_run.reset()
        self.addCleanup(api_run.reset)

    def events(self, *a, **k):
        return list(api_run.run_events(*a, **k))


class Events(Base):
    def test_run_two_steps_and_logs(self):
        evs = self.events("write sql queries then write unit tests")
        kinds = [e for e, _ in evs]
        self.assertEqual(kinds, ["plan", "step_start", "step_output", "step_start", "step_output", "done"])
        self.assertEqual(evs[-1][1], {"status": "ok", "steps": 2})
        self.assertIn("out[", evs[2][1]["text"])
        with library.connect() as c:
            self.assertEqual(c.execute("SELECT outcome FROM router_log").fetchall(), [("proposed",)])
        self.assertEqual(self.local.live, set(api_run._handles))
        self.assertFalse(api_run._lock.locked())

    def test_override_logged_and_validated(self):
        evs = self.events("hello", node="doc-writer")
        self.assertEqual(evs[0][1]["override"], "doc-writer")
        self.assertEqual(evs[0][1]["steps"][0]["node"], "doc-writer")
        with library.connect() as c:
            self.assertEqual(c.execute("SELECT override_node FROM router_log").fetchall(), [("doc-writer",)])
        for bad, code in [("nope", 404), ("probe-student", 400), (7, 400), (True, 400), ("", 400), ("x" * 500, 400)]:
            with self.assertRaises(api_run.HTTPError, msg=bad) as cm:
                self.events("hi", node=bad)
            self.assertEqual(cm.exception.code, code)

    def test_message_validation(self):
        for bad in (None, 5, True, "", "   ", ["a"], "x" * 32001):
            with self.assertRaises(api_run.HTTPError):
                self.events(bad)
        self.assertEqual(self.events("x" * 32000, node="doc-writer")[-1][0], "done")

    def test_router_never_selects_meta(self):
        evs = self.events("discover the capabilities of a repository")
        self.assertNotIn("probe-student", json.dumps(evs))

    def test_step_cap_and_escalate(self):
        evs = self.events(" then ".join(["write sql"] * 9))
        self.assertEqual([e for e, _ in evs], ["plan", "done"])
        self.assertEqual((evs[0][1]["steps"], evs[1][1]["status"]), ([], "escalated"))
        with library.connect() as c:
            self.assertEqual(c.execute("SELECT outcome FROM router_log").fetchall(), [("escalated",)])
        self.assertEqual(len(self.events(" then ".join(["write sql"] * 8))[0][1]["steps"]), 8)

    def test_teacher_failure_fails_closed(self):
        self.teacher.complete = mock.Mock(side_effect=RuntimeError("down"))
        evs = self.events("write sql")
        self.assertEqual(evs[-1][1]["status"], "escalated")

    def test_missing_key_is_503_but_override_works(self):
        self.teacher = OpenRouterBackend()
        api_run.reset()
        with mock.patch.object(api_run, "api_key", lambda: None), \
             mock.patch.object(OpenRouterBackend, "complete", side_effect=RuntimeError("no key")):
            with self.assertRaises(api_run.HTTPError) as cm:
                self.events("write sql")
            self.assertEqual(cm.exception.code, 503)
            self.assertFalse(api_run._lock.locked())
            self.assertEqual(self.events("write sql", node="sql-helper")[-1][0], "done")

    def test_load_failure_keeps_memory_consistent_and_hides_details(self):
        self.local.fail_load = True
        evs = self.events("hi", node="doc-writer")
        self.assertEqual(evs[-1][0], "error")
        self.assertNotIn("secret", json.dumps(evs))
        self.assertEqual((api_run._mem.loaded, api_run._handles), ({}, {}))
        with library.connect() as c:
            self.assertTrue(c.execute("SELECT outcome FROM router_log").fetchone()[0].startswith("error"))
        self.local.fail_load = False
        self.assertEqual(self.events("hi", node="doc-writer")[-1][0], "done")

    def test_generate_error_is_generic(self):
        self.local.generate = mock.Mock(side_effect=ValueError("/etc/passwd"))
        evs = self.events("hi", node="doc-writer")
        self.assertEqual(evs[-1], ("error", {"message": "step failed", "step": "s1"}))
        self.assertFalse(api_run._lock.locked())

    def test_close_mid_stream_releases_lock(self):
        g = api_run.run_events("write sql then write unit tests")
        next(g)
        self.assertTrue(api_run._lock.locked())
        g.close()
        self.assertFalse(api_run._lock.locked())
        with library.connect() as c:
            self.assertEqual(c.execute("SELECT outcome FROM router_log").fetchone()[0], "cancelled")

    def test_concurrent_run_gets_429(self):
        g = api_run.run_events("hi", node="doc-writer")
        next(g)
        with self.assertRaises(api_run.HTTPError) as cm:
            self.events("hi", node="doc-writer")
        self.assertEqual(cm.exception.code, 429)
        g.close()
        self.assertEqual(self.events("hi", node="doc-writer")[-1][0], "done")

    def test_node_removed_while_loaded_is_dropped(self):
        self.events("hi", node="doc-writer")
        library.remove_node("doc-writer")
        self.events("hi", node="sql-helper")
        self.assertNotIn("doc-writer", api_run._mem.loaded)
        self.assertEqual(self.local.live, {"sql-helper"})


class Evict(Base):
    budget = "3"   # 2 GB after the router share: sql-helper and doc-writer cannot both stay

    def test_eviction_unloads_handle(self):
        self.events("hi", node="sql-helper")
        evs = self.events("hi", node="doc-writer")
        self.assertEqual(evs[1][1]["evicted"], ["sql-helper"])
        self.assertEqual(self.local.live, {"doc-writer"})
        self.assertEqual(set(api_run._mem.loaded), set(api_run._handles))

    def test_bad_budget_falls_back(self):
        for v in ("nan", "inf", "-1", "abc", "0"):
            with mock.patch.dict(os.environ, {"ASMG_BUDGET_GB": v}):
                api_run.reset()
                with api_run._lock:
                    self.assertEqual(api_run._memory().avail, 8 * 10**9 - api_run.ROUTER_BYTES)


class Http(Base):
    def setUp(self):
        super().setUp()
        made = []
        real = server.Server
        p = mock.patch.object(server, "Server", lambda path: made.append(real(path)) or made[-1])
        p.start()
        self.addCleanup(p.stop)
        self.made = made
        self.t = threading.Thread(target=server.serve, kwargs={"idle": 30})
        self.t.start()
        for _ in range(50):
            if server.sock_path().exists():
                break
            time.sleep(0.1)
        self.addCleanup(self.stop)

    def stop(self):
        self.made[0].shutdown()   # SIGTERM would kill the test process: serve() runs off the main thread
        self.t.join(10)

    def post(self, path, body=None, raw=None):
        c = server._Conn(server.sock_path())
        data = raw if raw is not None else json.dumps(body if body is not None else {}).encode()
        c.request("POST", path, data, {"Content-Length": str(len(data))})
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        return r.status, text

    def test_plan_load_unload(self):
        code, t = self.post("/v1/plan", {"message": "write sql then write unit tests"})
        d = json.loads(t)
        self.assertEqual((code, len(d["steps"]), d["escalate"]), (200, 2, False))
        self.assertEqual(self.post("/v1/plan", {"message": 5})[0], 400)
        self.assertEqual(self.post("/v1/plan", raw=b"[1]")[0], 400)
        self.assertEqual(json.loads(self.post("/v1/nodes/sql-helper/load")[1])["loaded_nodes"], ["sql-helper"])
        self.assertEqual(self.local.live, {"sql-helper"})
        self.assertEqual(self.post("/v1/nodes/nope/load")[0], 404)
        self.assertEqual(self.post("/v1/nodes/probe-student/load")[0], 400)
        self.assertEqual(self.post("/v1/nodes/probe-student/unload")[0], 400)
        self.assertEqual(json.loads(self.post("/v1/nodes/sql-helper/unload")[1])["unloaded"], True)
        self.assertEqual(self.local.live, set())
        self.assertEqual(json.loads(self.post("/v1/nodes/sql-helper/unload")[1])["unloaded"], False)

    def test_run_sse(self):
        code, t = self.post("/v1/run", {"message": "write sql then write unit tests"})
        self.assertEqual(code, 200)
        names = [l[7:] for l in t.splitlines() if l.startswith("event: ")]
        self.assertEqual(names, ["plan", "step_start", "step_output", "step_start", "step_output", "done"])
        self.assertEqual(self.post("/v1/run", {"message": ""})[0], 400)
        self.assertEqual(self.post("/v1/run", {"message": "hi", "node": "nope"})[0], 404)

    def test_busy_then_free(self):
        self.local.gate = threading.Event()
        out = []
        th = threading.Thread(target=lambda: out.append(self.post("/v1/run", {"message": "hi", "node": "doc-writer"})))
        th.start()
        for _ in range(50):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        self.assertEqual(self.post("/v1/run", {"message": "hi"})[0], 429)
        self.assertEqual(self.post("/v1/nodes/sql-helper/load")[0], 429)
        self.local.gate.set()
        th.join(10)
        self.assertEqual(out[0][0], 200)
        self.assertFalse(api_run._lock.locked())

    def test_client_disconnect_releases_lock(self):
        self.local.gate = threading.Event()
        c = server._Conn(server.sock_path())
        d = json.dumps({"message": "hi", "node": "doc-writer"}).encode()
        c.request("POST", "/v1/run", d, {"Content-Length": str(len(d))})
        for _ in range(50):
            if api_run._lock.locked():
                break
            time.sleep(0.05)
        c.close()                # client leaves while the step is generating
        self.local.gate.set()    # the write of step_output hits a dead socket
        for _ in range(100):
            if not api_run._lock.locked():
                break
            time.sleep(0.05)
        self.assertFalse(api_run._lock.locked())


if __name__ == "__main__":
    unittest.main()
