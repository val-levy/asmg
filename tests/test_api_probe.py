import json
import os
import stat
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from asmg import api_probe, hub, library, server, stub
from asmg.backend import Reply
from asmg.graph import ModelNode
from asmg.home import library_dir


def post(path, body):
    c = server._Conn(server.sock_path())
    try:
        data = json.dumps(body).encode()
        c.request("POST", path, data, {"Content-Length": str(len(data))})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


class Judge:
    """Probe reply cites a.py; the judge call (prompt has LIST A) matches A1 to B1 with `grade`."""
    def __init__(self, grade="full", gate=None):
        self.grade, self.gate = grade, gate

    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True):
        if self.gate:
            self.gate.wait(10)
        if "LIST A" in prompt:
            return Reply(json.dumps({"A1": {"b": "B1", "grade": self.grade}}))
        return Reply(json.dumps([{"name": "write unit tests", "weight": 0.8, "paths": ["a.py"], "rationale": "r",
                                  "distillable": 0.7}]))


class FakeHub(hub.Hub):
    def __init__(self, files):
        self.files, self.tmp = files, Path(tempfile.mkdtemp())

    def sha(self, repo, revision=None):
        return "a" * 40

    def download(self, repo, filename, revision):
        if filename not in self.files:
            raise FileNotFoundError(filename)
        p = self.tmp / filename.replace("/", "_")
        p.write_bytes(self.files[filename])
        return p


def remote(node_id="go-tests", version="1.0.0", **extra):
    n = ModelNode(id=node_id, version=version, domain="go", capabilities=["x"], model_ref="m/base")
    return {"node.json": json.dumps({**asdict(n), "meta": False, **extra}).encode(), "provenance.json": b"{}",
            "peft/adapter_model.safetensors": b"w", "peft/adapter_config.json": b"{}"}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name, "repo")
        self.repo.mkdir()
        (self.repo / "a.py").write_text("print(1)\n")
        env = mock.patch.dict(os.environ, {"ASMG_HOME": str(Path(self.tmp.name, "home"))})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)
        for n in stub.nodes():
            library.add_node(n)
        api_probe._jobs.clear()
        self.addCleanup(setattr, api_probe, "BACKEND", None)
        self.addCleanup(setattr, api_probe, "HUB", None)

    def wait(self, jid):
        for _ in range(200):
            j = api_probe._jobs[jid]
            if j["state"] in ("done", "error"):
                return j
            time.sleep(0.05)
        self.fail("job did not finish")


class Jobs(Base):
    def test_probe_covered_and_partial(self):
        for grade, key in (("full", "covered"), ("partial", "partial")):
            library.connect().execute("DELETE FROM capability_match").connection.commit()
            api_probe.BACKEND = Judge(grade)
            j = self.wait(api_probe._start("probe", api_probe._probe, api_probe.check_path(str(self.repo))))
            self.assertEqual(j["state"], "done", j)
            self.assertEqual([len(j["result"][k]) for k in ("covered", "partial", "missing")].index(1),
                             ["covered", "partial", "missing"].index(key))
            self.assertEqual(j["result"]["capabilities"][0]["paths"], ["a.py"])
            self.assertIsNone((j["result"]["covered"] + j["result"]["partial"])[0]["decision"])

    def test_error_has_no_detail(self):
        class Boom:
            def complete(self, *a, **k):
                raise RuntimeError(f"secret {self.__class__} /Users/x/key")
        api_probe.BACKEND = Boom()
        with mock.patch("traceback.print_exc"):
            j = self.wait(api_probe._start("probe", api_probe._probe, self.repo))
        self.assertEqual(j["state"], "error")
        self.assertNotIn("secret", j["error"])
        self.assertNotIn("/", j["error"])

    def test_limit_and_eviction(self):
        gate = threading.Event()
        api_probe.BACKEND = Judge(gate=gate)
        ids = [api_probe._start("probe", api_probe._probe, self.repo) for _ in range(2)]
        with self.assertRaises(server.HTTPError) as e:
            api_probe._start("probe", api_probe._probe, self.repo)
        self.assertEqual(e.exception.code, 429)
        gate.set()
        for i in ids:
            self.wait(i)
        for _ in range(60):
            self.wait(api_probe._start("t", lambda say: 1))
        self.assertEqual(len(api_probe._jobs), api_probe.KEEP)
        self.assertNotIn(ids[0], api_probe._jobs)   # oldest went first

    def test_job_ids_unguessable(self):
        a, b = (api_probe._start("t", lambda say: 1) for _ in range(2))
        self.assertGreaterEqual(len(a), 20)
        self.assertNotEqual(a, b)


class Pull(Base):
    def pull(self, files, repo="o/n", rev=None):
        api_probe.HUB = FakeHub(files)
        with mock.patch("traceback.print_exc"), mock.patch("asmg.hub.convert", lambda s, d: d.mkdir()):
            return self.wait(api_probe._start("pull", api_probe._pull, repo, rev))

    def test_happy(self):
        j = self.pull(remote())
        self.assertEqual(j["state"], "done", j)
        self.assertEqual(j["result"], {"node_id": "go-tests", "version": "1.0.0", "commit": "a" * 40})
        self.assertTrue((library_dir() / "go-tests" / "1.0.0" / "adapter").is_dir())

    def test_hostile_node_json_cannot_escape(self):
        for nid, ver in (("../evil", "1"), ("a/b", "1"), ("x", "../../evil"), ("x", "1/../../e"), ("..", "1"), (".hid", "1"), ("A", "1")):
            j = self.pull(remote(nid, ver))
            self.assertEqual(j["state"], "error", (nid, ver))
        self.assertFalse(Path(self.tmp.name, "home", "evil").exists())
        self.assertFalse(Path(self.tmp.name, "evil").exists())
        self.assertEqual({p.name for p in library_dir().iterdir()}, {n.id for n in stub.nodes()})
        for bad in ({"id": 5}, {"stats": "zz"}, {"unknown_field": 1}):
            f = remote()
            f["node.json"] = json.dumps({**json.loads(f["node.json"]), **bad}).encode()
            self.assertEqual(self.pull(f)["state"], "error", bad)
        self.assertFalse((library_dir() / "go-tests").exists())

    def test_cannot_shadow_existing_node(self):
        j = self.pull(remote("py-refactor", "99"))
        self.assertEqual(j["state"], "error")
        self.assertFalse((library_dir() / "py-refactor" / "99").exists())

    def test_failed_convert_leaves_nothing(self):
        api_probe.HUB = FakeHub(remote())
        with mock.patch("traceback.print_exc"), mock.patch("asmg.hub.convert", side_effect=ValueError("bad")):
            j = self.wait(api_probe._start("pull", api_probe._pull, "o/n", None))
        self.assertEqual(j["state"], "error")
        self.assertFalse((library_dir() / "go-tests").exists())
        self.assertEqual(self.pull(remote())["state"], "done")   # a retry is not a silent no-op

    def test_repull_same_repo_new_version(self):
        self.assertEqual(self.pull(remote())["state"], "done")
        self.assertEqual(self.pull(remote(version="1.1.0"))["state"], "done")


class Routes(Base):
    def test_live(self):
        api_probe.BACKEND = Judge()
        t = threading.Thread(target=server.serve, kwargs={"idle": 2})
        t.start()
        for _ in range(50):
            if server.sock_path().exists() and stat.S_ISSOCK(os.stat(server.sock_path()).st_mode):
                break
            time.sleep(0.1)
        home = os.environ["ASMG_HOME"]
        link = Path(self.tmp.name, "link")
        link.symlink_to(home)
        for body in ({}, {"path": 5}, {"path": True}, {"path": ""}, {"path": "rel/x"}, {"path": str(self.repo / "a.py")},
                     {"path": str(self.repo / "nope")}, {"path": "a\0b"}, {"path": home}, {"path": home + "/library"},
                     {"path": str(link)}, {"path": str(Path(home).parent)}, {"path": str(self.repo), "x": 1}):
            self.assertEqual(post("/v1/probe", body)[0], 400, body)
        for body in ({}, {"repo": "x"}, {"repo": "a/b/c"}, {"repo": "../b"}, {"repo": "a/b\n"}, {"repo": "a/.."}, {"repo": 1},
                     {"repo": "o/n", "revision": "a..b"}, {"repo": "o/n", "revision": "-x"}, {"repo": "o/n", "revision": 5},
                     {"repo": "o/n", "revision": ""}, {"repo": "o/n", "revision": "a/b"}, {"repo": "o/n", "y": 1}):
            self.assertEqual(post("/v1/pull", body)[0], 400, body)
        code, r = post("/v1/probe", {"path": str(self.repo)})
        self.assertEqual(code, 202)
        for _ in range(100):
            code, j = server._call("GET", "/v1/jobs/" + r["job"])
            if j["state"] in ("done", "error"):
                break
            time.sleep(0.05)
        self.assertEqual((code, j["state"]), (200, "done"))
        self.assertEqual(server._call("GET", "/v1/jobs/nope")[0], 404)
        self.assertEqual(server._call("GET", "/v1/jobs/..%2f..")[0], 404)
        t.join(10)


if __name__ == "__main__":
    unittest.main()
