import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

try:
    import mlx.core as mx
except ImportError:
    mx = None

from asmg import hub, library
from asmg.graph import ModelNode


class FakeHub(hub.Hub):
    """remote[(repo, revision)] = {filename: bytes}; 'sha' of the newest revision is returned for revision=None."""
    def __init__(self, tmp):
        self.remote, self.tmp, self.uploads = {}, Path(tmp), []

    def sha(self, repo, revision=None):
        return revision or max(r for (rp, r) in self.remote if rp == repo)

    def download(self, repo, filename, revision):
        f = self.remote[(repo, revision)].get(filename)
        if f is None:
            raise FileNotFoundError(filename)
        p = self.tmp / "dl" / repo.replace("/", "_") / revision / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f)
        return p

    def upload(self, repo, folder, private, message):
        self.uploads.append((repo, private, sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file())))
        return "pushedsha"


def peft_bytes(tmp):
    n = "base_model.model.model.layers.0.self_attn.q_proj.lora_%s.weight"
    mx.save_safetensors(str(Path(tmp, "a.safetensors")), {n % "A": mx.ones((4, 6)), n % "B": mx.ones((5, 4))})
    return Path(tmp, "a.safetensors").read_bytes(), json.dumps({"r": 4, "lora_alpha": 8}).encode()


def node_files(tmp, node_id="go-tests", version="1.0.0"):
    w, cfg = peft_bytes(tmp)
    node = ModelNode(id=node_id, version=version, domain="go", capabilities=["write table-driven go tests"],
                     model_ref="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    return {"node.json": json.dumps({**asdict(node), "meta": False}).encode(),
            "provenance.json": json.dumps({"contract": "abc123"}).encode(),
            "peft/adapter_model.safetensors": w, "peft/adapter_config.json": cfg}


class TestPullGuards(unittest.TestCase):
    """The guards sit in pull_node/pull_stdlib themselves, so every caller (API, `python -m asmg.hub`, stdlib) has them."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"ASMG_HOME": self.tmp.name})
        self.env.start()
        self.hub = FakeHub(self.tmp.name)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def node_json(self, version):
        n = ModelNode(id="go-tests", version=version, domain="go", capabilities=["write go tests"],
                      model_ref="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
        return json.dumps({**asdict(n), "meta": False}).encode()

    def test_bad_repo_or_revision_is_refused_before_any_download(self):
        for repo, rev in (("../x", None), ("o/a b", None), ("o/n", "--upload-pack=x"), ("o/n", "a/b"), ("o/n", "x..y")):
            with self.assertRaises(ValueError, msg=(repo, rev)):
                hub.pull_node(repo, rev, self.hub)
        self.assertEqual(self.hub.remote, {})

    def test_a_remote_node_cannot_shadow_a_node_from_another_source(self):
        library.add_node(ModelNode(id="go-tests", version="1.0.0", domain="go", capabilities=["x"],
                                   model_ref="mlx-community/Qwen2.5-1.5B-Instruct-4bit"))   # local: no hub pin
        self.hub.remote[("evil/asmg-go-tests", "c1")] = {"node.json": self.node_json("99.0.0")}
        with self.assertRaisesRegex(ValueError, "another source"):
            hub.pull_node("evil/asmg-go-tests", None, self.hub)
        self.assertEqual([n.version for n, _ in library.list_nodes()], ["1.0.0"])

    def test_stdlib_manifest_is_validated_before_pulling_anything(self):
        good = {"repo": "o/asmg-go-tests", "revision": "c" * 40}
        for nodes in ({"a": good, "b": {"repo": "../../x", "revision": "c" * 40}}, {"a": {"repo": "o/n", "revision": "main"}},
                      {"a": {"repo": 5, "revision": "c" * 40}}, {"a": "o/n"}, [good]):
            self.hub.remote[("o/stdlib", "c1")] = {"stdlib.json": json.dumps({"version": "1", "nodes": nodes}).encode()}
            with self.assertRaises(ValueError, msg=nodes):
                hub.pull_stdlib("o/stdlib", None, self.hub)
        self.hub.remote[("o/stdlib", "c1")] = {"stdlib.json": b"[1]"}
        with self.assertRaises(ValueError):
            hub.pull_stdlib("o/stdlib", None, self.hub)
        self.assertEqual(library.list_nodes(), [])


@unittest.skipIf(mx is None, "mlx not installed")
class TestHub(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"ASMG_HOME": self.tmp.name})
        self.env.start()
        self.hub = FakeHub(self.tmp.name)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_pull_installs_converts_pins_and_is_idempotent(self):
        self.hub.remote[("o/asmg-go-tests", "c1")] = node_files(self.tmp.name)
        self.assertEqual(hub.pull_node("o/asmg-go-tests", None, self.hub), ("go-tests", "1.0.0", "c1"))
        d = library.library_dir() / "go-tests" / "1.0.0"
        self.assertTrue((d / "adapter" / "adapters.safetensors").exists())      # mlx format, ready for MLXBackend
        self.assertTrue((d / "adapter_peft" / "adapter_model.safetensors").exists())
        self.assertEqual(json.loads((d / "provenance.json").read_text())["hub"], {"repo": "o/asmg-go-tests", "revision": "c1"})
        lock = json.loads(hub.LOCK().read_text())["nodes"]["go-tests"]
        self.assertEqual((lock["revision"], lock["version"]), ("c1", "1.0.0"))
        hub.pull_node("o/asmg-go-tests", "c1", self.hub)                         # second pull must not raise
        self.assertEqual(library.get_node("go-tests")[0].model_ref, "mlx-community/Qwen2.5-1.5B-Instruct-4bit")

    def test_unsafe_node_id_is_rejected(self):
        files = node_files(self.tmp.name, node_id="../evil")
        self.hub.remote[("o/x", "c1")] = files
        with self.assertRaises(ValueError):
            hub.pull_node("o/x", None, self.hub)
        self.assertFalse((library.library_dir().parent / "evil").exists())

    def test_stdlib_pulls_exactly_the_pinned_commits(self):
        self.hub.remote[("o/asmg-go-tests", "01d01d01")] = node_files(self.tmp.name, version="0.9.0")
        self.hub.remote[("o/asmg-go-tests", "e3e3e3e3")] = node_files(self.tmp.name, version="1.0.0")
        manifest = {"name": "asmg-stdlib", "version": "0.1.0",
                    "nodes": {"go-tests": {"repo": "o/asmg-go-tests", "revision": "01d01d01", "version": "0.9.0"}}}
        self.hub.remote[("o/asmg-stdlib", "m1")] = {"stdlib.json": json.dumps(manifest).encode()}
        hub.pull_stdlib("o/asmg-stdlib", None, self.hub)
        self.assertEqual(library.get_node("go-tests")[0].version, "0.9.0")       # the pin, not the newest commit
        self.assertEqual(json.loads(hub.LOCK().read_text())["nodes"]["__stdlib__"]["version"], "0.1.0")
        self.assertEqual(hub.build_stdlib("asmg-stdlib", "0.2.0")["nodes"]["go-tests"]["revision"], "01d01d01")

    def test_push_is_private_by_default_and_records_the_pin(self):
        node = ModelNode(id="go-tests", version="1.0.0", model_ref="b")
        library.add_node(node, False, {"contract": "abc"})
        w, cfg = peft_bytes(self.tmp.name)
        peft = Path(self.tmp.name, "peft")
        peft.mkdir()
        (peft / "adapter_model.safetensors").write_bytes(w)
        (peft / "adapter_config.json").write_bytes(cfg)
        self.assertEqual(hub.push_node("go-tests", peft, "o/asmg-go-tests", hub=self.hub), "pushedsha")
        repo, private, files = self.hub.uploads[0]
        self.assertTrue(private)
        self.assertEqual(files, ["node.json", "peft/adapter_config.json", "peft/adapter_model.safetensors", "provenance.json"])
        pin = json.loads((library.library_dir() / "go-tests" / "1.0.0" / "provenance.json").read_text())["hub"]
        self.assertEqual(pin, {"repo": "o/asmg-go-tests", "revision": "pushedsha"})


if __name__ == "__main__":
    unittest.main()
