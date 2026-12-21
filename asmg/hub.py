"""Node library on Hugging Face: one repo per node, plus a versioned stdlib manifest.

A node repo holds only small files, never code:
    node.json          ModelNode fields (model_ref = the BASE model; weights are the adapter)
    provenance.json    base_revision, contract hash, trained-on, ...
    eval.json          measured scores for this version
    peft/adapter_model.safetensors, peft/adapter_config.json    the canonical artifact (PEFT LoRA)
Pulling converts the PEFT adapter to the mlx-lm format into library/<id>/<version>/adapter (what MLXBackend loads)
and keeps the original under adapter_peft/. Everything is pinned to an exact commit, recorded in provenance
["hub"] and in the lockfile ~/.asmg/lock.json.

    python3 -m asmg.hub push <node-id> --peft DIR --repo OWNER/asmg-<id> [--public]
    python3 -m asmg.hub pull OWNER/asmg-<id> [--rev SHA]
    python3 -m asmg.hub stdlib-pull OWNER/asmg-stdlib [--rev SHA]      # pulls every node the manifest pins
    python3 -m asmg.hub stdlib-build NAME VERSION                     # writes stdlib.json from the local pins
"""
import argparse
import json
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from asmg import library
from asmg.adapter_convert import convert
from asmg.graph import ModelNode
from asmg.home import asmg_home, ensure_home, library_dir

SAFE = library.SAFE
MODEL_REF = re.compile(r"none|[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")   # HF repo id: never a local path
NODE_FILES = ["node.json", "provenance.json", "eval.json"]
PEFT_FILES = ["peft/adapter_model.safetensors", "peft/adapter_config.json"]
LOCK = lambda: asmg_home() / "lock.json"


class Hub:
    """The only place huggingface_hub is touched, so tests can swap it out."""
    def sha(self, repo, revision=None) -> str:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo, revision=revision).sha

    def download(self, repo, filename, revision) -> Path:
        from huggingface_hub import hf_hub_download   # named files only, never a whole-repo snapshot
        return Path(hf_hub_download(repo, filename, revision=revision))

    def upload(self, repo, folder, private, message) -> str:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, private=private, exist_ok=True)
        return api.upload_folder(folder_path=str(folder), repo_id=repo, commit_message=message).oid


def _safe(value: str, what: str) -> str:
    if not SAFE.fullmatch(value):
        raise ValueError(f"unsafe {what}: {value!r}")
    return value


def _node_from_json(d: dict) -> tuple[ModelNode, bool]:
    """Remote node.json is untrusted: fully type/range validated, and model_ref must be an HF repo id (mlx_lm.load would
    otherwise open a local path)."""
    node, meta = library.node_from_dict(d)
    if not MODEL_REF.fullmatch(node.model_ref) or ".." in node.model_ref:
        raise ValueError("bad node field: model_ref")
    return node, meta


def fetch_meta(repo: str, revision: str | None = None, hub: Hub | None = None) -> tuple[dict, str]:
    """node.json and the exact commit it came from, without downloading any weights (cheap enough for matching)."""
    hub = hub or Hub()
    rev = hub.sha(repo, revision)
    return json.loads(hub.download(repo, "node.json", rev).read_text()), rev


def _pinned_repo(d: Path):
    try:
        return json.loads((d / "provenance.json").read_text()).get("hub", {}).get("repo")
    except (OSError, ValueError, AttributeError):
        return None


REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
REV_RE = re.compile(r"[0-9a-f]{7,40}|[A-Za-z0-9][A-Za-z0-9._-]*")   # a sha or a plain ref name: no '..', no slash, no leading '-'
SHA_RE = re.compile(r"[0-9a-f]{7,40}")


def _check_source(node_id: str, repo: str):
    """A remote node must not take over an id that came from somewhere else: list_nodes serves the highest version."""
    d = library_dir() / node_id
    for v in sorted(d.iterdir()) if d.is_dir() else []:
        if _pinned_repo(v) != repo:
            raise ValueError("node id already provided by another source")


def pull_node(repo: str, revision: str | None = None, hub: Hub | None = None, lock: bool = True) -> tuple[str, str, str]:
    """Pull one node into the local library. Returns (node id, version, commit). No-op if that version is present."""
    if not REPO_RE.fullmatch(repo) or (revision is not None and (".." in revision or not REV_RE.fullmatch(revision))):
        raise ValueError("bad repo or revision")
    hub = hub or Hub()
    raw, rev = fetch_meta(repo, revision, hub)
    node, meta = _node_from_json(raw)
    _safe(node.id, "node id"), _safe(node.version, "node version")   # become directory names
    _check_source(node.id, repo)   # every pull path goes through here (API, `python -m asmg.hub`, stdlib)
    d = library_dir() / node.id / node.version
    if d.exists() and not (d / "adapter").exists() and _pinned_repo(d) == repo:   # a non-atomic install a killed pull left behind: redo it
        shutil.rmtree(d)
    if not d.exists():
        prov = json.loads(hub.download(repo, "provenance.json", rev).read_text())
        if not isinstance(prov, dict):
            raise ValueError("provenance.json must be an object")
        prov["hub"] = {"repo": repo, "revision": rev}

        def build(t):   # runs in a temp dir; add_node renames it into place only if this finishes
            peft = t / "adapter_peft"
            peft.mkdir()
            for f in PEFT_FILES:
                shutil.copy(hub.download(repo, f, rev), peft / Path(f).name)
            convert(peft, t / "adapter")
            try:
                shutil.copy(hub.download(repo, "eval.json", rev), t / "eval" / "eval.json")
            except Exception:   # a node may not have been evaluated yet
                pass
        library.add_node(node, meta, prov, build)
    if lock:
        _write_lock({node.id: {"repo": repo, "revision": rev, "version": node.version}})
    return node.id, node.version, rev


def _write_lock(nodes: dict):
    p = LOCK()
    cur = json.loads(p.read_text()) if p.exists() else {"nodes": {}}
    cur["nodes"].update(nodes)
    ensure_home()
    p.write_text(json.dumps(cur, indent=2, sort_keys=True))


def pull_stdlib(repo: str, revision: str | None = None, hub: Hub | None = None) -> dict:
    """Pull exactly the node commits a stdlib manifest pins. Returns the manifest."""
    hub = hub or Hub()
    rev = hub.sha(repo, revision)
    manifest = json.loads(hub.download(repo, "stdlib.json", rev).read_text())
    nodes = manifest.get("nodes") if isinstance(manifest, dict) else None
    if not isinstance(nodes, dict) or not isinstance(manifest.get("version"), str):
        raise ValueError("bad stdlib manifest")
    for n in nodes.values():   # validate every entry before pulling any, so a bad one leaves nothing half-installed
        if not (isinstance(n, dict) and isinstance(n.get("repo"), str) and REPO_RE.fullmatch(n["repo"])
                and isinstance(n.get("revision"), str) and SHA_RE.fullmatch(n["revision"])):
            raise ValueError("bad stdlib manifest entry")
    for n in nodes.values():
        pull_node(n["repo"], n["revision"], hub)
    _write_lock({"__stdlib__": {"repo": repo, "revision": rev, "version": manifest["version"]}})
    return manifest


def build_stdlib(name: str, version: str) -> dict:
    """Manifest of every local node that was pulled or pushed through the hub (those have a pin)."""
    nodes = {}
    for node, _ in library.list_nodes():
        pin = json.loads((library_dir() / node.id / node.version / "provenance.json").read_text()).get("hub")
        if pin:
            nodes[node.id] = {**pin, "version": node.version}
    return {"name": name, "version": version, "nodes": nodes}


def push_node(node_id: str, peft_dir: str | Path, repo: str, private: bool = True, hub: Hub | None = None) -> str:
    """Upload a local library node plus its trained PEFT adapter to its own repo. Private unless public=True."""
    hub = hub or Hub()
    node, meta = library.get_node(node_id)
    src = library_dir() / node.id / node.version
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "peft").mkdir()
        (t / "node.json").write_text(json.dumps({**asdict(node), "meta": meta}, indent=2))
        shutil.copy(src / "provenance.json", t / "provenance.json")
        if (src / "eval" / "eval.json").exists():
            shutil.copy(src / "eval" / "eval.json", t / "eval.json")
        for f in PEFT_FILES:
            shutil.copy(Path(peft_dir) / Path(f).name, t / f)
        rev = hub.upload(repo, t, private, f"{node.id} {node.version}")
    prov_path = src / "provenance.json"
    prov = json.loads(prov_path.read_text())
    prov["hub"] = {"repo": repo, "revision": rev}
    prov_path.write_text(json.dumps(prov, indent=2))
    return rev


def main():
    ap = argparse.ArgumentParser(prog="asmg.hub")
    sub = ap.add_subparsers(dest="op", required=True)
    p = sub.add_parser("push"); p.add_argument("node_id"); p.add_argument("--peft", required=True)
    p.add_argument("--repo", required=True); p.add_argument("--public", action="store_true")
    p = sub.add_parser("pull"); p.add_argument("repo"); p.add_argument("--rev")
    p = sub.add_parser("stdlib-pull"); p.add_argument("repo"); p.add_argument("--rev")
    p = sub.add_parser("stdlib-build"); p.add_argument("name"); p.add_argument("version")
    a = ap.parse_args()
    if a.op == "push":
        print("pushed", push_node(a.node_id, a.peft, a.repo, private=not a.public))
    elif a.op == "pull":
        print("pulled %s %s @ %s" % pull_node(a.repo, a.rev))
    elif a.op == "stdlib-pull":
        m = pull_stdlib(a.repo, a.rev)
        print(f"pulled {m['name']} {m['version']}: {', '.join(m['nodes'])}")
    else:
        print(json.dumps(build_stdlib(a.name, a.version), indent=2))


if __name__ == "__main__":
    main()
