"""Node library on disk (library/<id>/<version>/) plus asmg.db (match table, retrain requests)."""
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from asmg.graph import ModelNode, NodeStats, adaptiveSpecializedModelGraph
from asmg.home import db_path, ensure_home, library_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS capability_match(
  cap_key TEXT, node_id TEXT, node_version TEXT, judge_model TEXT, matched_at REAL, source TEXT,
  grade TEXT,     -- full | partial | none (none rows use node_id '')
  decision TEXT,  -- use | retrain | NULL (answer to the partial-match prompt)
  PRIMARY KEY (cap_key, node_id));
CREATE TABLE IF NOT EXISTS retrain_requests(
  node_id TEXT, cap_key TEXT, source TEXT, requested_at REAL);
"""
PROBE_STUDENT = ModelNode(
    id="probe-student", version="1", domain="probe",
    capabilities=["discover the capabilities of a repository"], model_ref="Qwen/Qwen3-1.7B")   # base model; the MLX LoRA adapter lives in library/probe-student/1/adapter


SAFE = re.compile(r"[a-z0-9][a-z0-9._-]*")   # node ids and versions become directory names: no "/" or ".."
MAX_STR, MAX_LIST, MAX_BYTES = 500, 100, 2**42   # ponytail: fixed ceilings; a node over them is rejected, not clipped


def _str(v, what, fullmatch=None):
    if not isinstance(v, str) or not 0 < len(v) <= MAX_STR or (fullmatch and not fullmatch.fullmatch(v)):
        raise ValueError(f"bad node field: {what}")


def _num(v, what, integer, hi):
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)) or not 0 <= v <= hi or (not integer and not math.isfinite(v)):
        raise ValueError(f"bad node field: {what}")


def validate(n: ModelNode) -> ModelNode:
    """Reject a node whose fields would crash the router or lie to the scheduler. Raises ValueError."""
    _str(n.id, "id", SAFE), _str(n.version, "version", SAFE)
    for w in ("domain", "model_ref", "quantization"):
        _str(getattr(n, w), w)
    for w in ("capabilities", "limitations"):
        v = getattr(n, w)
        if not isinstance(v, list) or len(v) > MAX_LIST:
            raise ValueError(f"bad node field: {w}")
        for x in v:
            _str(x, w)
    for w in ("input_schema", "output_schema"):
        if not isinstance(getattr(n, w), dict):
            raise ValueError(f"bad node field: {w}")
    _num(n.weights_bytes, "weights_bytes", True, MAX_BYTES), _num(n.kv_bytes_per_token, "kv_bytes_per_token", True, 2**30)
    _num(n.load_seconds, "load_seconds", False, 10**6), _num(n.tokens_per_second, "tokens_per_second", False, 10**6)
    if not isinstance(n.stats, dict):
        raise ValueError("bad node field: stats")
    for k, s in n.stats.items():
        _str(k, "stats")
        if not isinstance(s, NodeStats):
            raise ValueError("bad node field: stats")
        _num(s.n, "stats", True, MAX_BYTES), _num(s.successes, "stats", True, MAX_BYTES), _num(s.reward_sum, "stats", False, 1e18)
    return n


def node_from_dict(d: dict) -> tuple[ModelNode, bool]:
    """node.json (ModelNode fields + optional meta) -> validated node. Raises ValueError on anything off-shape."""
    if not isinstance(d, dict):
        raise ValueError("node.json must be an object")
    d = dict(d)
    meta = d.pop("meta", False)
    if not isinstance(meta, bool) or not isinstance(d.get("stats", {}), dict):
        raise ValueError("bad node field: meta or stats")
    try:
        d["stats"] = {k: NodeStats(**v) for k, v in d.get("stats", {}).items()}
        return validate(ModelNode(**d)), meta
    except TypeError as e:   # unknown or missing field, or stats that are not objects
        raise ValueError(f"bad node.json: {e}")


def connect() -> sqlite3.Connection:
    ensure_home()
    c = sqlite3.connect(db_path())
    c.executescript(SCHEMA)
    return c


def add_node(node: ModelNode, meta: bool = False, provenance: dict | None = None, build=None):
    """Validate, then install atomically: files are written into a temp dir (build(tmp) may add more) and renamed into
    place, so a node is never listed half-installed. A leftover dir without node.json is ignored by list_nodes."""
    validate(node)
    d = library_dir() / node.id / node.version
    if d.exists():
        raise ValueError(f"node {node.id!r} version {node.version!r} already exists")
    tmp = Path(tempfile.mkdtemp(dir=ensure_home(), prefix=".add-"))
    try:
        (tmp / "eval").mkdir()
        (tmp / "provenance.json").write_text(json.dumps(provenance or {}, indent=2))
        if build:
            build(tmp)
        (tmp / "node.json").write_text(json.dumps({**asdict(node), "meta": meta}, indent=2))   # last: marks it installed
        d.parent.mkdir(parents=True, exist_ok=True)
        os.rename(tmp, d)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    with connect() as c:  # a new node may cover capabilities cached as unmatched
        c.execute("DELETE FROM capability_match WHERE grade='none'")


def _read(path: Path) -> tuple[ModelNode, bool]:
    return node_from_dict(json.loads(path.read_text()))


def list_nodes() -> list[tuple[ModelNode, bool]]:
    """Latest version of each node. ponytail: latest = max version string, not semver."""
    root, out = library_dir(), []
    for nd in sorted(root.iterdir()) if root.exists() else []:
        vs = sorted(p for p in nd.iterdir() if (p / "node.json").exists()) if nd.is_dir() else []
        for v in reversed(vs):   # one corrupt or hostile node.json must not break routing for every other node
            try:
                n, meta = _read(v / "node.json")
                if n.id != nd.name or n.version != v.name:
                    raise ValueError("id or version does not match its directory")
            except (OSError, ValueError, RecursionError) as e:
                print(f"asmg: ignoring {v.name} of {nd.name}: {type(e).__name__}", file=sys.stderr)
                continue
            out.append((n, meta))
            break
    return out


def get_node(node_id: str) -> tuple[ModelNode, bool]:
    for n, meta in list_nodes():
        if n.id == node_id:
            return n, meta
    raise KeyError(node_id)


def remove_node(node_id: str):
    get_node(node_id)  # KeyError if unknown
    shutil.rmtree(library_dir() / node_id)
    with connect() as c:
        c.execute("DELETE FROM capability_match WHERE node_id=?", (node_id,))


def load_graph(include_meta: bool = False) -> adaptiveSpecializedModelGraph:
    g = adaptiveSpecializedModelGraph()
    for n, meta in list_nodes():
        if include_meta or not meta:
            g.pushASMG(n)
    return g


PROBE_REPO, PROBE_REV = "vlevy26/asmg-probe-qwen3-1.7b", "ea2726b19ca966d183e0460835a1bfd8f1d0f524"   # adapter pinned to an exact commit
ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")


def init_library(hub=None):
    """Register the probe student as the first node (idempotent). Its MLX adapter is downloaded from PROBE_REPO at
    PROBE_REV; if that fails (offline) the node is NOT registered, so it never runs without its adapter. Retries next start."""
    try:
        get_node(PROBE_STUDENT.id)
        return
    except KeyError:
        pass
    from asmg.hub import Hub   # lazy: hub imports this module
    hub = hub or Hub()

    def build(tmp):
        (tmp / "adapter").mkdir()
        for f in ADAPTER_FILES:
            shutil.copy(hub.download(PROBE_REPO, f"adapter-mlx/{f}", PROBE_REV), tmp / "adapter" / f)
    try:
        add_node(PROBE_STUDENT, meta=True, build=build, provenance={
            "note": "registered by asmg lib", "teacher": "openai/gpt-oss-120b", "student": "Qwen/Qwen3-1.7B + LoRA r16",
            "hf_repo": PROBE_REPO, "hf_revision": PROBE_REV})
    except Exception as e:
        print(f"asmg: probe-student not installed ({type(e).__name__}: {e}); will retry next start", file=sys.stderr)


def request_retrain(c: sqlite3.Connection, node_id: str, cap_key: str, source: str):
    c.execute("INSERT INTO retrain_requests VALUES (?,?,?,?)", (node_id, cap_key, source, time.time()))
