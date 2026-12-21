"""Routes: POST /v1/probe {path}, POST /v1/pull {repo, revision?}, GET /v1/jobs/{id}. Long work runs in job threads."""
import json
import os
import re
import secrets
import shutil
import sys
import threading
import traceback
from collections import OrderedDict
from pathlib import Path

from asmg import hub, lib_match, library
from asmg.home import asmg_home, library_dir
from asmg.probe import probe
from asmg.server import HTTPError, bg, route, unencodable

MAX_RUNNING, KEEP = 2, 50
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")   # ponytail: plain ref names only (no refs/pr/1); the hub pins to a sha anyway
HEX = re.compile(r"[0-9a-f]{7,40}")
BACKEND = None   # tests inject a stub; None = OpenRouterBackend (built lazily so importing never needs a key)
HUB = None       # tests inject a fake hub.Hub

_jobs: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()
_pull_lock = threading.Lock()   # ponytail: pulls are serialized; the existence check and cleanup below assume it


def _start(kind, fn, *args):
    with _lock:
        if sum(j["state"] in ("queued", "running") for j in _jobs.values()) >= MAX_RUNNING:
            raise HTTPError(429, "too many jobs running, retry later")
        jid = secrets.token_urlsafe(16)
        job = _jobs[jid] = {"id": jid, "kind": kind, "state": "queued", "progress": "", "result": None, "error": None}
        for k in [k for k, j in _jobs.items() if j["state"] in ("done", "error")][:max(0, len(_jobs) - KEEP)]:
            del _jobs[k]   # oldest finished first; running jobs are never dropped

    def run():
        def say(text):
            with _lock:
                job["progress"] = text
        say_state = lambda s, **kw: _set(job, state=s, **kw)
        say_state("running")
        try:
            res = fn(say, *args)
            say_state("done", result=res)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)   # detail stays in the server log: it may hold paths or remote text
            say_state("error", error=f"{kind} failed ({type(e).__name__})")
        finally:
            bg(-1)
    bg(1)   # before the 202 goes out: the idle watchdog must never see a started job as idle
    try:
        threading.Thread(target=run, daemon=True).start()
    except BaseException:
        bg(-1)
        raise
    return jid


def _set(job, **kw):
    with _lock:
        job.update(kw)


def _str(body, key, required=True, limit=4096):
    v = body.get(key)
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v or len(v) > limit or "\0" in v or unencodable(v):
        raise HTTPError(400, f"{key} must be a non-empty string")
    return v


def _check_keys(body, allowed):
    extra = set(body) - allowed
    if extra:
        raise HTTPError(400, "unknown field")


def check_path(raw: str) -> Path:
    if not os.path.isabs(raw):
        raise HTTPError(400, "path must be absolute")
    p = Path(os.path.realpath(raw))
    if not p.is_dir():
        raise HTTPError(400, "path is not a directory")
    home = Path(os.path.realpath(asmg_home()))
    if p.is_relative_to(home) or home.is_relative_to(p):   # inside ASMG_HOME, or a parent that would sweep it up (config.toml holds the API key)
        raise HTTPError(400, "path overlaps the asmg home directory")
    return p


def _probe(say, root):
    from asmg.backend import OpenRouterBackend
    be = BACKEND or OpenRouterBackend()
    say("reading the repository and asking the model")
    caps = probe(root, be, log_path=None)   # client repos are not added to the distillation log
    say("matching against the library")
    res = lib_match.match_caps([{"name": c.name, "rationale": c.evidence[0] if c.evidence else ""} for c in caps], be, source=str(root))
    return {"capabilities": [{"name": c.name, "weight": c.weight, "paths": c.paths} for c in caps], **res}   # partials stay undecided: no prompt here


def _vdirs(node_id):
    d = library_dir() / node_id
    return sorted(d.iterdir()) if d.is_dir() else []


def _pull(say, repo, revision):
    h = HUB or hub.Hub()
    with _pull_lock:
        say("fetching node metadata")
        raw, rev = hub.fetch_meta(repo, revision, h)
        node, _ = hub._node_from_json(raw)
        hub._safe(node.id, "node id"), hub._safe(node.version, "node version")   # become directory names
        root = library_dir().resolve()
        d = (library_dir() / node.id / node.version)
        if not d.resolve().is_relative_to(root):
            raise ValueError("node path escapes the library")
        for v in _vdirs(node.id):   # a remote node must not take over an id that came from somewhere else (latest version wins in list_nodes)
            try:
                src = json.loads((v / "provenance.json").read_text()).get("hub", {}).get("repo")
            except (OSError, ValueError, AttributeError):
                src = None
            if src != repo:
                raise ValueError("node id already provided by another source")
        existed = d.exists()
        say("downloading adapter")
        try:
            nid, ver, commit = hub.pull_node(repo, rev, h)
        except BaseException:
            if not existed:   # pull_node registers the node before converting: don't leave a half-installed one that later pulls would skip
                shutil.rmtree(d, ignore_errors=True)
                try:
                    d.parent.rmdir()
                except OSError:
                    pass
            raise
        return {"node_id": nid, "version": ver, "commit": commit}


@route("POST", r"/v1/probe")
def _probe_route(ctx):
    body = ctx.json()
    _check_keys(body, {"path"})
    return 202, {"job": _start("probe", _probe, check_path(_str(body, "path")))}


@route("POST", r"/v1/pull")
def _pull_route(ctx):
    body = ctx.json()
    _check_keys(body, {"repo", "revision"})
    repo, rev = _str(body, "repo", limit=200), _str(body, "revision", False, 100)
    if not REPO.fullmatch(repo):
        raise HTTPError(400, "repo must look like owner/name")
    if rev is not None and (".." in rev or not (HEX.fullmatch(rev) or REF.fullmatch(rev))):
        raise HTTPError(400, "revision must be a commit sha or a plain ref name")
    return 202, {"job": _start("pull", _pull, repo, rev)}


@route("GET", r"/v1/jobs/([A-Za-z0-9_-]{1,64})")
def _job(ctx):
    with _lock:
        j = _jobs.get(ctx.match[1])
        j = dict(j) if j else None
    if not j:
        raise HTTPError(404, "no such job")
    return 200, j
