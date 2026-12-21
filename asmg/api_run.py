"""Node load/unload, plan and run over the API (DESIGN_CLI sections 3-4, build step 4).

    POST /v1/nodes/{id}/load | /unload     explicit memory control
    POST /v1/plan {message}                router output only
    POST /v1/run  {message, node?}         plan, then run each step; SSE events plan, step_start, step_output, done | error

Nodes only PROPOSE text: outputs are returned as data, nothing here writes to a client's working tree.
One Memory (not thread-safe) and the loaded handles live here behind ONE lock; a second concurrent run/load gets 429.
"""
import os
import sys
import threading
import traceback
from dataclasses import asdict

from asmg import library, router, scheduler
from asmg.backend import OpenRouterBackend, api_key
from asmg.router import Plan
from asmg.server import HTTPError, route, unencodable

MAX_MESSAGE = 32000   # chars, for the message and for any teacher-written step instruction
MAX_STEPS = 8
MAX_TOKENS = 1500     # per step
ROUTER_BYTES = 10**9  # pinned router share of the budget, as in the shell


def make_runtime():
    """-> (teacher backend, teacher model id, local backend). Tests replace this with stubs.
    The local backend is MLXBackend (load/generate/unload) or any backend with complete() only."""
    from asmg.mlx_backend import MLXBackend
    from asmg.probe import DEFAULT_MODEL
    return OpenRouterBackend(), DEFAULT_MODEL, MLXBackend()


_lock = threading.Lock()        # guards _mem and _handles; held for a whole run
_plan_lock = threading.Lock()   # one teacher call at a time for /v1/plan
_init = threading.Lock()
_mem = None
_handles = {}                   # node id -> backend handle, same keys as _mem.loaded
_sig = {}                       # node id -> what it was loaded as; a changed library entry must reload
_rt = None


def _runtime():
    global _rt
    with _init:
        if _rt is None:
            _rt = make_runtime()
        return _rt


def _memory():   # call with _lock held
    global _mem
    if _mem is None:
        try:
            gb = float(os.environ.get("ASMG_BUDGET_GB", 8))
        except ValueError:
            gb = 8
        gb = gb if 0 < gb < 10**4 else 8   # NaN/inf/negative fall back to the default
        _mem = scheduler.Memory(int(gb * 10**9), ROUTER_BYTES)
    return _mem


def reset():
    """Unload everything and forget state (tests, and a clean slate after a backend swap)."""
    global _mem, _rt
    with _lock:
        for i in list(_handles):
            _drop_handle(i)
        _mem = _rt = None
        _sig.clear()


def _drop_handle(node_id):   # call with _lock held; never raises
    _sig.pop(node_id, None)
    h = _handles.pop(node_id, None)
    if h is not None and hasattr(_rt[2], "unload"):
        try:
            _rt[2].unload(h)
        except Exception:
            traceback.print_exc(file=sys.stderr)


def _nodes():
    return {n.id: n for n in library.load_graph().graph.values()}   # load_graph excludes meta nodes


def _sig_of(n):
    return n.version, n.model_ref, n.weights_bytes, n.kv_bytes_per_token


def _sync(nodes):   # call with _lock held: forget loaded nodes that left the library or changed (new version pulled)
    mem = _memory()
    for i in [i for i in mem.loaded if i not in nodes or _sig.get(i) != _sig_of(nodes[i])]:
        del mem.loaded[i]
        _drop_handle(i)


def _ensure(node, nodes, needed=()):   # call with _lock held
    mem = _memory()
    try:
        ev = mem.ensure(node, nodes, needed)
    except MemoryError:
        raise HTTPError(409, f"{node.id} does not fit in the memory budget")
    for i in ev:
        _drop_handle(i)
    _sig[node.id] = _sig_of(node)
    local = _rt[2]
    if node.id not in _handles and hasattr(local, "load"):
        try:
            _handles[node.id] = local.load(node)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            mem.loaded.pop(node.id, None)   # Memory must not claim a node that has no handle
            raise HTTPError(500, f"could not load {node.id}")
    return ev


def _generate(node, prompt):   # call with _lock held
    local = _rt[2]
    if hasattr(local, "generate"):
        return str(local.generate(_handles[node.id], prompt, MAX_TOKENS).text)
    return str(local.complete(node.model_ref, prompt, MAX_TOKENS).text)


def _check_message(m):
    if not isinstance(m, str) or not m.strip() or unencodable(m):
        raise HTTPError(400, "message must be a non-empty string")
    if len(m) > MAX_MESSAGE:
        raise HTTPError(400, f"message over {MAX_MESSAGE} characters")
    return m


def _check_node(node, nodes):
    if node is None:
        return None
    if not isinstance(node, str) or not 0 < len(node) <= 200:
        raise HTTPError(400, "node must be a node id string")
    if node not in nodes:
        try:
            library.get_node(node)
        except KeyError:
            raise HTTPError(404, "no such node")
        raise HTTPError(400, "meta nodes cannot be selected")
    return node


def _need_key(be, override):
    # router.route swallows backend errors into an empty plan, so a missing key must be caught here.
    # With an override the teacher call is only logged for the preference pair, so it may fail.
    if not override and isinstance(be, OpenRouterBackend) and not api_key():
        raise HTTPError(503, "no teacher API key: set OPENROUTER_API_KEY, or api_key / api_key_env in ~/.asmg/config.toml")


def _plan(message, override, nodes, rt):
    """Route and enforce the size caps. Fails closed to an empty escalate plan."""
    plan, row = router.route(message, list(nodes.values()), rt[0], rt[1], override)
    if len(plan.steps) > MAX_STEPS or any(len(s.instruction) > MAX_MESSAGE for s in plan.steps):
        plan = Plan([], True)
        router.set_outcome(row, "rejected: plan over limits")
    return plan, row


def _plan_json(plan, row, override):
    return {"steps": [asdict(s) for s in plan.steps], "escalate": plan.escalate, "override": override, "decision_id": row}


def run_events(message, node=None):
    """Yield (event, data) for one turn: plan, then step_start/step_output per step, then done.
    HTTPError (400/404/429/503) is raised before the first yield, so callers can still answer with a status.
    Later failures end with an ('error', {...}) event. Close the generator to abandon a run (releases the lock)."""
    message = _check_message(message)
    nodes = _nodes()
    node = _check_node(node, nodes)
    rt = _runtime()
    _need_key(rt[0], node)
    if not _lock.acquire(blocking=False):
        raise HTTPError(429, "another run is in progress")
    row = None
    try:
        _sync(nodes)
        plan, row = _plan(message, node, nodes, rt)
        yield "plan", _plan_json(plan, row, node)
        if plan.escalate or not plan.steps:   # low confidence or no fit: the teacher's call, not a local guess. (An override plan is never escalate.)
            router.set_outcome(row, "escalated")
            yield "done", {"status": "escalated", "steps": 0}
            return
        remaining, done, last, n, step = list(plan.steps), set(), None, 0, None
        try:
            while remaining:
                step = scheduler.pick_next(remaining, done, set(_memory().loaded), last, nodes)
                remaining.remove(step)
                ev = _ensure(nodes[step.node], nodes, {r.node for r in remaining})
                yield "step_start", {"id": step.id, "node": step.node, "instruction": step.instruction, "evicted": ev}
                text = _generate(nodes[step.node], step.instruction)
                yield "step_output", {"id": step.id, "node": step.node, "text": text}
                done.add(step.id)
                last, n = step.node, n + 1
        except HTTPError as e:
            router.set_outcome(row, "error: " + e.msg)
            yield "error", {"message": e.msg, "step": step and step.id}
            return
        except Exception as e:
            traceback.print_exc(file=sys.stderr)   # details stay in the server log
            router.set_outcome(row, f"error: {type(e).__name__}")
            yield "error", {"message": "step failed", "step": step and step.id}
            return
        router.set_outcome(row, "proposed")
        yield "done", {"status": "ok", "steps": n}
    except GeneratorExit:   # client went away mid-stream
        if row is not None:
            router.set_outcome(row, "cancelled")
        raise
    finally:
        _lock.release()


@route("POST", r"/v1/plan")
def _plan_route(ctx):
    body = ctx.json()
    message = _check_message(body.get("message"))
    nodes = _nodes()
    rt = _runtime()
    _need_key(rt[0], None)
    if not _plan_lock.acquire(blocking=False):
        raise HTTPError(429, "another plan is in progress")
    try:
        plan, row = _plan(message, None, nodes, rt)
        router.set_outcome(row, "planned")
    finally:
        _plan_lock.release()
    return 200, _plan_json(plan, row, None)


@route("POST", r"/v1/run")
def _run_route(ctx):
    body = ctx.json()
    gen = run_events(body.get("message"), body.get("node"))
    try:
        first = next(gen)   # validation, 429 and 503 surface here, before any SSE header
        emit = ctx.sse()
        emit(*first)
        for ev, data in gen:
            emit(ev, data)
    finally:
        gen.close()   # releases the lock even if the client disconnected
    return None


@route("POST", r"/v1/nodes/([^/]+)/load")
def _load_route(ctx):
    nid = ctx.match[1]
    nodes = _nodes()
    if nid not in nodes:
        _check_node(nid, nodes)
    _runtime()
    if not _lock.acquire(blocking=False):
        raise HTTPError(429, "busy with another run or load")
    try:
        _sync(nodes)
        ev = _ensure(nodes[nid], nodes)
        return 200, {"loaded": nid, "evicted": ev, "loaded_nodes": list(_memory().loaded)}
    finally:
        _lock.release()


@route("POST", r"/v1/nodes/([^/]+)/unload")
def _unload_route(ctx):
    nid = ctx.match[1]
    nodes = _nodes()
    _runtime()
    if not _lock.acquire(blocking=False):
        raise HTTPError(429, "busy with another run or load")
    try:
        _sync(nodes)
        mem = _memory()
        if nid in mem.loaded:
            del mem.loaded[nid]
            _drop_handle(nid)
            gone = True
        elif nid in nodes:
            gone = False
        else:
            _check_node(nid, nodes)   # 404 unknown, 400 meta
            gone = False
        return 200, {"unloaded": gone, "loaded_nodes": list(mem.loaded)}
    finally:
        _lock.release()
