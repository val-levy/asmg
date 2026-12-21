"""Router: message + top-k shortlist -> validated JSON plan, logged to asmg.db for step 5 training."""
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field

TABLE = """CREATE TABLE IF NOT EXISTS router_log(
  id INTEGER PRIMARY KEY, ts REAL, message TEXT, shortlist TEXT, plan TEXT, teacher_model TEXT,
  override_node TEXT, outcome TEXT, prompt_version TEXT)"""
PROMPT_VERSION = "1"  # bump when _prompt or the plan schema changes; training export filters on it


class PlanError(ValueError):
    pass


@dataclass
class Step:
    id: str
    node: str
    depends_on: list[str]
    instruction: str
    confidence: float
    reason: str = ""


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    escalate: bool = False


def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def shortlist(message, nodes, k=3):
    """Token overlap over capability text. ponytail: no stemming/embeddings; swap for retrieval later."""
    m = _tokens(message)
    score = lambda n: len(m & _tokens(" ".join([n.domain, *n.capabilities])))
    return sorted(nodes, key=score, reverse=True)[:k]  # stable: ties keep library order


def parse_plan(text, allowed, threshold=0.5) -> Plan:
    """Validate teacher output. Raises PlanError on anything off-schema (caller fails closed)."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        raw = d["steps"]
        steps = [Step(s["id"], s["node"], s["depends_on"], s["instruction"], float(s["confidence"]),
                      s.get("reason", "")) for s in raw]
        esc = d.get("escalate", False)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as e:
        raise PlanError(f"bad plan: {e!r}")
    if not steps or not isinstance(esc, bool):
        raise PlanError("no steps or bad escalate flag")
    for s in steps:   # teacher output is untrusted: wrong types must fail closed here, not as a TypeError in a set below
        if not (isinstance(s.id, str) and isinstance(s.node, str) and isinstance(s.instruction, str) and isinstance(s.reason, str)
                and isinstance(s.depends_on, list) and all(isinstance(x, str) for x in s.depends_on)):
            raise PlanError("bad field types")
    ids = [s.id for s in steps]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise PlanError("step ids must be unique non-empty strings")
    for s in steps:
        if s.node not in allowed:
            raise PlanError(f"node {s.node!r} not in shortlist")
        if not isinstance(s.instruction, str) or not s.instruction or not 0 <= s.confidence <= 1:
            raise PlanError("bad instruction or confidence")
        if s.id in s.depends_on or not set(s.depends_on) <= set(ids):
            raise PlanError("bad depends_on")
    done = set()  # cycle check: repeatedly peel steps whose deps are done
    while len(done) < len(steps):
        ready = [s.id for s in steps if s.id not in done and set(s.depends_on) <= done]
        if not ready:
            raise PlanError("dependency cycle")
        done.update(ready)
    return Plan(steps, esc or any(s.confidence < threshold for s in steps))


def _prompt(message, short):
    lines = "\n".join(f"- {n.id}: {n.domain}; {'; '.join(n.capabilities)}" for n in short)
    return ("Plan how to handle the user message using ONLY these nodes. Reply with JSON "
            '{"steps":[{"id","node","depends_on":[ids],"instruction","confidence":0-1,"reason"}],'
            '"escalate":bool}. Set escalate true if no node fits.\n'
            f"SHORTLIST:\n{lines}\nMESSAGE: {message}")


def log_decision(message, short, plan, teacher, override=None) -> int:
    from asmg import library
    c = library.connect()
    with c:
        c.execute(TABLE)
        try:  # ponytail: tiny migration for logs made before prompt_version existed
            c.execute("ALTER TABLE router_log ADD COLUMN prompt_version TEXT")
        except sqlite3.OperationalError:
            pass
        cur = c.execute("INSERT INTO router_log(ts,message,shortlist,plan,teacher_model,override_node,outcome,"
                        "prompt_version) VALUES (?,?,?,?,?,?,NULL,?)",
                        (time.time(), message, json.dumps([n.id for n in short]),
                         json.dumps(plan.__dict__, default=lambda o: o.__dict__), teacher, override, PROMPT_VERSION))
    return cur.lastrowid


def set_outcome(row_id, outcome):
    from asmg import library
    with library.connect() as c:
        c.execute("UPDATE router_log SET outcome=? WHERE id=?", (outcome, row_id))


def route(message, nodes, backend, teacher, override=None, k=3, threshold=0.5, local=None):
    """Return (plan_to_run, log_row_id). The teacher always runs so an override is logged next to
    the router's own pick (the preference pair). A bad teacher reply fails closed: empty escalate plan.
    `local` (text -> text, from router_train.local_router) is tried first when there is no override;
    any failure or low confidence falls back to the teacher. Local plans log as teacher 'local:router',
    which training export ignores, so the router never trains on itself."""
    short = shortlist(message, nodes, k)
    allowed, prompt, plan, who = {n.id for n in short}, _prompt(message, short), None, teacher
    if local and not override:
        try:
            p = parse_plan(local(prompt), allowed, threshold)
            if not p.escalate:
                plan, who = p, "local:router"
        except Exception:  # deliberate: a broken local router must never block the shell
            pass
    if plan is None:
        try:
            plan = parse_plan(backend.complete(teacher, prompt).text, allowed, threshold)
        except (PlanError, RuntimeError, OSError):
            plan = Plan([], True)
    row = log_decision(message, short, plan, who, override)
    if override:
        plan = Plan([Step("s1", override, [], message, 1.0, "user /node override")])
    return plan, row
