"""Match probe capabilities against the library: table first, judge on misses."""
import re
import time

from asmg import library
from asmg.backend import Backend
from asmg.probe_match import JUDGE_MODEL, match


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.lower()).strip()


def match_caps(caps: list[dict], backend: Backend, source: str = "", model: str = JUDGE_MODEL) -> dict:
    """caps: dicts with name (+ optional rationale). Returns {covered, partial, missing}: lists of
    {cap, key, node_id, grade, decision}; node_id/decision None where not applicable."""
    nodes = [n for n, meta in library.list_nodes() if not meta]  # router never uses meta-nodes
    b = [{"name": cap, "rationale": f"node {n.id}: {n.domain}", "node": n} for n in nodes for cap in n.capabilities]
    out = {"covered": [], "partial": [], "missing": []}
    with library.connect() as c:
        rows, todo = {}, []
        for cap in caps:
            key = norm(cap["name"])
            got = c.execute("SELECT node_id, grade, decision FROM capability_match WHERE cap_key=? AND judge_model=?",
                            (key, model)).fetchall()
            if got:
                rows[key] = min(got, key=lambda r: r[1] != "full")  # prefer a full match
            elif key not in [norm(x["name"]) for x in todo]:
                todo.append(cap)
        if todo and b:
            for cap, (j, grade) in zip(todo, match(todo, b, backend, model)):
                n = b[j]["node"] if j is not None else None
                row = (norm(cap["name"]), n.id if n else "", n.version if n else "", model, time.time(), source, grade, None)
                c.execute("INSERT OR REPLACE INTO capability_match VALUES (?,?,?,?,?,?,?,?)", row)
                rows[row[0]] = (row[1], grade, None)
        for cap in caps:
            nid, grade, dec = rows.get(norm(cap["name"]), ("", "none", None))
            e = {"cap": cap["name"], "key": norm(cap["name"]), "node_id": nid or None, "grade": grade, "decision": dec}
            out[{"full": "covered", "partial": "partial"}.get(grade, "missing")].append(e)
    return out


def record_decision(entry: dict, decision: str, source: str = ""):
    """Store the partial-match answer ('use' | 'retrain'); retrain also queues a request."""
    with library.connect() as c:
        c.execute("UPDATE capability_match SET decision=? WHERE cap_key=? AND node_id=?",
                  (decision, entry["key"], entry["node_id"]))
        if decision == "retrain":
            library.request_retrain(c, entry["node_id"], entry["key"], source)
    entry["decision"] = decision
