"""Score one probe label against another (student vs Haiku, Haiku vs Sonnet, ...).

Capability names are free-form, so string matching undercounts (difflib gave Haiku-vs-Haiku 0.44).
An LLM judge decides which capability in B does the same kind of work as each one in A.

    python3 -m asmg.probe_match   # Haiku vs Sonnet on repos both probed, prints pairs to eyeball
"""
import json
import re
import statistics as st

from asmg.backend import Backend, OpenRouterBackend
from asmg.probe import LOG_PATH, parse_capabilities

JUDGE_MODEL = "anthropic/claude-haiku-5.5"


def _listing(caps: list[dict], tag: str) -> str:
    return "\n".join(f"{tag}{i + 1}: {c['name']} - {c.get('rationale') or c.get('evidence') or ''}"
                     for i, c in enumerate(caps))


def match(a: list[dict], b: list[dict], backend: Backend,
          model: str = JUDGE_MODEL) -> list[tuple[int | None, str]]:
    """For each capability in a: (index of the capability in b that covers the same kind of work, grade),
    or (None, "none"). Grade is "full" or "partial". Items are tagged A1.. / B1.. and the judge answers
    with an {"A1": {"b": "B3", "grade": "full"}} object: bare numeric indices on both lists let Haiku
    scramble the mapping."""
    prompt = (
        "Two lists of capabilities (tasks a small specialized model could do) were written for the same "
        "software repository. For each item in list A, name the item in list B that describes the same kind "
        "of work, or null if none does. Different wording for the same work counts as a match; a broader or "
        "narrower item counts only if it mostly covers the same work. Grade each match \"full\" (B does all of A's work) "
        "or \"partial\" (B covers only part of it). Each B item may match several A items.\n\n"
        f"LIST A:\n{_listing(a, 'A')}\n\nLIST B:\n{_listing(b, 'B')}\n\n"
        'Reply with only a JSON object with one key per A item, e.g. {"A1": {"b": "B3", "grade": "full"}, "A2": null}.')
    text = backend.complete(model, prompt, max_tokens=4000).text
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    if not isinstance(out, dict) or any(f"A{i + 1}" not in out for i in range(len(a))):
        raise RuntimeError(f"judge reply not usable: {text[:120]!r}")
    res = []
    for i in range(len(a)):
        r = out[f"A{i + 1}"]
        grade = r.get("grade") if isinstance(r, dict) else "full"
        v = re.fullmatch(r"B(\d+)", str(r.get("b") if isinstance(r, dict) else r))
        ok = v and 0 < int(v.group(1)) <= len(b)
        res.append((int(v.group(1)) - 1, "partial" if grade == "partial" else "full") if ok else (None, "none"))
    return res


def _rank(c: dict) -> float:
    return float(c["weight"]) * float(c.get("distillable") or 0.5)


def score(a: list[dict], b: list[dict], matches: list[int | None]) -> dict:
    """How well label a agrees with label b. name_match = share of a's capabilities found in b."""
    pairs = [(a[i], b[j]) for i, j in enumerate(matches) if j is not None]
    top_a = sorted(range(len(a)), key=lambda i: -_rank(a[i]))[:3]
    top_b = set(sorted(range(len(b)), key=lambda j: -_rank(b[j]))[:3])
    return {"name_match": len(pairs) / len(a),
            "weight_err": st.mean(abs(float(x["weight"]) - float(y["weight"])) for x, y in pairs) if pairs else None,
            "distill_err": st.mean(abs(float(x.get("distillable") or .5) - float(y.get("distillable") or .5))
                                   for x, y in pairs) if pairs else None,
            "top3": sum(matches[i] in top_b for i in top_a) / len(top_a)}


def main():
    rows = [json.loads(l) for l in LOG_PATH.read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        if r["probe_version"] == "4":
            by.setdefault(r["source"], {})[r["model"].split("/")[1]] = r
    both = [(s, d["claude-haiku-5.5"], d["claude-sonnet-5.5"]) for s, d in by.items()
            if "claude-haiku-5.5" in d and "claude-sonnet-5.5" in d]
    backend, res = OpenRouterBackend(), []
    for s, h, so in both:
        A, B = parse_capabilities(h["reply"]), parse_capabilities(so["reply"])
        m_ab, m_ba = ([j for j, _ in match(x, y, backend)] for x, y in ((A, B), (B, A)))
        sc = score(A, B, m_ab)
        res.append((sc, score(B, A, m_ba)["name_match"]))
        print(f"\n== {s}  haiku->sonnet {sc['name_match']:.2f}  sonnet->haiku {res[-1][1]:.2f}")
        for i, j in enumerate(m_ab):
            print(f"  {A[i]['name']:45} -> {B[j]['name'] if j is not None else '(none)'}")
    f = lambda k: st.mean(x[0][k] for x in res if x[0][k] is not None)
    print(f"\n{len(res)} repos  haiku->sonnet name_match {f('name_match'):.2f}  sonnet->haiku {st.mean(x[1] for x in res):.2f}  "
          f"weight_err {f('weight_err'):.2f}  distill_err {f('distill_err'):.2f}  top3 {f('top3'):.2f}")


if __name__ == "__main__":
    main()
