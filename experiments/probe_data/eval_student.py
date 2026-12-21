"""Score the local student against Haiku on the held-out test repos.

    python3 experiments/probe_data/eval_student.py <mlx model dir or HF id> [--adapter DIR] [--limit N] [--name tag]

(a) merged model:   eval_student.py out/probe-student/merged-4bit --name merged
(b) base + adapter: eval_student.py mlx-community/Qwen2.5-1.5B-Instruct-4bit --adapter out/probe-student/adapter-mlx --name adapter

For each test repo the student runs the real pipeline: one generation per directory chunk, then one merge
generation over ITS OWN chunk outputs. The final list is compared with Haiku's merged label for the same repo
using the LLM judge (asmg/probe_match.py), in both directions. Judge calls cost a fraction of a cent each;
the student itself runs locally. Results: data/probe/student/eval_<name>.json (per-repo scores and outputs).
"""
import argparse
import json
import statistics as st
import time
from dataclasses import asdict
from pathlib import Path

from asmg.backend import OpenRouterBackend
from asmg.chunk_probe import merge_prompt
from asmg.probe import parse_capabilities, verify
from asmg.probe_match import JUDGE_MODEL, match, score

ROOT = Path(__file__).resolve().parents[2]
LOG, SPLIT = ROOT / "data" / "probe" / "chunks.jsonl", ROOT / "data" / "probe" / "student" / "split.json"
MAX_NEW = 3000   # tokens; teacher merge replies reach ~2k tokens


def generate(model, tok, prompt):
    from mlx_lm import generate as gen
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    return gen(model, tok, prompt=text, max_tokens=MAX_NEW, verbose=False)


def student_probe(model, tok, chunks):
    """chunks: the logged chunk rows of one repo (prompt, files, share, extensions). Returns (final caps, chunk outputs)."""
    results, outs = [], []
    for r in chunks:
        reply = generate(model, tok, r["prompt"])
        caps = verify(parse_capabilities(reply), r["files"])
        outs.append({"chunk": r["chunk"], "reply": reply, "kept": [asdict(c) for c in caps]})
        results.append((r["chunk"], r["share"], [asdict(c) | {"rationale": c.evidence[0]} for c in caps]))
    reply = generate(model, tok, merge_prompt(chunks[0]["extensions"], results))
    files = sorted({f for r in chunks for f in r["files"]})
    return [asdict(c) for c in verify(parse_capabilities(reply), files)], outs, reply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--adapter", default=None, help="mlx-format adapter dir (asmg.adapter_convert), applied on top of MODEL")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test repos (0 = all)")
    ap.add_argument("--name", default="student")
    ap.add_argument("--labels", default=str(LOG), help="chunks.jsonl holding the reference labels (and the chunk prompts)")
    ap.add_argument("--teacher", default="anthropic/claude-haiku-5.5", help="which model's rows in --labels are the reference")
    ap.add_argument("--split", default=str(SPLIT), help="split.json with the test repos")
    ap.add_argument("--judge", default=JUDGE_MODEL, help="OpenRouter model id that matches capabilities")
    ap.add_argument("--out", default=str(ROOT / "data" / "probe" / "student"), help="directory for eval_<name>.json")
    a = ap.parse_args()
    from mlx_lm import load
    model, tok = load(a.model, adapter_path=a.adapter)
    rows = [json.loads(l) for l in Path(a.labels).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["model"] == a.teacher]
    test = json.loads(Path(a.split).read_text())["test"]
    test = [t for t in test if any(r["source"] == t and r["kind"] == "merge" for r in rows)]   # repos the teacher failed to label are skipped
    test = test[:a.limit] if a.limit else test
    judge, results = OpenRouterBackend(), []
    for i, src in enumerate(test, 1):
        mine = [r for r in rows if r["source"] == src]
        chunks, teacher = [r for r in mine if r["kind"] == "chunk"], next(r for r in mine if r["kind"] == "merge")["kept"]
        t0 = time.time()
        final, outs, raw = student_probe(model, tok, chunks)
        if final:
            idx = lambda x, y: [j for j, _ in match(x, y, judge, a.judge)]   # match() returns (index, grade); partial counts as a match
            fwd, back = score(final, teacher, idx(final, teacher)), score(teacher, final, idx(teacher, final))
        else:  # unparseable or empty: counts as a total miss, no judge call
            fwd = back = {"name_match": 0.0, "weight_err": None, "distill_err": None, "top3": 0.0}
        results.append({"source": src, "student": final, "chunks": outs, "raw_merge": raw, "student_in_teacher": fwd,
                        "teacher_in_student": back, "seconds": time.time() - t0})
        print(f"[{i}/{len(test)}] {src}: student {len(final)} caps, in teacher {fwd['name_match']:.2f}, "
              f"teacher in student {back['name_match']:.2f} ({time.time() - t0:.0f}s)")
    mean = lambda key, side: st.mean(r[side][key] for r in results if r[side][key] is not None) if any(
        r[side][key] is not None for r in results) else float("nan")
    summary = {"repos": len(results), "failed_to_produce_label": sum(not r["student"] for r in results),
               "student_in_haiku": mean("name_match", "student_in_teacher"), "haiku_in_student": mean("name_match", "teacher_in_student"),
               "weight_err": mean("weight_err", "student_in_teacher"), "distill_err": mean("distill_err", "student_in_teacher"),
               "top3": mean("top3", "student_in_teacher")}
    summary["reference"], summary["judge"] = a.teacher, a.judge
    out = Path(a.out) / f"eval_{a.name}.json"
    out.write_text(json.dumps({"summary": summary, "repos": results}, indent=1))
    print(json.dumps(summary, indent=1), "\nreference: Haiku vs Sonnet name match 0.97 / 0.82, weight err 0.08, top3 0.81\n->", out)


if __name__ == "__main__":
    main()
