"""Turn data/probe/chunks.jsonl into mlx-lm chat files, split BY REPO (a repo's chunks and merge never straddle splits).

    python3 experiments/probe_data/to_chat.py            # -> data/probe/student/{train,valid,test}.jsonl + split.json
    python3 experiments/probe_data/to_chat.py --src data/probe/gptoss/chunks.jsonl --out data/probe/student-gptoss \
        --model openai/gpt-oss-120b

Each row (chunk or merge) is one example: prompt -> the teacher's verified capabilities as compact JSON
(not the raw reply: that has markdown fences and anything dropped by verification).
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "data" / "probe" / "chunks.jsonl", ROOT / "data" / "probe" / "student"
FIELDS = ("name", "weight", "distillable", "distill_reason", "rationale", "paths")


def split_of(source: str) -> str:
    """Stable 80/10/10 by repo name, so reruns and new repos never move an existing repo between splits."""
    h = int(hashlib.sha256(source.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "valid" if h == 1 else "train"


def target(kept: list[dict]) -> str:
    return json.dumps([{k: (c["evidence"][0] if k == "rationale" and c.get("evidence") else c.get(k, ""))
                        for k in FIELDS} for c in kept], ensure_ascii=False, separators=(",", ":"))


def main(src=SRC, out=OUT, model_filter="anthropic/claude-haiku-5.5"):
    rows = [json.loads(l) for l in Path(src).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["model"] == model_filter]  # never mix teachers
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"{s}.jsonl", "w") for s in ("train", "valid", "test")}
    sources = {s: set() for s in files}
    counts = {s: 0 for s in files}
    for r in rows:
        s = split_of(r["source"])
        sources[s].add(r["source"])
        counts[s] += 1
        files[s].write(json.dumps({"messages": [{"role": "user", "content": r["prompt"]},
                                                {"role": "assistant", "content": target(r["kept"])}]},
                                  ensure_ascii=False) + "\n")
    for f in files.values():
        f.close()
    (out / "split.json").write_text(json.dumps({s: sorted(v) for s, v in sources.items()}, indent=1))
    print({s: f"{counts[s]} rows / {len(sources[s])} repos" for s in files})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    a = ap.parse_args()
    main(a.src, a.out, a.model)
