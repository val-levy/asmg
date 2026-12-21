"""Chunked probe: one teacher call per directory chunk, then one call that merges the chunks.

A 1-3B student can't read a whole-repo census, so it learns two small skills instead:
  chunk -> capabilities for that directory      (kind="chunk" rows)
  all chunks' capabilities -> repo capabilities (kind="merge" rows; this is the end-to-end label)
A repo's rows are written only after the merge succeeds, so a failed repo logs nothing and a rerun redoes it.

CLI: python3 -m asmg.chunk_probe <repo> [--model ID] [--dry-run]
Bulk: python3 -m asmg.harvest repos.txt --chunked
"""
import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from asmg.backend import Backend, OpenRouterBackend
from asmg.home import asmg_home, ensure_home, logs_dir
from asmg.probe import (DEFAULT_MODEL, KEY_CHARS, KEY_NAMES, REPLY_FORMAT, RULES, SAMPLE_CHARS, _LOG_LOCK, _churn,
                        _dir_of, _evenly, _is_noise, _spread_by_share, parse_capabilities, read_texts, verify)

CHUNK_VERSION = "1"
LOG_PATH = logs_dir() / "probe" / "chunks.jsonl"
MAX_CHUNKS = 8          # biggest directories get a chunk each; the rest share one "(other)" chunk
MAX_CHUNK_FILES = 60    # file names listed per chunk
MAX_CHUNK_KEYS, MAX_CHUNK_SAMPLES = 3, 7   # a chunk prompt is then ~20k chars, about 5k tokens
OTHER = "(other)"
MAX_TOKENS = 12000      # hidden reasoning counts against this; 4000 truncated long merge replies
MAX_MERGED = 8          # whole-repo Haiku labels average ~8 capabilities


@dataclass
class Chunk:
    name: str                 # directory (depth <= 3) or OTHER
    files: list[str]          # every useful file in the chunk
    listed: list[str]         # files shown in the prompt
    keys: dict[str, str]
    samples: dict[str, str]
    churn: int = 0            # file touches in recent commits


@dataclass
class RepoView:
    files: list[str]          # every readable file (what a cited path is checked against)
    extensions: dict[str, int]
    chunks: list[Chunk]
    total_useful: int = 0
    commits: int = 0
    total_churn: int = 0


def split(root: str | Path) -> RepoView:
    root = Path(root).resolve()
    texts = read_texts(root)
    useful = [r for r in sorted(texts) if not _is_noise(r)]
    by_dir: dict[str, list[str]] = {}
    for r in useful:
        by_dir.setdefault(_dir_of(r), []).append(r)
    order = sorted(by_dir, key=lambda d: (-len(by_dir[d]), d))
    groups = {d: by_dir[d] for d in order[:MAX_CHUNKS - 1 if len(order) > MAX_CHUNKS else MAX_CHUNKS]}
    rest = [r for d in order[len(groups):] for r in by_dir[d]]
    if rest:
        groups[OTHER] = sorted(rest)
    churn, _, commits = _churn(root, set(useful))
    exts: dict[str, int] = {}
    for r in texts:
        e = Path(r).suffix or Path(r).name
        exts[e] = exts.get(e, 0) + 1
    chunks = []
    for name, files in groups.items():
        keys = [r for r in files if Path(r).name.lower() in KEY_NAMES][:MAX_CHUNK_KEYS]
        by_ext: dict[str, list[str]] = {}
        for r in files:
            if r not in keys:
                by_ext.setdefault(Path(r).suffix, []).append(r)
        picked = [r for g in _spread_by_share(by_ext, MAX_CHUNK_SAMPLES) for r in g]
        touches = sum(n for d, n in churn.items() if d == name or (name == OTHER and d not in groups))
        chunks.append(Chunk(name, files, _evenly(files, MAX_CHUNK_FILES), {r: texts[r][:KEY_CHARS] for r in keys},
                            {r: texts[r][:SAMPLE_CHARS] for r in picked}, touches))
    return RepoView(sorted(texts), dict(sorted(exts.items(), key=lambda kv: -kv[1])), chunks, len(useful),
                    commits, sum(churn.values()))


INTRO = ("You are the probe for a system that builds a graph of small specialized models for one "
         "environment. ")


def share_text(v: RepoView, c: Chunk) -> str:
    share = f"{len(c.files)} of {v.total_useful} files"
    if v.commits:
        share += f"; {c.churn} of {v.total_churn} file touches over the last {v.commits} commits"
    return share


def top_extensions(v: RepoView) -> dict:
    return dict(list(v.extensions.items())[:12])


def chunk_prompt(v: RepoView, c: Chunk) -> str:
    share = share_text(v, c)
    return (INTRO + "You are looking at ONE DIRECTORY (a chunk) of a larger repository; a later step merges the "
            "chunks. Decide which specialized capabilities (one model each) the work in this chunk calls for.\n\n"
            + RULES + "- Judge this chunk on its own. If it shows no work worth a model, reply [].\n" + REPLY_FORMAT
            + f"REPOSITORY FILE EXTENSIONS: {json.dumps(top_extensions(v))}\n"
            f"CHUNK: {c.name} ({share})\n\n"
            f"FILES ({len(c.listed)} of {len(c.files)}):\n" + "\n".join(c.listed) + "\n\n"
            + "".join(f"KEY FILE {r}:\n{t}\n\n" for r, t in c.keys.items())
            + "".join(f"SAMPLE {r}:\n{t}\n\n" for r, t in c.samples.items()))


def merge_prompt(extensions: dict, chunks: list[tuple[str, str, list[dict]]]) -> str:
    """chunks = (chunk name, share text, that chunk's capability dicts). Takes plain data so the eval can
    rebuild it from the student's chunk outputs."""
    blocks = []
    for name, share, caps in chunks:
        body = "\n".join(json.dumps({k: x.get(k, "") for k in ("name", "weight", "distillable", "distill_reason",
                                                                "rationale", "paths")}, ensure_ascii=False) for x in caps)
        blocks.append(f"CHUNK {name} ({share}):\n{body or '(none)'}\n")
    return (INTRO + "Capability lists were written separately for each directory chunk of ONE repository. "
            "Combine them into the list for the whole repository.\n\n"
            + RULES + "- Merge items that are the same kind of work under different names. Re-rate weight for the whole "
            "repository on the same anchors, independently per capability (several can be high); a chunk's share of "
            "files and recent activity is evidence of how much work a capability generates, not a divisor. paths are "
            "chosen from the paths cited in the chunk lists. "
            f"Return at most {MAX_MERGED} capabilities, the most important.\n"
            + REPLY_FORMAT + f"REPOSITORY FILE EXTENSIONS: {json.dumps(extensions)}\n\n"
            + "\n".join(blocks))


def template_hash() -> str:
    v, c = RepoView([], {}, []), Chunk("", [], [], {}, {})
    return hashlib.sha256((chunk_prompt(v, c) + merge_prompt({}, [])).encode()).hexdigest()[:8]


def _ask(backend, model, prompt, temperature, tries=2):
    """One call, retried once if the reply isn't a valid JSON array. An empty/garbled reply (e.g. credit
    ran out) must never become a label; "[]" is valid (a chunk can have nothing worth a model)."""
    for attempt in range(tries):
        reply = backend.complete(model, prompt, max_tokens=MAX_TOKENS, temperature=temperature)
        m = re.search(r"\[.*\]", reply.text, re.S)
        try:
            if m:
                json.loads(m.group(0))
                return reply, parse_capabilities(reply.text)
        except json.JSONDecodeError:
            pass
    raise RuntimeError(f"no valid JSON array after {tries} tries: {reply.text[:120]!r}")


def chunk_probe(root: str | Path, backend: Backend, model: str = DEFAULT_MODEL, log_path: Path | None = LOG_PATH,
                source: str | None = None, temperature: float = 0.0) -> list:
    v = split(root)
    base = {"probe_version": CHUNK_VERSION, "template_hash": template_hash(), "temperature": temperature,
            "model": model, "source": source or str(root)}
    rows, results = [], []
    for c in v.chunks:
        prompt = chunk_prompt(v, c)
        reply, raw = _ask(backend, model, prompt, temperature)
        caps = verify(raw, c.files)
        results.append((c.name, share_text(v, c), [asdict(x) | {"rationale": x.evidence[0]} for x in caps]))
        rows.append({**base, "ts": time.time(), "kind": "chunk", "chunk": c.name, "share": share_text(v, c),
                     "extensions": top_extensions(v), "files": c.files, "prompt": prompt, "reply": reply.text,
                     "kept": [asdict(x) for x in caps], "dropped": len(raw) - len(caps), "cost": reply.cost,
                     "seconds": reply.seconds})
    if not any(caps for _, _, caps in results):
        raise RuntimeError("no chunk produced a valid capability")
    prompt = merge_prompt(top_extensions(v), results)
    reply, raw = _ask(backend, model, prompt, temperature)
    final = verify(raw, v.files)
    if not final:  # never log an empty repo label
        raise RuntimeError(f"merge produced no valid capabilities (raw={len(raw)})")
    rows.append({**base, "ts": time.time(), "kind": "merge", "chunk": None, "prompt": prompt, "reply": reply.text,
                 "kept": [asdict(x) for x in final], "dropped": len(raw) - len(final), "cost": reply.cost,
                 "seconds": reply.seconds})
    if log_path:
        if log_path.is_relative_to(asmg_home()):
            ensure_home()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, open(log_path, "a") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default=".")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true", help="print chunk sizes, call nothing")
    a = ap.parse_args()
    if a.dry_run:
        v = split(a.repo)
        for c in v.chunks:
            print(f"{c.name:40} {len(c.files):5} files  prompt {len(chunk_prompt(v, c)) // 4:5} tokens")
        print(f"{len(v.chunks)} chunks + 1 merge call; model {a.model}; nothing sent")
        return
    print(json.dumps([asdict(c) for c in chunk_probe(a.repo, OpenRouterBackend(), a.model)], indent=2))


if __name__ == "__main__":
    main()
