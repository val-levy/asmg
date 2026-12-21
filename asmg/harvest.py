"""Run the probe over many GitHub repos to build distillation data (appends to the probe log).

    python3 -m asmg.harvest experiments/probe_pilot/repos.txt --max-cost 5 --dry-run
    python3 -m asmg.harvest experiments/probe_pilot/repos.txt --max-cost 5

repos.txt: one `owner/name` per line. Build one with e.g.
    gh search repos "language:go stars:>500" --limit 50 --json fullName -q '.[].fullName'
Repos already in the log are skipped, so reruns only pay for new ones.
Clones are shallow (200 commits, enough for the churn signal), read-only text (nothing is ever executed), and deleted after probing.
"""
import argparse
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from asmg.backend import OpenRouterBackend, Reply
from asmg import chunk_probe as chunked
from asmg.probe import DEFAULT_MODEL, LOG_PATH, PROBE_VERSION, probe


VALID_NAME = re.compile(r"^[\w.-]+/[\w.-]+$")


def git_clone(name: str, dest: Path):
    subprocess.run(["git", "clone", "--depth", "200", "--quiet", f"https://github.com/{name}.git", str(dest)],
                   check=True, timeout=300, capture_output=True,
                   env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})


def done_sources(log_path: Path, model: str, version: str = PROBE_VERSION) -> set:
    """Repos already probed with this version by this model (anything else is re-probed)."""
    if not log_path.exists():
        return set()
    rows = (json.loads(l) for l in log_path.read_text().splitlines() if l.strip())
    return {r["source"] for r in rows if r.get("probe_version") == version and r.get("model") == model}


class _Spend:
    """Wraps a backend to total the cost (threads add under the GIL; exact enough for a cap)."""
    def __init__(self, inner):
        self.inner, self.total = inner, 0.0

    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True) -> Reply:
        r = self.inner.complete(model, prompt, max_tokens, temperature, reasoning)
        self.total += r.cost
        return r


def harvest(names, backend, model=DEFAULT_MODEL, log_path=LOG_PATH, max_cost=5.0, workers=4,
            clone=git_clone, probe_fn=probe, version=PROBE_VERSION) -> dict:
    bad = [n for n in names if not VALID_NAME.match(n)]
    if bad:
        raise ValueError(f"not owner/name: {bad[:3]}")
    done = done_sources(log_path, model, version)
    todo = [n for n in dict.fromkeys(names) if n not in done]
    spend, stats = _Spend(backend), {"probed": 0, "failed": 0, "skipped_budget": 0, "already_done": len(names) - len(todo)}

    def one(name):
        if spend.total >= max_cost:
            stats["skipped_budget"] += 1
            return
        with tempfile.TemporaryDirectory() as d:
            try:
                clone(name, Path(d) / "repo")
                probe_fn(Path(d) / "repo", spend, model, log_path, source=name)
                stats["probed"] += 1
            except Exception as e:  # one bad repo (clone fail, API error) must not stop the batch
                stats["failed"] += 1
                print(f"FAILED {name}: {str(e)[:200]}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    stats["cost"] = round(spend.total, 4)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", help="file of owner/name lines")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-cost", type=float, default=5.0, help="stop starting new probes past this many dollars")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunked", action="store_true", help="directory-chunked probe (logs/probe/chunks.jsonl under ASMG_HOME)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = [l.strip() for l in Path(a.repos).read_text().splitlines() if l.strip() and not l.startswith("#")]
    mode = (dict(log_path=chunked.LOG_PATH, probe_fn=chunked.chunk_probe, version=chunked.CHUNK_VERSION) if a.chunked
            else dict(log_path=LOG_PATH, probe_fn=probe, version=PROBE_VERSION))
    if a.dry_run:
        done = done_sources(mode["log_path"], a.model, mode["version"])
        print(f"{len(set(names) - done)} repos to probe, {len(set(names) & done)} already logged at v{mode['version']} for {a.model}; nothing sent")
        return
    print(harvest(names, OpenRouterBackend(), a.model, max_cost=a.max_cost, workers=a.workers, **mode))


if __name__ == "__main__":
    main()
