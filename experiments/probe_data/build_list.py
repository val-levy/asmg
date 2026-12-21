"""Build a stratified list of ~500 GitHub repos for probe training data.

    python3 experiments/probe_data/build_list.py   # writes experiments/probe_data/repos_500.txt

Cells = language x domain topic (what the project is), plus language x size bucket with no topic
(how it is laid out: tiny flat libraries up to large multi-package repos). Permissive licenses only,
300-5000 stars, not archived, recently updated, under 100 MB. Round-robin across cells so no language
or domain dominates. GitHub search allows ~30 queries/minute, so this sleeps between calls (about 10 min).
"""
import json
import random
import subprocess
import time
from pathlib import Path

LANGS = ["python", "javascript", "typescript", "go", "rust", "java", "kotlin", "swift", "c", "cpp",
         "csharp", "ruby", "php", "dart", "shell", "scala"]
TOPICS = ["cli", "machine-learning", "game", "embedded", "database", "docker", "android", "compiler",
          "api", "security", "data-science", "web-framework", "monorepo", "testing"]
SIZES = {"tiny": "<1000", "mid": "1000..20000", "large": "20000..100000"}  # KB
LICENSES = ["mit", "apache-2.0", "bsd-3-clause"]
TARGET = 500
OUT = Path(__file__).parent / "repos_500.txt"


def search(lang, topic=None, size="<100000", limit=6):
    args = ["gh", "search", "repos", "--language", lang, "--stars", "300..5000", "--size", size,
            "--archived=false", "--updated", ">2026-01-01", "--limit", str(limit), "--json", "fullName"]
    for lic in LICENSES[:1]:  # one license per query (gh ANDs them); MIT is the largest pool
        args += ["--license", lic]
    if topic:
        args += ["--topic", topic]
    r = subprocess.run(args, capture_output=True, text=True, timeout=60)
    time.sleep(2.2)
    return [x["fullName"] for x in json.loads(r.stdout)] if r.returncode == 0 and r.stdout.strip() else []


def main():
    cells = {(l, t): search(l, t) for l in LANGS for t in TOPICS}
    cells |= {(l, s): search(l, None, size) for l in LANGS for s, size in SIZES.items()}
    random.seed(0)
    pools = [random.sample(v, len(v)) for v in cells.values() if v]
    random.shuffle(pools)
    picked = []
    while len(picked) < TARGET and any(pools):
        for p in pools:
            if p and len(picked) < TARGET:
                n = p.pop()
                if n not in picked:
                    picked.append(n)
    OUT.write_text("# stratified language x domain x size; MIT, 300-5000 stars, updated 2026, <100MB\n" + "\n".join(picked) + "\n")
    print(f"{len(picked)} repos from {sum(bool(v) for v in cells.values())}/{len(cells)} non-empty cells -> {OUT}")


if __name__ == "__main__":
    main()
