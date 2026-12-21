"""Initial Probe: environment -> capability profile.

Main path (any environment): census() -> teacher model discovers capabilities -> verify() drops
anything citing paths that don't exist -> every session is appended to a JSONL log, which is the
training data for distilling the probe later.

Baseline (Python repos only, no AI): extract_facts() + score_capabilities().

CLI: python3 -m asmg.probe <repo> [--model ID] [--dry-run] [--static [--facts]]
"""
import argparse
import ast
import codecs
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from asmg.backend import Backend, OpenRouterBackend
from asmg.home import asmg_home, ensure_home, logs_dir

LANGS = {".py": "python", ".rs": "rust", ".js": "javascript", ".ts": "typescript",
         ".go": "go", ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp",
         ".md": "markdown", ".toml": "toml", ".json": "json", ".yaml": "yaml", ".yml": "yaml"}
# Never read, list or send to a model: credentials a probed directory may hold. ponytail: name patterns, not a scanner.
SECRET_DIRS = {".aws", ".ssh", ".gnupg", ".kube", ".docker", ".azure", ".config"}
SECRET_NAME = re.compile(r"\.env.*|\.netrc|_netrc|\.npmrc|\.pypirc|\.git-credentials|id_[a-z0-9]+|.*\.(pem|key|p12|pfx|jks|keystore|kdbx)"
                         r"|credentials?(\.\w+)?|secrets?\.\w+|authorized_keys|known_hosts", re.I)


def is_secret(rel: Path) -> bool:
    return bool(SECRET_DIRS & set(rel.parts[:-1])) or bool(SECRET_NAME.fullmatch(rel.name))


SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "dist", "build"}


@dataclass
class LangStats:
    files: int = 0
    lines: int = 0


@dataclass
class Symbol:
    path: str
    name: str
    kind: str            # "function" | "class" | "method"
    lineno: int
    docstring: bool
    lines: int


@dataclass
class RepoFacts:
    root: str
    languages: dict[str, LangStats] = field(default_factory=dict)
    symbols: list[Symbol] = field(default_factory=list)   # python only (stdlib ast)
    imports: dict[str, int] = field(default_factory=dict)  # top-level module -> files importing it
    test_files: int = 0
    unparsed: list[str] = field(default_factory=list)


@dataclass
class Capability:
    name: str
    weight: float
    evidence: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)  # files cited as evidence (LLM probe only)
    distillable: float | None = None  # how well a small model could do it (LLM probe only)
    distill_reason: str = ""


def _git(root: Path, *args: str) -> str:
    """Run git on a directory we don't trust. The probed repo's own config can name programs git
    will run (core.fsmonitor runs on `ls-files -o`), so override it and ignore user/system config."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0"}
    # every config key we know can make git exec a program named by the repo: fsmonitor (ls-files -o),
    # signature checking (log on a signed commit runs gpg.program), external diff/pager/hooks
    off = [f"{k}={v}" for k, v in (("core.fsmonitor", "false"), ("core.hooksPath", os.devnull), ("core.pager", "cat"),
                                   ("log.showSignature", "false"), ("gpg.program", "false"),
                                   ("gpg.ssh.program", "false"), ("gpg.x509.program", "false"),
                                   ("diff.external", "false"))]
    cmd = ["git", *[a for kv in off for a in ("-c", kv)], "-C", str(root), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60, env=env).stdout


def _tracked_files(root: Path):
    """git-tracked files if root is a repo (respects .gitignore); else walk. Capped at MAX_FILES,
    spread across the whole list, so a huge repo can't exhaust memory."""
    try:
        rels = [Path(r) for r in _git(root, "ls-files", "-co", "--exclude-standard").splitlines() if r]
        # a crafted index can name absolute or ".." paths
        paths = [root / r for r in rels if not r.is_absolute() and ".." not in r.parts]
    except (subprocess.SubprocessError, FileNotFoundError):
        paths = [p for p in root.rglob("*") if p.is_file()]
    files = _evenly(sorted(p for p in paths if p.is_file() and not SKIP_DIRS & set(p.relative_to(root).parts)),
                    MAX_FILES)
    base = root.resolve()  # resolving also catches a symlinked parent directory pointing outside root
    return [p for p in files if p.resolve().is_relative_to(base)]


def _python_symbols(rel: str, tree: ast.AST, facts: RepoFacts):
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    for m in mods:
        facts.imports[m] = facts.imports.get(m, 0) + 1

    def visit(body, in_class):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else ("method" if in_class else "function")
                facts.symbols.append(Symbol(rel, node.name, kind, node.lineno,
                                            ast.get_docstring(node) is not None,
                                            node.end_lineno - node.lineno + 1))
                if kind == "class":
                    visit(node.body, True)
    visit(tree.body, False)


def extract_facts(root: str | Path) -> RepoFacts:
    root = Path(root).resolve()
    facts = RepoFacts(root=str(root))
    for path in _tracked_files(root):
        lang = LANGS.get(path.suffix)
        if not lang or path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
            continue
        rel = str(path.relative_to(root))
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            facts.unparsed.append(rel)
            continue
        stats = facts.languages.setdefault(lang, LangStats())
        stats.files += 1
        stats.lines += text.count("\n") + 1
        if lang != "markdown" and ("test" in path.name.lower() or "tests" in path.parts):
            facts.test_files += 1
        if lang == "python":
            try:
                _python_symbols(rel, ast.parse(text), facts)
            except SyntaxError:
                facts.unparsed.append(rel)
    return facts


CODE_LANGS = {"python", "rust", "javascript", "typescript", "go", "java", "c", "cpp"}
LONG_SYMBOL = 40     # lines; above this a function/class is a refactor candidate
SYMBOLS_FULL = 200   # symbol count at which "explain" demand saturates


def score_capabilities(facts: RepoFacts) -> list[Capability]:
    """Weight in [0,1] = how much work of this kind the repo creates (need, not current quality).

    ponytail: fixed taxonomy + hand-set thresholds. Upgrade to a discovered taxonomy / learned
    weights once Phase 4 gives real node-performance data to fit against.
    """
    caps = []
    code = {l: s for l, s in facts.languages.items() if l in CODE_LANGS}
    code_lines = sum(s.lines for s in code.values())
    for lang, s in sorted(code.items()):
        caps.append(Capability(f"code:{lang}", s.lines / code_lines,
                               [f"{s.files} files, {s.lines} lines ({s.lines / code_lines:.0%} of code)"]))

    syms = facts.symbols
    if syms:
        bare = sum(not x.docstring for x in syms)
        caps.append(Capability("docstring", bare / len(syms),
                               [f"{bare}/{len(syms)} symbols have no docstring"]))
        long_ = sum(x.lines > LONG_SYMBOL for x in syms)
        caps.append(Capability("refactor", min(1.0, 5 * long_ / len(syms)),
                               [f"{long_}/{len(syms)} symbols over {LONG_SYMBOL} lines"]))
        caps.append(Capability("explain", min(1.0, len(syms) / SYMBOLS_FULL),
                               [f"{len(syms)} symbols to understand"]))

    src_files = sum(s.files for s in code.values()) - facts.test_files
    if src_files > 0:
        ratio = facts.test_files / src_files
        caps.append(Capability("test-writing", max(0.0, 1 - ratio),
                               [f"{facts.test_files} test files for {src_files} source files"]))

    md = facts.languages.get("markdown")
    if md and code_lines:
        caps.append(Capability("docs", min(1.0, md.lines / code_lines),
                               [f"{md.lines} doc lines vs {code_lines} code lines"]))
    return sorted(caps, key=lambda c: -c.weight)


# ---------- LLM probe ----------

DEFAULT_MODEL = "openai/gpt-oss-120b"  # Apache-2.0 teacher used for the 500-repo labels; about $0.0045/repo
# Bump by hand whenever census or prompt logic changes. Rows from different versions are not
# comparable training data. template_hash (auto) catches prompt edits you forget to bump for.
PROBE_VERSION = "4"  # 3 = + git churn signal, 4 = + distillable score
LOG_PATH = logs_dir() / "probe" / "probes.jsonl"  # holds excerpts of the probed environment
SEED_HINTS = ["code generation", "refactoring", "test writing", "docstrings/docs", "code review",
              "explanation", "data extraction", "config/ops"]
MAX_TREE, MAX_KEY, MAX_SAMPLE = 300, 12, 25   # entries / files / files
KEY_CHARS, SAMPLE_CHARS = 2000, 1200
MAX_FILE_BYTES = 1_000_000
MAX_FILES = 10_000      # files considered per environment
PREFIX_BYTES = 8192     # only this much of each file is kept (excerpts are at most 2000 chars)
MAX_DIRS = 80
CHURN_COMMITS, MIN_CHURN_COMMITS, MAX_HOT = 200, 10, 15
NOISE_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".lock", ".plist", ".iml",
                  ".map", ".pbxproj", ".xcscheme", ".bat"}
NOISE_NAMES = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "gradlew", "cargo.lock"}
_LOG_LOCK = threading.Lock()
KEY_NAMES = {"readme", "readme.md", "pyproject.toml", "package.json", "cargo.toml", "go.mod",
             "makefile", "dockerfile", "requirements.txt", "agents.md", "claude.md"}


@dataclass
class Census:
    root: str
    files: list[str]                  # every readable text file, relative paths
    extensions: dict[str, int]
    tree: list[str]                   # files spread evenly across the repo
    dirs: dict[str, int]              # directory (depth<=3) -> file count
    key_files: dict[str, str]
    samples: dict[str, str]
    churn: dict[str, int] = field(default_factory=dict)       # dir -> file touches in recent commits
    hot: list[tuple[str, int]] = field(default_factory=list)  # most-changed files
    commits: int = 0                                          # commits the churn covers (0 = no signal)


def census(root: str | Path) -> Census:
    """Language-agnostic snapshot of an environment. No parsing, just shape and excerpts."""
    root = Path(root).resolve()
    texts = read_texts(root)
    exts: dict[str, int] = {}
    for rel in texts:
        e = Path(rel).suffix or Path(rel).name
        exts[e] = exts.get(e, 0) + 1
    keys = [r for r in texts if Path(r).name.lower() in KEY_NAMES][:MAX_KEY]
    useful = [r for r in sorted(texts) if not _is_noise(r)]
    by_ext: dict[str, list[str]] = {}
    for rel in useful:
        if rel not in keys:
            by_ext.setdefault(Path(rel).suffix, []).append(rel)
    picked = [r for g in _spread_by_share(by_ext, MAX_SAMPLE) for r in g]
    dirs: dict[str, int] = {}
    for rel in useful:
        dirs[_dir_of(rel)] = dirs.get(_dir_of(rel), 0) + 1
    churn, hot, commits = _churn(root, set(useful))
    return Census(str(root), sorted(texts), dict(sorted(exts.items(), key=lambda kv: -kv[1])),
                  _evenly(useful, MAX_TREE), dict(sorted(dirs.items(), key=lambda kv: -kv[1])[:MAX_DIRS]),
                  {r: texts[r][:KEY_CHARS] for r in keys}, {r: texts[r][:SAMPLE_CHARS] for r in picked},
                  churn, hot, commits)


def read_texts(root: Path) -> dict[str, str]:
    """rel path -> first PREFIX_BYTES of every readable text file in the repo."""
    texts = {}
    for p in _tracked_files(root):
        if is_secret(p.relative_to(root)):
            continue
        if p.is_symlink() or p.stat().st_size > MAX_FILE_BYTES:  # untrusted repos: never follow links out
            continue
        try:
            text = _read_prefix(p)
        except OSError:
            continue
        if text is not None:
            texts[str(p.relative_to(root))] = text
    return texts


def _read_prefix(p: Path) -> str | None:
    """First PREFIX_BYTES of a text file, or None if it looks binary. A multibyte character cut by
    the prefix boundary is fine; invalid UTF-8 or a NUL byte means binary."""
    with open(p, "rb") as f:
        b = f.read(PREFIX_BYTES)
    if b"\0" in b:
        return None
    try:
        return codecs.getincrementaldecoder("utf-8")().decode(b, final=False)
    except UnicodeDecodeError:
        return None


def _dir_of(rel: str) -> str:
    return "/".join(Path(rel).parts[:-1][:3]) or "."


def _churn(root: Path, known: set[str]):
    """File touches per directory over the last commits: which parts of the repo are alive.
    Empty if there's no git history or too little of it (e.g. a depth-1 clone)."""
    try:
        out = _git(root, "log", f"-{CHURN_COMMITS}", "--relative", "--name-only", "--no-show-signature",
                   "--no-ext-diff", "--no-textconv", "--pretty=format:@@", "--", ".")
    except (subprocess.SubprocessError, FileNotFoundError):
        return {}, [], 0
    commits = out.count("@@")
    if commits < MIN_CHURN_COMMITS:
        return {}, [], 0
    files: dict[str, int] = {}
    for line in out.splitlines():
        if line in known:  # only files that still exist and aren't noise
            files[line] = files.get(line, 0) + 1
    dirs: dict[str, int] = {}
    for f, n in files.items():
        dirs[_dir_of(f)] = dirs.get(_dir_of(f), 0) + n
    top = lambda d, k: sorted(d.items(), key=lambda kv: -kv[1])[:k]
    return dict(top(dirs, MAX_DIRS)), top(files, MAX_HOT), commits


def _is_noise(rel: str) -> bool:
    """Files that tell a probe nothing about the work: lockfiles, images, generated code."""
    name = Path(rel).name.lower()
    return (name in NOISE_NAMES or Path(rel).suffix.lower() in NOISE_SUFFIXES
            or any(m in name for m in (".g.", ".freezed.", ".min.", ".generated.")))


def _evenly(items: list, n: int) -> list:
    """n items spread across the whole list (all of them if fewer), so no region is hidden."""
    return items if len(items) <= n else [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def _spread_by_share(groups: dict[str, list[str]], total: int) -> list[list[str]]:
    """Give each group a share of `total` slots proportional to its size (largest remainder)."""
    size = sum(len(g) for g in groups.values())
    if not size:
        return []
    quota = {k: min(len(g), total * len(g) / size) for k, g in groups.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True):
        if sum(take.values()) < total and take[k] < len(groups[k]):
            take[k] += 1
    return [_evenly(groups[k], take[k]) for k in groups if take[k]]


RULES = (
    "Rules:\n"
    "- Capabilities are tasks a small model could be trained to do, not topics. Be specific to "
    "this environment; don't force the hints if they don't fit.\n"
    f"- Hints, for naming consistency only: {', '.join(SEED_HINTS)}.\n"
    "- weight in [0,1] rates each capability INDEPENDENTLY on how much recurring work of this "
    "kind the environment generates. Weights do not need to sum to anything. Anchors: 1.0 = "
    "dominant, constant work; 0.5 = regular; 0.1 = occasional. Several can be high.\n"
    "- distillable in [0,1] rates, separately from weight, how reliably a small model (1-3B "
    "parameters) trained on examples from this environment could do this. High (0.8+): narrow, "
    "repetitive, templated work whose output a test, schema or compiler can check. Low (<0.3): "
    "needs broad judgment, cross-file design or open-ended prose. distill_reason is one short "
    "sentence.\n"
    "- paths = 2 to 5 files that themselves show this kind of work (for SQL authoring, cite "
    ".sql files, not READMEs about them). Use only paths shown below in the file list, "
    "samples or key files. Never invent paths.\n")
REPLY_FORMAT = ('Reply with only a JSON array: [{"name": "...", "weight": 0.0, "distillable": 0.0, "distill_reason": "...", "rationale": "...", '
                '"paths": ["..."]}]\n\n')


def build_prompt(c: Census) -> str:
    return (
        "You are the probe for a system that builds a graph of small specialized models for one "
        "environment. Study the environment snapshot below and decide which specialized "
        "capabilities (one model each) would be most useful to someone working in it.\n\n"
        + RULES + REPLY_FORMAT +
        f"FILE EXTENSIONS: {json.dumps(c.extensions)}\n"
        f"DIRECTORIES (files per directory):\n" + "\n".join(f"{d}: {n}" for d, n in c.dirs.items())
        + f"\n\nFILES ({len(c.tree)} of {len(c.files)}, spread across the repo):\n" + "\n".join(c.tree) + "\n\n"
        + (f"RECENT ACTIVITY (file touches per directory over the last {c.commits} commits):\n"
           + "\n".join(f"{d}: {n}" for d, n in c.churn.items())
           + "\nMOST CHANGED FILES:\n" + "\n".join(f"{f}: {n}" for f, n in c.hot) + "\n\n" if c.churn else "")
        + "".join(f"KEY FILE {r}:\n{t}\n\n" for r, t in c.key_files.items())
        + "".join(f"SAMPLE {r}:\n{t}\n\n" for r, t in c.samples.items())
    )


def template_hash() -> str:
    return hashlib.sha256(build_prompt(Census("", [], {}, [], {}, {}, {})).encode()).hexdigest()[:8]


def parse_capabilities(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def verify(raw: list[dict], files: list[str]) -> list[Capability]:
    """Keep capabilities that are well-formed and cite at least one real file."""
    known, caps = set(files), []
    for d in raw:
        paths = [p for p in d.get("paths", []) if p in known] if isinstance(d.get("paths"), list) else []
        try:
            weight = min(1.0, max(0.0, float(d["weight"])))
            name = str(d["name"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        try:
            dist = min(1.0, max(0.0, float(d["distillable"])))
        except (KeyError, TypeError, ValueError):
            dist = None  # optional: a missing score never drops a capability
        if name and paths:
            caps.append(Capability(name, weight, [str(d.get("rationale", ""))], paths,
                                   dist, str(d.get("distill_reason", ""))))
    return sorted(caps, key=lambda c: -c.weight)


def probe(root: str | Path, backend: Backend, model: str = DEFAULT_MODEL,
          log_path: Path | None = LOG_PATH, source: str | None = None,
          temperature: float = 0.0) -> list[Capability]:
    c = census(root)
    prompt = build_prompt(c)
    reply = backend.complete(model, prompt, temperature=temperature)
    raw = parse_capabilities(reply.text)
    caps = verify(raw, c.files)
    if not caps:  # never log an empty label: it would train the student to output nothing
        raise RuntimeError(f"no valid capabilities (raw={len(raw)}, reply={reply.text[:120]!r})")
    if log_path:  # one row per probe session = one (input, teacher output) training example
        if log_path.is_relative_to(asmg_home()):
            ensure_home()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, open(log_path, "a") as f:
            f.write(json.dumps({"ts": time.time(), "probe_version": PROBE_VERSION, "template_hash": template_hash(),
                                "temperature": temperature, "model": model, "source": source or c.root, "prompt": prompt,
                                "reply": reply.text, "kept": [asdict(x) for x in caps],
                                "dropped": len(raw) - len(caps), "cost": reply.cost,
                                "seconds": reply.seconds}, ensure_ascii=False) + "\n")
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default=".")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true", help="print prompt size, call nothing")
    ap.add_argument("--static", action="store_true", help="no-AI Python baseline")
    ap.add_argument("--facts", action="store_true", help="with --static: raw facts")
    a = ap.parse_args()
    if a.static:
        facts = extract_facts(a.repo)
        out = asdict(facts) if a.facts else [asdict(c) for c in score_capabilities(facts)]
    elif a.dry_run:
        c = census(a.repo)
        prompt = build_prompt(c)
        print(f"{len(c.files)} files, prompt {len(prompt)} chars (~{len(prompt) // 4} tokens), "
              f"model {a.model}; nothing sent")
        return
    else:
        out = [asdict(c) for c in probe(a.repo, OpenRouterBackend(), a.model, temperature=a.temperature)]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
