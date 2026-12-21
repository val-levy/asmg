"""Chat shell. Look borrowed from Anvyl (amber palette, ASCII markers); behaviour is ASMG's own.
Core (Shell, harness) is stdlib; rich/prompt_toolkit are imported only in run()."""
import difflib
import re
import shlex
import subprocess
from pathlib import Path

from asmg import router, scheduler, stub

ACCENT, MUTED, RED = "#ffaf01", "#a0a0a8", "#e51300"  # Anvyl palette, dark variant
COMMANDS = {"/node": "pick a node for the next instruction only", "/nodes": "library and load state",
            "/probe": "probe a repo", "/lib": "library commands", "/help": "this list", "/quit": "leave"}
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")   # terminal controls, zero-width and bidi (keeps \n and \t)
BLOCK = re.compile(r"```(file:(?P<path>\S+)|sh)\n(?P<body>.*?)```", re.S)


def safe_path(cwd, rel) -> Path:
    """Path inside cwd with no symlink on the way. Raises ValueError otherwise."""
    root, p = Path(cwd).resolve(), Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path outside working directory: {rel}")
    cur = root
    for part in p.parts:
        cur /= part
        if cur.is_symlink():
            raise ValueError(f"symlink in path: {rel}")
    cur.resolve().relative_to(root)
    return cur


def clean(s):
    return CTRL.sub("?", str(s))


def harness(proposal, cwd, ask, say):
    """Show each proposed file edit (as a diff) or command, ask, then apply. Nodes never apply anything.
    Proposals are untrusted text: anything shown is stripped of control characters, and a path or command
    that contains them is refused (an escape sequence could rewrite the prompt the user is answering)."""
    n = 0
    for m in BLOCK.finditer(proposal):
        if m["path"]:
            if CTRL.search(m["path"]):
                say("refused: control characters in path")
                continue
            try:
                p = safe_path(cwd, m["path"])
            except ValueError as e:
                say(f"refused: {clean(e)}")
                continue
            old = p.read_text().splitlines(True) if p.is_file() else []
            say(clean("".join(difflib.unified_diff(old, m["body"].splitlines(True), f"a/{m['path']}", f"b/{m['path']}"))))
            if ask(f"apply edit to {m['path']}? [y/N] "):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(m["body"])
                n += 1
        else:
            if CTRL.search(m["body"]):
                say("refused: control characters in command")
                continue
            try:
                argv = shlex.split(m["body"])
            except ValueError:
                say("refused: command does not parse")
                continue
            say(f"$ {shlex.join(argv)}")   # exactly what will run
            if ask("run it? [y/N] "):  # ponytail: no sandbox; the permission prompt is the only gate
                r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=60)
                say(clean(r.stdout + r.stderr))
                n += 1
    return n


class Shell:
    def __init__(self, nodes, backend, cwd=".", budget=8 * 10**9, router_bytes=10**9, teacher="teacher-stub",
                 local=None, say=print, ask=lambda q: input(q).strip().lower().startswith("y")):
        self.nodes = {n.id: n for n in nodes}
        self.backend, self.cwd, self.teacher, self.say, self.ask = backend, cwd, teacher, say, ask
        self.local = local  # text -> text distilled router, or None (teacher only)
        self.mem = scheduler.Memory(budget, router_bytes)
        self.budget = budget
        self.pending = None  # one-shot /node override
        self.active = "-"
        self.decision = "-"

    def status(self):
        used = self.mem.used(self.nodes) / 1e9
        return (f"node: {self.active} | loaded: {','.join(self.mem.loaded) or '-'} | "
                f"mem {used:.1f}/{self.mem.avail / 1e9:.1f} GB | router: {self.decision}")

    def command(self, line) -> bool:
        """Handle a line. Returns False to quit."""
        cmd, _, rest = line.partition(" ")
        rest = rest.strip()
        if cmd == "/quit":
            return False
        if cmd == "/node":
            nid, _, msg = rest.partition(" ")
            if not nid:
                return self.command("/nodes")
            if nid not in self.nodes:
                self.say(f"unknown node {nid!r}; /node lists them")
            elif msg.strip():
                self.turn(msg.strip(), override=nid)
            else:
                self.pending = nid
                self.say(f"next instruction goes to {nid}")
        elif cmd in ("/nodes", "/lib"):
            for n in self.nodes.values():
                self.say(f"{'*' if n.id in self.mem.loaded else ' '} {n.id:<14}{n.domain:<9}{n.weights_bytes / 1e9:.1f} GB")
        elif cmd == "/probe":
            self.say("run `asmg probe <repo>` (shell integration comes with the real library)")  # ponytail
        elif cmd == "/help":
            for c, d in COMMANDS.items():
                self.say(f"{c:<8}{d}")
        else:
            self.say(f"unknown command {cmd}; /help")
        return True

    def turn(self, message, override=None):
        override, self.pending = override or self.pending, None  # /node applies to ONE instruction
        plan, row = router.route(message, list(self.nodes.values()), self.backend, self.teacher, override,
                                local=self.local)
        self.decision = ("override " if override else "") + ("escalate" if plan.escalate and not plan.steps else
                          ",".join(s.node for s in plan.steps))
        if not plan.steps:
            self.say("router could not plan this (escalate to teacher); try /node")
            router.set_outcome(row, "escalated")
            return
        remaining, done, last, applied = list(plan.steps), set(), None, 0
        try:
            while remaining:
                s = scheduler.pick_next(remaining, done, set(self.mem.loaded), last, self.nodes)
                remaining.remove(s)
                node = self.nodes[s.node]
                ev = self.mem.ensure(node, self.nodes, {r.node for r in remaining})
                self.active = s.node
                self.say(f"[{s.id}] {s.node}" + (f" (evicted {', '.join(ev)})" if ev else "") + f": {s.instruction}")
                text = self.backend.complete(node.model_ref, s.instruction).text
                self.say(text)
                applied += harness(text, self.cwd, self.ask, self.say)
                done.add(s.id)
                last = s.node
                self.say(self.status())
            router.set_outcome(row, "applied" if applied else "declined")
        except KeyboardInterrupt:  # Ctrl-C at a permission prompt cancels the turn, not the shell
            router.set_outcome(row, "declined")
            self.say("cancelled")
        except Exception as e:
            router.set_outcome(row, f"error: {e}")
            self.say(f"error: {e}")


def run():
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import FormattedText
    from rich.console import Console
    from rich.text import Text

    con = Console()
    from asmg import router_train
    sh = Shell(stub.nodes(), stub.StubBackend(), cwd=".", local=router_train.local_router(),
               say=lambda t: con.print(Text(str(t)), highlight=False))

    class Slash(Completer):
        def get_completions(self, doc, _):
            t = doc.text_before_cursor
            if t.startswith("/node "):  # all nodes, filtered as you type
                q = t[6:]
                for n in sh.nodes.values():
                    if q in n.id or q in n.domain:
                        yield Completion(n.id, start_position=-len(q), display_meta=n.domain)
            elif t.startswith("/") and " " not in t:
                for c, d in COMMANDS.items():
                    if c.startswith(t):
                        yield Completion(c, start_position=-len(t), display_meta=d)

    con.print(Text.assemble(("> ", ACCENT), ("asmg", f"bold {ACCENT}"), ("  stub library, type / for commands", MUTED)))
    ps = PromptSession(completer=Slash(), complete_while_typing=True,
                       bottom_toolbar=lambda: FormattedText([("", " " + sh.status())]))
    while True:
        try:
            line = ps.prompt(FormattedText([(ACCENT, "> ")])).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("exit", "quit"):
            break
        if line.startswith("/"):
            if not sh.command(line):
                break
        else:
            sh.turn(line)
