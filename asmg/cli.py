"""`asmg` entry point: thin dispatcher over library functions."""
import argparse
import importlib
import json
import re
import sys


def _shell():
    from asmg import shell  # ponytail: step 3 adds asmg/shell.py with run()
    shell.run()


def _delegate(main, prog, rest):
    sys.argv = [prog, *rest]
    main()


def ask_partials(partials, source="", input_fn=input):
    """Prompt use-as-is vs retrain for each partial match with no stored answer."""
    from asmg import lib_match
    for e in partials:
        if e["decision"]:
            continue
        ans = ""
        while ans not in ("u", "r"):
            ans = input_fn(f"{e['cap']!r} is only partly covered by {_clean(e['node_id'])}. [u]se it / [r]etrain? ").strip().lower()[:1]
        lib_match.record_decision(e, "use" if ans == "u" else "retrain", source)


def _lib(rest):
    from asmg import lib_match, library
    from asmg.graph import ModelNode
    ap = argparse.ArgumentParser(prog="asmg lib")
    sub = ap.add_subparsers(dest="op", required=True)
    sub.add_parser("list")
    sub.add_parser("show").add_argument("id")
    sub.add_parser("match").add_argument("repo")
    sub.add_parser("add").add_argument("node_json", help="path to a node.json (ModelNode fields + optional meta)")
    sub.add_parser("remove").add_argument("id")
    a = ap.parse_args(rest)
    library.init_library()
    if a.op == "list":
        for n, meta in library.list_nodes():
            print(_clean(f"{n.id}\t{n.version}\t{'meta' if meta else n.domain}\t{n.model_ref}"))   # node metadata may be hostile
    elif a.op == "show":
        import json
        from dataclasses import asdict
        n, meta = library.get_node(a.id)
        print(json.dumps({**asdict(n), "meta": meta}, indent=2))
    elif a.op == "add":
        import json
        d = json.loads(open(a.node_json).read())
        meta = d.pop("meta", False)
        library.add_node(ModelNode(**d), meta)
    elif a.op == "remove":
        library.remove_node(a.id)
    else:
        from asmg.backend import OpenRouterBackend
        from asmg.probe import probe
        be = OpenRouterBackend()
        caps = [{"name": c.name, "rationale": c.evidence[0] if c.evidence else ""}
                for c in probe(a.repo, be, source=a.repo)]
        res = lib_match.match_caps(caps, be, source=a.repo)
        ask_partials(res["partial"], a.repo)
        for k in ("covered", "partial", "missing"):
            print(f"{k}:")
            for e in res[k]:
                print(_clean(f"  {e['cap']}" + (f" -> {e['node_id']}" + (f" ({e['decision']})" if e["decision"] else "") if e["node_id"] else "")))


def _router(rest):
    from asmg import library, router_train
    ap = argparse.ArgumentParser(prog="asmg router")
    sub = ap.add_subparsers(dest="op", required=True)
    e = sub.add_parser("export", help="router_log -> mlx-lm LoRA train.jsonl/valid.jsonl")
    e.add_argument("--teacher", required=True, help="teacher_model whose rows to use")
    e.add_argument("--out", default=None)
    t = sub.add_parser("train-cmd", help="print the mlx_lm.lora command (does not run it)")
    t.add_argument("--data", default=None)
    t.add_argument("--model", default=router_train.BASE_MODEL)
    t.add_argument("--iters", type=int, default=600)
    a = ap.parse_args(rest)
    if a.op == "export":
        nodes = {n.id: n for n, meta in library.list_nodes() if not meta}
        print(router_train.export(a.out or router_train.data_dir(), a.teacher, nodes))
    else:
        print(router_train.train_cmd(a.data or router_train.data_dir(), a.model, a.iters))


def _clean(s):
    """Strip terminal control characters from text a node or the server produced (keeps newline and tab)."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "?", str(s))


def _show(obj):
    print(_clean(json.dumps(obj, indent=2)))


def _api(rest, cmd):
    """nodes / plan / run / pull / jobs: thin wrappers over the API. Nothing here applies a proposal."""
    from urllib.parse import quote
    from asmg import client
    ap = argparse.ArgumentParser(prog=f"asmg {cmd}")
    if cmd == "nodes":
        ap.add_argument("id", nargs="?")
    elif cmd in ("plan", "run"):
        ap.add_argument("message")
        if cmd == "run":
            ap.add_argument("--node")
    elif cmd == "pull":
        ap.add_argument("repo")
        ap.add_argument("--rev")
    else:
        ap.add_argument("id")
    a = ap.parse_args(rest)
    try:
        if cmd == "run":
            body = {"message": a.message, **({"node": a.node} if a.node else {})}
            for ev, data in client.stream("POST", "/v1/run", body):
                text = data.get("text")
                if isinstance(text, str):
                    print(f"--- {_clean(ev)}" + (f" [{_clean(data['node'])}]" if isinstance(data.get("node"), str) else ""))
                    print(_clean(text))
                else:
                    print(f"[{_clean(ev)}] {_clean(json.dumps(data))}")
            return
        if cmd == "nodes":
            st, out = client.call("GET", "/v1/nodes" + (f"/{quote(a.id, safe='')}" if a.id else ""))
        elif cmd == "plan":
            st, out = client.call("POST", "/v1/plan", {"message": a.message})
        elif cmd == "pull":
            st, out = client.call("POST", "/v1/pull", {"repo": a.repo, **({"revision": a.rev} if a.rev else {})})
        else:
            st, out = client.call("GET", f"/v1/jobs/{quote(a.id, safe='')}")
    except RuntimeError as e:
        raise SystemExit(f"asmg {cmd}: {_clean(e)}")
    if st >= 400:
        raise SystemExit(f"asmg {cmd}: HTTP {st}: {_clean(out.get('error', 'failed') if isinstance(out, dict) else 'failed')}")
    if cmd == "nodes" and not a.id and isinstance(out, list):
        for n in out:
            print(_clean(f"{n.get('id')}\t{n.get('version')}\t{'meta' if n.get('meta') else n.get('domain')}\t{n.get('model_ref')}"))
    else:
        _show(out)


def _mcp(rest):
    try:
        mcp = importlib.import_module("asmg.mcp")
    except ModuleNotFoundError as e:
        if e.name != "asmg.mcp":
            raise
        raise SystemExit("asmg mcp: not available (asmg/mcp.py missing)")
    _delegate(mcp.main, "asmg mcp", rest)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asmg")
    ap.add_argument("cmd", nargs="?", choices=["probe", "harvest", "lib", "router", "serve", "nodes", "plan", "run", "pull", "jobs", "mcp"],
                    help="omit to open the shell")
    a, rest = ap.parse_known_args(argv)
    if a.cmd is None:
        if rest:
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        try:
            _shell()
        except ImportError:
            print("shell not built yet")
    elif a.cmd == "probe":
        from asmg import probe
        _delegate(probe.main, "asmg probe", rest)
    elif a.cmd == "harvest":
        from asmg import harvest
        _delegate(harvest.main, "asmg harvest", rest)
    elif a.cmd == "router":
        _router(rest)
    elif a.cmd == "serve":
        from asmg import server
        _delegate(server.main, "asmg serve", rest)
    elif a.cmd == "mcp":
        _mcp(rest)
    elif a.cmd in ("nodes", "plan", "run", "pull", "jobs"):
        _api(rest, a.cmd)
    else:
        _lib(rest)


if __name__ == "__main__":
    main()
