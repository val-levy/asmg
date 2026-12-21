"""Static HTML browser for the chunked probe log: one section per repo, merged label on top, chunk labels folded below.

    python3 experiments/probe_data/view.py   # -> data/probe/view.html (gitignored; has file paths from probed repos)
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "data" / "probe" / "chunks.jsonl", ROOT / "data" / "probe" / "view.html"
e = html.escape


def caps_table(caps):
    if not caps:
        return "<p class=dim>(no capabilities)</p>"
    rows = "".join(
        f"<tr><td><b>{e(c['name'])}</b><div class=dim>{e(c['distill_reason'])}</div>"
        f"<div class=paths>{e(', '.join(c['paths']))}</div></td>"
        f"<td class=n>{c['weight']:.2f}</td><td class=n>{(c['distillable'] if c['distillable'] is not None else 0):.2f}</td>"
        f"<td class=why>{e(c['evidence'][0] if c['evidence'] else '')}</td></tr>" for c in caps)
    return f"<table><tr><th>capability</th><th>weight</th><th>distill</th><th>rationale</th></tr>{rows}</table>"


def main():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    repos = {}
    for r in rows:
        repos.setdefault(r["source"], []).append(r)
    done = {s: rs for s, rs in repos.items() if any(r["kind"] == "merge" for r in rs)}
    body = []
    for s, rs in sorted(done.items()):
        merge = next(r for r in rs if r["kind"] == "merge")
        chunks = [r for r in rs if r["kind"] == "chunk"]
        cost = sum(r["cost"] for r in rs)
        inner = "".join(f"<details class=chunk><summary>{e(c['chunk'])} <span class=dim>{e(c['share'])} · {len(c['kept'])} caps</span>"
                        f"</summary>{caps_table(c['kept'])}</details>" for c in chunks)
        body.append(f"<section><h2><a href='https://github.com/{e(s)}'>{e(s)}</a> <span class=dim>{len(chunks)} chunks · "
                    f"${cost:.4f}</span></h2>{caps_table(merge['kept'])}<details><summary>chunk labels</summary>{inner}</details></section>")
    OUT.write_text(f"""<!doctype html><meta charset=utf-8><title>Probe labels</title><style>
body{{font:14px/1.45 system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1d1d1f}}
h1{{margin-bottom:.2rem}} section{{border-top:1px solid #ddd;padding:1rem 0}} h2{{font-size:1.1rem;margin:0 0 .5rem}}
a{{color:#0a58ca;text-decoration:none}} .dim{{color:#777;font-weight:400;font-size:.85em}} .paths{{color:#999;font-size:.8em;font-family:ui-monospace,monospace}}
table{{border-collapse:collapse;width:100%;margin:.4rem 0}} th,td{{text-align:left;vertical-align:top;padding:.35rem .5rem;border-bottom:1px solid #eee}}
th{{font-size:.75rem;text-transform:uppercase;color:#777}} td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
td.why{{color:#444;font-size:.9em;width:38%}} details.chunk{{margin:.3rem 0 .3rem 1rem}} summary{{cursor:pointer}}
input{{width:100%;padding:.5rem;font-size:1rem;margin:.8rem 0}}</style>
<h1>Probe labels</h1><p class=dim>{len(done)} repos · {sum(len(r) for r in done.values())} rows · Haiku 5.5 · chunk probe v1</p>
<input id=q placeholder="filter repos or capabilities…" oninput="for(const s of document.querySelectorAll('section'))s.hidden=!s.textContent.toLowerCase().includes(this.value.toLowerCase())">
{''.join(body)}""")
    print(f"{len(done)} repos -> {OUT}")


if __name__ == "__main__":
    main()
