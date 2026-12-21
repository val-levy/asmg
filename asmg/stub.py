"""Fake library and backend for the shell build (step 3). No network, no weights."""
import json
import re

from asmg.backend import Reply
from asmg.graph import ModelNode

GB = 10**9


def nodes() -> list[ModelNode]:
    mk = lambda i, dom, caps, gb, load: ModelNode(
        id=i, version="1", domain=dom, capabilities=caps, model_ref=f"stub/{i}",
        weights_bytes=int(gb * GB), kv_bytes_per_token=100_000, load_seconds=load)
    return [
        mk("py-refactor", "python", ["refactor python functions", "rename variables in python code"], 1.2, 2.0),
        mk("test-writer", "testing", ["write unit tests", "generate pytest test cases"], 1.0, 1.5),
        mk("sql-helper", "sql", ["write sql queries", "explain sql schema migrations"], 0.8, 1.0),
        mk("doc-writer", "docs", ["write docstrings", "summarize code in markdown documentation"], 0.6, 0.8),
    ]


CANNED = "I would add a note file.\n```file:NOTES.md\n# Notes\nproposed by {node}\n```\n"


class StubBackend:
    """Router calls (model 'teacher-stub') get a plan: one step per ' then ' clause, each sent to
    the first shortlisted node. Any other model is a node and returns canned text."""
    def complete(self, model, prompt, max_tokens=4000, temperature=0.0, reasoning=True):
        if model != "teacher-stub":
            return Reply(CANNED.format(node=model.removeprefix("stub/")))
        ids = re.findall(r"^- (\S+):", prompt, re.M)
        msg = re.search(r"MESSAGE: (.*)", prompt).group(1)
        parts = msg.split(" then ")
        steps = [{"id": f"s{i+1}", "node": ids[i % len(ids)] if ids else "", "depends_on": [f"s{i}"] if i else [],
                  "instruction": p, "confidence": 0.9, "reason": "stub"} for i, p in enumerate(parts)]
        return Reply(json.dumps({"steps": steps, "escalate": not ids}))
