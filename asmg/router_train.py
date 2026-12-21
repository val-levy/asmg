"""Step 5: router_log -> LoRA training data, the training command, and the local-router swap.
Nothing here trains or downloads anything; `asmg router train-cmd` only prints the command."""
import json
import shlex
from pathlib import Path

from asmg import home, library, router

BASE_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"  # ponytail: placeholder base; pick after evaluating sizes
ROUTER_ID = "router"
OVERRIDE_WEIGHT = 3  # /node override: strongest label


def data_dir():
    return home.asmg_home() / "router_train"


def _override_plan(message, node):
    return {"steps": [{"id": "s1", "node": node, "depends_on": [], "instruction": message,
                       "confidence": 1.0, "reason": "user /node override"}], "escalate": False}


def _example(prompt, plan):
    return json.dumps({"messages": [{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": json.dumps(plan)}]})


def export(out, teacher, nodes, valid_every=10) -> dict:
    """Write train.jsonl and valid.jsonl (mlx-lm chat format) and return counts.
    Weights, by duplication in train only (mlx_lm.lora is SFT, so there is no rejected/negative example;
    the router's wrong pick stays in router_log for a future DPO run):
      /node override: OVERRIDE_WEIGHT copies, 1 if the turn then errored; label = the chosen node.
      no override, outcome applied: 1 copy (weak positive). Other outcomes are failures with unclassified
      cause (SPEC 11.1): weight 0.
    Rows are filtered by teacher_model and PROMPT_VERSION. `nodes` is the CURRENT library snapshot
    (ponytail: capability text may have changed since the row was logged); rows naming missing nodes
    are skipped, as are overrides whose node was not in the shortlist (the plan would not validate)."""
    with library.connect() as c:
        try:
            rows = c.execute("SELECT id,message,shortlist,plan,override_node,outcome FROM router_log "
                             "WHERE teacher_model=? AND prompt_version=? ORDER BY id",
                             (teacher, router.PROMPT_VERSION)).fetchall()
        except Exception:  # no router_log table yet
            rows = []
    train, valid = [], []
    for i, (_, msg, short, plan, override, outcome) in enumerate(rows):
        ids = json.loads(short)
        if not all(x in nodes for x in ids):
            continue
        if override:
            if override not in ids:
                continue
            plan, w = _override_plan(msg, override), (1 if (outcome or "").startswith("error") else OVERRIDE_WEIGHT)
        else:
            plan, w = json.loads(plan), int(outcome == "applied")
        if not w:
            continue
        ex = _example(router._prompt(msg, [nodes[x] for x in ids]), plan)
        if i % valid_every == valid_every - 1:
            valid.append(ex)
        else:
            train += [ex] * w
    if not valid and train:  # mlx_lm.lora wants a valid file
        valid = [train[-1]]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(x + "\n" for x in train))
    (out / "valid.jsonl").write_text("".join(x + "\n" for x in valid))
    return {"rows": len(rows), "train": len(train), "valid": len(valid), "dir": str(out)}


def train_cmd(data, model=BASE_MODEL, iters=600) -> str:
    adapter = Path(data) / "adapter"  # staging; copy to library/router/<version>/adapter when registering
    return shlex.join(["python", "-m", "mlx_lm.lora", "--model", model, "--train", "--data", str(data),
                       "--fine-tune-type", "lora", "--iters", str(iters), "--batch-size", "4",
                       "--adapter-path", str(adapter)])


def local_router(backend=None):
    """Return a text->text function backed by the library node 'router', or None if it is absent.
    The model loads on first use and stays resident (the shell reserves its bytes). Callers
    (router.route) treat any exception as 'use the teacher'."""
    try:
        node, _ = library.get_node(ROUTER_ID)
    except Exception:
        return None
    state = {}

    def run(prompt):
        if not state:
            from asmg.mlx_backend import MLXBackend
            state["b"] = backend or MLXBackend()
            state["h"] = state["b"].load(node)
        return state["b"].generate(state["h"], prompt, max_tokens=800).text
    return run
