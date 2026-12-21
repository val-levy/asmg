"""OpenAI-compatible surface (DESIGN_CLI section 3): GET /v1/models, POST /v1/chat/completions.

model "asmg" auto-routes; a node id forces that node. Built on api_run.run_events. Nodes only PROPOSE text: the reply
is plain assistant content, there are no tool calls and nothing is written anywhere.
"""
import itertools
import math
import secrets
import sys
import time
import traceback

from asmg.api_run import MAX_MESSAGE, _nodes, run_events
from asmg.server import HTTPError, route

MAX_MESSAGES = 100
MAX_TOTAL = 200000   # chars across all messages
ROLES = {"system", "developer", "user", "assistant"}
NO_TOOLS = ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls")
ESCALATED = "asmg: no local node covers this request."   # ponytail: an escalate plan has no text; say so rather than invent an answer


def _err(code, msg):
    kind = "invalid_request_error" if code < 500 and code != 429 else "server_error"
    return code, {"error": {"message": msg, "type": kind, "param": None, "code": None}}


def _num(v, name, lo, hi, integer):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)):
        raise HTTPError(400, f"{name} must be a number")
    if isinstance(v, float) and not math.isfinite(v) or not lo <= v <= hi:   # ints compare exactly: no OverflowError on 10**400
        raise HTTPError(400, f"{name} must be between {lo} and {hi}")
    return v


def _parse(body):
    """Validate the request; returns (model, stream, instruction)."""
    for k in NO_TOOLS:
        if body.get(k) is not None:
            raise HTTPError(400, f"{k} is not supported: asmg nodes only propose text")
    model = body.get("model")
    if not isinstance(model, str) or not 0 < len(model) <= 200:
        raise HTTPError(400, "model must be a string")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not 0 < len(msgs) <= MAX_MESSAGES:
        raise HTTPError(400, f"messages must be a list of 1-{MAX_MESSAGES} items")
    total, last_user = 0, None
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise HTTPError(400, "each message needs a role of system, developer, user or assistant")
        if m.get("tool_calls") is not None or m.get("function_call") is not None:
            raise HTTPError(400, "tool calls are not supported")
        c = m.get("content")
        if not isinstance(c, str) or len(c) > MAX_MESSAGE:
            raise HTTPError(400, f"message content must be a string of at most {MAX_MESSAGE} characters")
        total += len(c)
        if m["role"] == "user":
            last_user = c
    if total > MAX_TOTAL:
        raise HTTPError(400, f"messages over {MAX_TOTAL} characters in total")
    if last_user is None:
        raise HTTPError(400, "messages need at least one user message")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise HTTPError(400, "stream must be true or false")
    # Validated for client compatibility; the run uses its own per-step cap and sampling.
    _num(body.get("temperature"), "temperature", 0, 2, False)
    _num(body.get("max_tokens"), "max_tokens", 1, 32768, True)
    _num(body.get("max_completion_tokens"), "max_completion_tokens", 1, 32768, True)
    if _num(body.get("n"), "n", 1, 1, True) not in (None, 1):
        raise HTTPError(400, "n must be 1")
    return model, stream, last_user


def _chunk(cid, created, model, delta, finish=None):
    return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@route("GET", r"/v1/models")
def _models(ctx):
    ids = ["asmg"] + sorted(_nodes())
    return 200, {"object": "list", "data": [{"id": i, "object": "model", "created": 0, "owned_by": "asmg"} for i in ids]}


@route("POST", r"/v1/chat/completions")
def _chat(ctx):
    gen = None
    try:
        model, stream, text = _parse(ctx.json())
        gen = run_events(text, None if model == "asmg" else model)
        first = next(gen)   # 400/404/429/503 surface here, before any SSE header
        cid, created = "chatcmpl-" + secrets.token_hex(12), int(time.time())
        if stream:
            emit = ctx.sse_data()
            emit(_chunk(cid, created, model, {"role": "assistant", "content": ""}))
            n = 0
            for ev, data in itertools.chain([first], gen):   # lazy: each step reaches the client as it finishes
                if ev == "step_output":
                    emit(_chunk(cid, created, model, {"content": ("\n\n" if n else "") + data["text"]}))
                    n += 1
                elif ev == "error":
                    emit({"error": {"message": data["message"], "type": "server_error", "param": None, "code": None}})
                    emit("[DONE]")
                    return None
                elif ev == "done" and not n:
                    emit(_chunk(cid, created, model, {"content": ESCALATED}))
            emit(_chunk(cid, created, model, {}, "stop"))
            emit("[DONE]")
            return None
        outs = []
        for ev, data in itertools.chain([first], gen):
            if ev == "step_output":
                outs.append(data["text"])
            elif ev == "error":
                return _err(500, data["message"])
        return 200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": "\n\n".join(outs) or ESCALATED},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    except HTTPError as e:
        if ctx.h.started:
            raise   # mid-stream: the handler can only close
        return _err(e.code, e.msg)
    except Exception:
        traceback.print_exc(file=sys.stderr)   # details stay in the server log
        if ctx.h.started:
            raise
        return _err(500, "internal error")
    finally:
        if gen is not None:
            gen.close()   # releases the run lock even when the client disconnected
