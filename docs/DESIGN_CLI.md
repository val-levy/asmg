# ASMG as a local orchestrator with an API

Status: draft for Val's review. Supersedes the "chat shell is the entry point" idea in DESIGN_SHELL.md; everything else there (library layout, match table, router, scheduler, eviction) stays. Items marked **VAL** are yours; a recommendation is given, nothing is locked in.

## 1. Idea

ASMG is one local process, the **orchestrator**. It owns all state and does all the work:
probe a repo, match capabilities to nodes, pull nodes from Hugging Face, load/evict them within the memory budget, route a request to nodes, run them. It exposes this as an API on the local machine.

Everything else is a **client** of that API and holds no logic of its own: `asmg <command>`, the TUI (`asmg tui`), Claude Code or Codex (via a shim), scripts. The chat is just one client.

```
 asmg probe|lib|pull|run|...   asmg tui   Claude Code / Codex (shim)   scripts
              \                   |                 |                   /
               ------------- local API (Unix socket, HTTP + JSON) -----------
                                         |
                      orchestrator: library, graph, router, scheduler, hub
                                         |
                            Backend interface (exists)
              MLX    llama.cpp server    Ollama    OpenRouter (escalation)
```

## 2. Process model

- `asmg serve` starts the orchestrator (`start|stop|status|restart`). One per user, state in `~/.asmg`.
- Loaded nodes live in this process, so the memory budget and eviction policy have one owner.
- **Autostart (decided).** Any client command starts the server if it isn't running, and it exits after an idle timeout (default 15 min, `ASMG_IDLE` seconds to change). `asmg serve` still starts/stops it explicitly.
- Rust port later replaces the server behind the same API; clients don't change.

## 3. API (v1, JSON over HTTP, streaming via server-sent events)

| Endpoint | Does |
|---|---|
| `GET /v1/status` | loaded nodes, memory used/budget, backend, library lock |
| `GET /v1/nodes`, `GET /v1/nodes/{id}` | library contents and metadata |
| `POST /v1/nodes/{id}/load`, `/unload` | explicit memory control |
| `POST /v1/pull` `{repo|stdlib, revision}` | pull from Hugging Face (pinned), returns commit |
| `POST /v1/push` `{node, repo}` | upload a node (private by default) |
| `POST /v1/probe` `{path}` | probe a repo: capabilities, covered / partial / missing. Streams progress |
| `POST /v1/plan` `{message}` | router output only: steps, nodes, confidence, escalate |
| `POST /v1/run` `{message, node?}` | plan then execute; streams each step's proposal. `node` = override |
| `GET /v1/jobs/{id}` | long jobs (probe, pull) |
| `POST /v1/chat/completions` | OpenAI-compatible shim: `model` = a node id, or `asmg` for auto-routing |

Nodes only **propose** (text/diffs). The **client** shows them, asks permission and applies edits or runs commands (DESIGN_SHELL §5 rule kept): the server never touches the user's working tree.

## 4. Transport and safety

- Default: a Unix socket at `~/.asmg/asmg.sock`, mode 0600. No network port.
- **TCP (decided: not in v1).** Socket only. The MCP shim is a stdio process that talks to the socket, so Claude Code needs no port. If a tool ever needs one: loopback only, with a bearer token.
- Requests naming a path (probe) are restricted to what the client sends; the probed repo stays untrusted (existing probe hardening).
- Server framework: stdlib (`http.server`, threading) first; swap only if it can't stream well.

## 5. Command tree (all thin clients)

```
asmg serve [start|stop|status|restart]
asmg probe <repo>                      asmg run "<message>" [--node ID]
asmg lib   list|show|match|add|remove  asmg plan "<message>"
asmg pull  <node-repo> [--rev]         asmg push <node> --repo R [--public]
asmg stdlib pull|build                 asmg nodes [load|unload ID]
asmg backend list|set|test             asmg config [get|set]
asmg tui                               asmg mcp        (stdio MCP shim over the API; for Claude Code / Codex)
asmg doctor                            asmg init       (create ~/.asmg, pull probe student + stdlib)
```

## 6. Backends

All inference goes through `Backend`. New: `OllamaBackend` and `LlamaCppBackend` (both HTTP to a local server; the OpenAI-style `/v1/chat/completions` works for both), alongside the existing MLX and OpenRouter. Adapter delivery differs per engine: MLX adapter folder, GGUF LoRA for llama.cpp/Ollama. The canonical node artifact is the PEFT adapter, converted at pull time for the active backend (hub.py does MLX today; GGUF is a later converter).

## 7. Build order

1. Orchestrator core in-process (library, hub, probe, plan, run) behind plain functions: mostly exists.
2. `asmg serve` + the API above over a Unix socket, with `status`, `nodes`, `pull`, `probe`.
3. Make `asmg <command>` clients of the API (with in-process fallback).
4. `plan` / `run` with streaming, router and scheduler wired in.
5. Backends: Ollama, llama.cpp.
6. `asmg tui` as a client.
7. Shims: `asmg mcp` first (decided), then the OpenAI-compatible endpoint.

## 8. Open items

- Decided by Val: autostart, no TCP in v1, MCP shim first.
- Coordinate with the session that owns `cli.py`, `shell.py`, `router.py`, `scheduler.py`: `shell.py` becomes the TUI client, `cli.py` gets the new command tree.
