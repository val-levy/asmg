# Node library and `asmg` shell: design draft

Status: draft for Val's review. No code yet. Items marked **VAL** are novel design and are yours to decide; options are listed, not chosen.

## 1. Goal

`asmg` opens a chat terminal (Claude Code style). Behind it: probe -> library of distilled nodes -> graph -> router picks a node -> node is loaded -> proposes work -> harness applies it -> node stays warm or is evicted. Fast, local, within a memory budget.

## 2. Home directory

`~/.asmg/` (override: `ASMG_HOME`). Never inside a probed repo.

```
~/.asmg/
  config.toml            # model backend, memory budget, API key source (env var name)
  library/
    <node-id>/<version>/
      node.json          # ModelNode fields (SPEC 6.2) + flags (meta: true for the probe student)
      adapter/ or model_ref   # LoRA adapter files, or a Hugging Face ref downloaded on first use
      eval/              # held-out tasks + last scores
      provenance.json    # teacher, probe_version, template_hash, training-row pointers
  asmg.db                # SQLite: capability matches (below), router decision log
  logs/<repo-key>/       # probe logs per repo (excerpts of probed repos live here, not in the repo)
```

Weights are never bundled with the package.

## 3. Capability match table

Beside the graph, not graph vertices (SPEC 13: environment vs model graph stay separate).

```
capability_match(
  cap_key      TEXT,      -- normalized capability name (lowercase, collapsed whitespace)
  node_id      TEXT,
  node_version TEXT,
  judge_model  TEXT,
  matched_at   REAL,
  source       TEXT,      -- repo it was first seen in
  PRIMARY KEY (cap_key, node_id)
)
```

Lookup: normalized name hit -> use it. Miss -> `probe_match.match` judge against library node descriptions -> write the row. Removing a node deletes its rows (same cascade as edges in `popASMG`). Changing the judge invalidates rows with the old `judge_model`.

**Partial coverage (decided).** The judge must return a grade (full / partial / none), not just a match. On partial, the user is prompted: use that node as-is, or retrain it. The answer is stored with the match row so it isn't asked again for the same capability. Retraining is chosen by the user, never automatic. Until a training pipeline exists, "retrain" queues a request in `asmg.db` and the shell uses the node meanwhile.

## 4. Probe with a library

1. Probe produces capabilities (unchanged).
2. Each capability: match table -> judge on miss.
3. Output: covered (node found), missing (no match), partial (if the VAL decision above adds it).
4. Missing capabilities become build candidates, ranked by weight x distillable (existing).

The probe student is the first library entry (`meta: true`). The router never selects meta-nodes.

## 5. Shell

Look and feel only borrowed from Anvyl (`~/anvyl`: `theme.py` palette, layout, ASCII markers, welcome screen). No Anvyl code or behavior is reused. Libraries: `rich`, `prompt_toolkit`. No `keyring`.

Turn loop:

```
message -> router (picks node, or /node override) -> load node (or reuse warm)
        -> node proposes (text/diff) -> harness shows it, asks permission
        -> harness applies edits / runs commands -> status line updates
```

Slash commands (first set): `/node` (typing it shows the list of all nodes, filtered as you type; picking one sets the node for that one instruction only, then the router resumes), `/nodes` (library + load state), `/probe`, `/lib`, `/model`, `/help`, `/quit`.

Status line shows: active node, loaded nodes + memory used/budget, router decision.

Harness owns tools (read/edit files, run commands) behind permission prompts. Nodes only propose, so no tool-calling training is needed in nodes. The probed/working repo is untrusted input: same hardening rules as the probe (no following symlinks out, no repo-controlled config executed).

Stub library for the first shell build: a few fake nodes with canned metadata and a fake backend, so pick -> load -> run -> evict is testable end to end. Real library replaces it later.

## 6. Router

Small local model, distilled from a teacher. Order:

1. **Teacher stand-in.** An API model gets node metadata only (no weights) and the user message, returns a node id (or "escalate") plus a short reason. Every decision is logged to `asmg.db` as a training row (input: message + library snapshot; output: decision), tagged with teacher model and version, like probe rows.
2. **`/node` override** works at all times and applies to a single instruction. Overrides are logged too, as ground-truth labels (the user said which node was right).
3. **Distilled local router** trained on those rows replaces the teacher.

Note: the router stays resident, so its size counts against the memory budget.

**Task decomposition (decided).** Multi-node plans from the start. A message can need several nodes (say three): the router produces the whole plan as a dependency graph up front (SPEC 7.2), then steps run one at a time because of the memory budget. Independent steps could run in either order, so ordering them to reuse warm nodes is a scheduling choice.

**Router interface (decided, Val delegated; revisit with real data).**
- Input: the message plus a shortlist of the top-k library nodes, found by retrieval over node capability text (the match table helps), not the whole library. Prompt size stays constant as the library grows, which a small local router needs.
- Output: a plan as JSON, `steps: [{id, node, depends_on, instruction, confidence, reason}]`, plus `escalate: bool`.
- Escalation: a step escalates to the teacher when its confidence is under a threshold or no shortlisted node fits. The threshold starts conservative and is calibrated on logged decisions once there is data.

**Training labels (decided).** A `/node` override is the strongest label: a preference pair (chosen node good, router's pick bad). Later failures are weaker and noisier, because a failure can come from context or decomposition and not the node (SPEC 11.1); weight them down until the cause is classified. An accepted plan with no override is a weak positive.

**Plan scheduling (decided).** Steps run in dependency order. Among steps that are ready, prefer one whose node is already loaded, then group steps on the same node, then pick the cheaper `load_seconds`.

## 7. Memory and load policy

Nodes stay loaded while the budget allows; least recently used is evicted first. Budget estimate must include weights + KV cache + overhead (SPEC 9.4), using `ModelNode.weights_bytes`, `kv_bytes_per_token`, `load_seconds`.

**Eviction (decided, Val delegated).** Plain LRU is replaced by two rules.
1. **Plan-aware.** The plan already says which nodes the remaining steps need, so never evict those unless forced. Within one plan this is exact (Belady's optimal policy, which needs knowledge of the future, is possible because the plan is the future).
2. **Cost-aware across messages.** For nodes no remaining step needs, evict the one with the lowest `reuse_probability x load_seconds / bytes` (GreedyDual-Size style). `reuse_probability` comes from usage frequency and recency in `NodeStats`. This is a heuristic, since future messages aren't known, so it can be tuned later.
- The router is pinned, and its bytes are subtracted from the budget up front.
- Meta-nodes such as the probe student are not loaded at chat time, so they need no pinning.
- Preloading the next node in the background is skipped at first (extra memory pressure for little gain); revisit once load times are measured.

Local inference runtime (decided): MLX, macOS only for now, behind the existing `Backend` interface (today only OpenRouter exists). Keeping the boundary means other runtimes can be added later.

**Local inference (built).** `asmg/mlx_backend.py`: `MLXBackend` with `load(node, adapter_path=None) -> Handle`, `generate(handle, prompt, max_tokens, temperature) -> Reply` (cost 0.0, seconds measured, chat template applied when the tokenizer has one), and `unload(handle)` (drops refs, `gc.collect()`, `mx.clear_cache()`). `Backend.complete` is untouched; load/unload live only on `MLXBackend`, so the scheduler calls them on the local backend. The adapter defaults to `library/<id>/<version>/adapter/` when that folder exists. `Handle` carries `weights_bytes` (active-memory delta across load), `load_seconds` and `tokens_per_second` (from the last generate); `measured(handle)` returns them as a dict for `ModelNode`. `mlx` and `mlx_lm` are imported inside methods, so the package imports without them.

**Router training (built, step 5).** `asmg/router_train.py`. `asmg router export --teacher <model>` writes `train.jsonl`/`valid.jsonl` (mlx-lm chat format) to `~/.asmg/router_train/` from `router_log`, filtered by `teacher_model` and `prompt_version` (`router.PROMPT_VERSION`, bump it when the router prompt or plan schema changes). mlx_lm.lora is SFT-only, so there is no rejected example: labels are weighted by duplication in train only (`/node` override x3, x1 if the turn errored; applied plan with no override x1; every other outcome 0), and the router's wrong pick stays in the log for a later DPO run. Overrides whose node was not in the shortlist are skipped. `asmg router train-cmd` prints the `python -m mlx_lm.lora ...` command and runs nothing. `router.route(..., local=fn)` tries the local router first (no override only), and falls back to the teacher on any exception, bad plan or low confidence; local plans log as `local:router`, so export never trains on them. `router_train.local_router()` returns that function when a library node `router` exists (register it with `meta: true` so the shell never routes to it).

**Still manual after step 5.** (1) Collect enough teacher rows, then run `asmg router export` and the printed training command yourself. (2) Evaluate the adapter against the teacher on held-out rows (plan agreement, escalation rate) before trusting it; no eval script exists. (3) Register the result: copy the adapter to `library/router/<version>/adapter/`, add a `router` node (meta true, `model_ref` = base model, measured size) with `asmg lib add`, and set the router's resident bytes from it (currently a fixed 1 GB in `Shell`). (4) Tune the confidence threshold and base model (`BASE_MODEL` is a placeholder).

## 8. Packaging

Single entry point `asmg`. Phase 1: local editable install (`pip install -e .`). PyPI and Homebrew only after it all works. The CLI stays a thin layer over library functions so a Rust runtime port can replace internals.

Subcommands (besides opening the shell): `asmg probe`, `asmg harvest`, `asmg lib list|show|match|add|remove`.

## 9. Build order

1. Package skeleton and entry point; move paths from `ROOT/data` to `ASMG_HOME`; API key from env/config instead of repo `.env`.
2. Library format + match table + `asmg lib` commands (probe student registered as first entry).
3. Shell with stub library and teacher-stand-in router.
4. Replace the stub with the real library; add local inference backend.
5. Train and swap in the distilled router.

## 10. Open items

None blocking. To revisit with data: router confidence threshold, label weights, `reuse_probability` estimate, background preloading.
