# Probe findings (2026-12-20)

Running log of what we decided and measured while building the Initial Probe (`asmg/probe.py`).
Raw data lives in `data/probe/probes.jsonl` (gitignored: it holds excerpts of probed repos).

## Decisions

- **Teacher model as the probe.** One LLM call per environment turns a census of the repo into capabilities. Every session is logged as a training example, to distill a student probe later. The first probe can't be distilled: there's no data yet, and one call per environment is too little volume to repay training.
- **Open vocabulary.** Capability names are free-form. A short hint list keeps names consistent; the taxonomy is not fixed.
- **Census, not parsing.** Language-agnostic: file tree spread evenly over the repo, directory counts, key files, a sample weighted by extension share, and git churn. Lockfiles, images and generated files are skipped. Symlinks and files over 1 MB are never read (untrusted repos).
- **Verification.** A capability is kept only if it cites at least one real file. This catches invented paths, not wrong reasoning.
- **Two scores per capability:** `weight` (how much of this work the repo generates) and `distillable` (how reliably a 1-3B model could do it: narrow, templated, checkable). Rank by weight x distillable.
- **Versioned.** `PROBE_VERSION` (manual) + `template_hash` (automatic) + `model` + `temperature` on every row. Bump the version when census or prompt logic changes; harvest re-probes a repo when its version or model differs.
- **Backend boundary.** All model calls go through `asmg/backend.py`. API key is the only value ever read from `.env` (allowlist).
- **Default teacher: `openai/gpt-oss-120b`** (was Haiku 5.5 until 2026-12-21: Anthropic outputs can't be used for training). Haiku-labeled rows are evaluation reference only. Training rows from different teachers must be kept separate (filter on `model` and `probe_version`).

## Versions

| v | change |
|---|---|
| 1 | first LLM prompt, first-300-files tree, sample spread evenly across extensions |
| 2 | proportional sampler, noise filter, whole-repo tree + directory summary, independent weights, evidence must be files that show the work |
| 3 | + git churn (file touches per directory over the last 200 commits; needs >= 10 commits) |
| 4 | + `distillable` score and reason |

## Measurements

Cost (OpenRouter, real): Sonnet 5.5 about $0.054/probe, Haiku 5.5 about $0.003/probe (17x cheaper). Haiku's hidden reasoning isn't turned off; the distill-cost experiment found reasoning roughly doubles Haiku cost with no accuracy gain, so turning it off for the probe may cut cost further (not tested).

**Temperature** (qare, Sonnet, 3 runs each): T=0 matched 91% of capabilities, mean weight change 0.02; T=0.7 matched 97%, change 0.05; top 3 identical in both. Temperature barely matters; use 0 for labels. T=0 is not fully deterministic.

**Weights vs the repo** (qare): the order matched file counts (154 Dart test files vs 191 lib; 49 pgTAP files vs 56 migrations). v2 under-weighted the worker/dashboard; churn (v3) raised it, but my first claim of a big gap was inflated by pooling three directories. Churn mostly fixed focus, not magnitude.

**Distillable (v4)** reorders usefully: UI implementation (weight 0.90, distillable 0.45) falls below templated test writing and boilerplate. Unvalidated: compare against real student accuracy per capability.

**Haiku 5.5 vs Sonnet 5.5** (10 repos both probed):

| | Sonnet | Haiku |
|---|---|---|
| capabilities/repo | 8.7 | 7.7 |
| mean weight | 0.44 | 0.44 |
| mean distillable | 0.59 | 0.53 |

91% of Haiku's capabilities match something in Sonnet's; 75% of Sonnet's appear in Haiku's (Haiku is coarser). Mean |weight diff| 0.09, |distillable diff| 0.10, top-3 by weight x distillable overlap 74% (gitu 33%, worst). Sonnet vs its own repeat runs was much tighter, so Haiku is a different labeler, not a copy. No ground truth says whose labels are better.

Pilot: 20 repos (one per language, MIT, 300-3000 stars, recently updated) probed with Haiku for $0.061 total, 0 failures, 0 invented-path drops.

**Haiku reasoning on vs off** (10 repos, logged v4 prompts resent; names fuzzy-matched at difflib >= 0.6, so absolute numbers are low and only the comparison means anything):

| | name match | top-3 overlap | cost | seconds |
|---|---|---|---|---|
| on, rerun vs logged row | 0.44 | 0.47 | $0.0030 | 12.2 |
| off vs logged row | 0.30 | 0.30 | $0.0025 | 7.1 |

**Correction:** the 0.44/0.30 above came from a crude `difflib` name matcher and understate agreement. The matcher is now an LLM judge (`asmg/probe_match.py`; the first version scrambled mappings when both lists used bare 0-based indices, so items are tagged A1/B1 and the judge answers with an object). Judge result, Haiku vs Sonnet on 9 repos: Haiku's capabilities found in Sonnet's 0.97, Sonnet's in Haiku's 0.82, mean weight error 0.08, distillable error 0.11, top-3 overlap 0.81. I read all ~60 pairs by eye: nearly all sensible, a couple loose (good_job "concurrency_code_review" -> "Sorbet-typed Ruby library code"). The reasoning on/off comparison above has not been redone with the judge.

Off saves about 18% and runs 1.7x faster but agrees less with the on-labels. Rerunning on vs on is already noisy, so a single label is a weak target. Decision: reasoning stays ON for training labels (the saving is under $0.001 per probe). `reasoning=False` stays available in `Backend.complete`.

## Student (Qwen2.5-1.5B, LoRA, Talapas)

Training: 2 epochs on the 411 train repos (split 411/49/44 train/valid/test), about 64 minutes. train_loss 0.947, eval_loss 0.961: no overfitting.

Eval: `eval_student.py` runs the real pipeline (one generation per directory chunk, then a merge over its own outputs) on test repos and scores against Haiku's merged label with the LLM judge. Haiku is the reference, so it has no score of its own. Both models below are 4-bit.

| | Distilled (10 repos) | Distilled (first 5) | Base, not distilled (5) | Haiku vs Sonnet (ref) |
|---|---|---|---|---|
| parseable label | 10/10 | 5/5 | 1/5 | n/a |
| student caps found in Haiku's | 0.81 | 0.73 | 0.10 | 0.97 |
| Haiku caps found in student's | 0.75 | 0.72 | 0.03 | 0.82 |
| weight error (lower is better) | 0.149 | 0.135 | 0.55 | 0.08 |
| top-3 | 0.70 | 0.67 | 0.00 | 0.81 |

Base scores probably count the four failed labels as zero (not checked); the parse rate is the reliable number. Raw outputs: `data/probe/student/eval_merged10.json`, `eval_base5.json`.

**What it shows:** distillation works. The base model can't follow the probe format; the tuned one always can, with about 0.75-0.8 name overlap with Haiku. **What it doesn't show:** that the student is good enough. Caveats:
- The base comparison is mostly format-following, a low bar. A fairer baseline gives the base few-shot examples or a stricter prompt.
- Gap to the reference remains, mainly weights (0.149 vs 0.08).
- 10 repos is small; per-repo scores range 0.43-1.00.
- The judge is an LLM and Haiku's labels aren't ground truth, so the ceiling is below 1.0 (Haiku agrees with Sonnet 0.82 on recall).
- Not confirmed that `merged-4bit` was built from the latest training run.
- Says nothing yet about the distilled-node vs API cost question.

**Would more training help?** Unknown. Train and eval loss are close, so the model isn't saturated, but 411 repos limits merge-example variety. Proposed test: a learning curve (25/50/100% of the data, scored on the 49 valid repos). Rising at 100% means more data; flat means a bigger base model or cleaner labels.

Running the eval: `PYTHONPATH=. .venv/bin/python experiments/probe_data/eval_student.py ...` (system python3 lacks `mlx_lm`; the script needs the repo root on the path). Full 44-repo run takes roughly 40-60 minutes (about 55 s per repo).

## Mistakes worth remembering

- A symlink in a cloned repo could have sent a local file to the API. Census now skips symlinks.
- GitHub search allows about 30 queries/minute; unthrottled loops hit 403.
- Error text was accepted as a repo name. Harvest now rejects anything not `owner/name`.
- An empty API reply (credit ran out) was logged as a training row. `probe()` now raises instead of logging an empty label.
- OpenRouter 402 = out of credit; failed probes log nothing, so a rerun picks them up.

## Open questions

- Are the weights and `distillable` scores any good? Read whole rows; later correlate `distillable` with student accuracy.
- Does Haiku-labeled data train as good a student as Sonnet-labeled? Needs a student run, not agreement metrics.
- Larger stratified repo list (several per language and domain, throttled GitHub search).
- Agentic probe (read-only tools, logged trajectories): deferred until the static version is measured.
