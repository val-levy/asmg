# ASMG

### Adaptive Specialized Model Graph

**A modular approach to building capable AI systems from small, specialized models.**

ASMG explores an alternative to monolithic AI systems: instead of relying on a single large model to handle every task, it distributes intelligence across a dynamically assembled graph of specialized models.

Each model is designed around a specific capability. An orchestration layer determines how tasks should be decomposed, which specialists should handle them, and when each model should be loaded into memory.

The objective is to make complex AI workflows practical on resource-constrained hardware without sacrificing the ability to handle sophisticated tasks.

## The Idea

Traditional AI agents often rely on large general-purpose models that remain responsible for a wide range of operations.

ASMG takes a different approach.

Rather than maintaining a fixed collection of agents, ASMG aims to construct a model graph around the requirements of the environment it operates in.

- **Specialized models:** Small models trained or distilled for specific capabilities.
- **Dynamic orchestration:** Tasks are decomposed and routed to the most suitable specialists.
- **On-demand inference:** Models are loaded into memory when needed and unloaded after execution.
- **Shared context:** A retrieval system provides specialists with the information relevant to their tasks.
- **Adaptive architecture:** The model graph evolves as new requirements and capabilities emerge.

## Models

### Probe Student
- Qwen3-1.7b (LoRA adapter): [https://huggingface.co/vlevy26/asmg-probe-qwen3-1.7b](https://huggingface.co/vlevy26/asmg-probe-qwen3-1.7b)
- Qwen3-0.6b (LoRA adapter): [https://huggingface.co/vlevy26/asmg-probe-qwen3-0.6b](https://huggingface.co/vlevy26/asmg-probe-qwen3-0.6b)

## How It Works

```text
        Environment
             │
             ▼
      Capability Probe
             │
             ▼
      Model Generation
             │
             ▼
       Model Graph
             │
             ▼
       Orchestrator
             │
       ┌─────┼─────┐
       ▼     ▼     ▼
     Node  Node  Node
       │     │     │
       └─────┼─────┘
             │
             ▼
       Task Results
             │
             ▼
      Iterative Probe
             │
             ▼
      Graph Evolution
```

1. **Analyze:** Inspect the environment and identify the capabilities required.
2. **Construct:** Select existing specialists or generate new ones for missing capabilities.
3. **Orchestrate:** Break complex tasks into smaller operations and assign them to suitable models.
4. **Execute:** Load specialists on demand, provide relevant context, and execute their tasks.
5. **Adapt:** Evaluate performance and environmental changes to determine whether the model graph should evolve.

## Adaptive Model Graphs

The model graph is not intended to be static.

As the system encounters new requirements, it can identify capability gaps and evaluate changes to its existing specialists.

Potential graph operations include:

- Creating new specialized models.
- Adapting existing models through fine-tuning or distillation.
- Merging overlapping specialists.
- Retiring unnecessary models.

Over time, the goal is for the system to develop an increasingly efficient collection of models tailored to its operating environment.

## Built Around Resource Constraints

ASMG is designed with local execution and limited hardware in mind.

Rather than keeping every specialist loaded simultaneously, the runtime manages model lifecycles dynamically.

This allows available memory to be allocated to the models actively participating in a task.

The broader architecture also explores lightweight repository indexing, shared retrieval, and specialized context delivery to reduce unnecessary computation.

## Development

ASMG is currently in the architecture and development stage.

The initial focus is establishing the core infrastructure:

- [ ] Model node interfaces and metadata.
- [ ] Static model graph execution.
- [ ] Model loading and unloading.
- [ ] Task decomposition and specialist selection.
- [ ] Environment probing and capability discovery.
- [ ] Shared retrieval infrastructure.
- [ ] Model distillation and training pipeline.
- [ ] Iterative graph optimization.

The implementation is intended to remain modular, with independent components for orchestration, inference, retrieval, and training.

## Long-Term Goal

Build an AI system that can understand its environment, determine which capabilities it needs, assemble the appropriate specialized models, and continuously optimize its architecture.

Instead of making one model increasingly capable of doing everything, ASMG explores how many smaller, specialized models can work together to accomplish the same complex objectives.

**Intelligence as a graph, not a monolith.**

## Repo layout

```text
asmg/                 the package: graph, backend (inference boundary), probe, harvest
tests/                python3 -m unittest discover -s tests -t .
experiments/          one folder per experiment (distill_cost, probe_pilot)
docs/                 SPEC.md, PROBE_FINDINGS.md (measurements and decisions)
~/.asmg/              runtime data outside the repo (probe logs, library, db)
```

Install (Python 3.12+): `pip install -e .` (add `'.[mlx]'` on a Mac for local inference). This gives the `asmg` command; `asmg probe` and `asmg harvest` match the `python3 -m` forms below. State lives in `~/.asmg` (override with `ASMG_HOME`).

Probe a repo (key is read from `OPENROUTER_API_KEY`, else `api_key_env` / `api_key` in `~/.asmg/config.toml`, else a repo `.env` for dev):

```bash
python3 -m asmg.probe <repo> --dry-run     # size of the prompt, sends nothing
python3 -m asmg.probe <repo>               # probe + log the session
python3 -m asmg.harvest experiments/probe_pilot/repos.txt --max-cost 0.5
```
