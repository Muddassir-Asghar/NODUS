# Nodus

**Architecture-aware multi-agent system for repository-level Python refactoring.**

> 🚧 **Work in progress.** Nodus is under active development. The core pipeline (code graphs → GNN smell detection → context compression → AI refactoring with verification) works end to end. The multi-agent debate layer and the hosted SaaS version are still on the roadmap below.

AI coding assistants write code fast, but they also add bloat, tight coupling and "God classes". Nodus finds these design problems across a whole repository and fixes them, without sending the entire codebase to a language model.

## How it works

```mermaid
flowchart LR
    A[Python repository] --> B[Code Property Graph<br/>AST · CFG · data flow · calls]
    B --> C[NodusGNN<br/>GATv2 smell detector]
    C --> D[Context compression<br/>k-hop subgraph around the smell]
    D --> E[Refactoring agent<br/>Qwen2.5-Coder, local]
    E --> F[Verification<br/>compile + behaviour check, repair loop]
    F --> G[Dashboard / patch]
```

1. **Parse** each Python file into a Code Property Graph (syntax, control flow, data flow and call edges).
2. **Detect** code smells at the function and class level with a graph neural network (`NodusGNN`, 3-layer GATv2), compared against simple baselines.
3. **Compress** the context: keep only the part of the graph around each smell, so prompts are about 81% smaller than the full graph.
4. **Refactor** with a locally served `qwen2.5-coder:7b` model, scoped to one function or class at a time.
5. **Verify** every patch (compiles, behaviour unchanged) and retry up to a fixed limit before anything is written.

## Features

- Upload a `.py` file or a `.zip`, or connect a public GitHub repository
- Health score (0–100, grade A–F) and problems grouped by type and seriousness
- Highlighted code view with plain-language explanations and "Fix with AI"
- Interactive graphs: import cycles, call graph, class hierarchy
- Side-by-side compare of original and refactored code, printable report
- Runs on a single 8 GB GPU; GNN inference can run on CPU

## Tech stack

Python · PyTorch · PyTorch Geometric · Joern · FastAPI · Ollama (Qwen2.5-Coder) · Cytoscape.js · pytest

## Quick start

Full setup is in [`README_RUN.md`](README_RUN.md).

```bash
./setup.sh                 # venv, pinned requirements, Joern
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
python -m pytest -q        # test suite (CPU only)
./run_nodus                # dashboard at http://localhost:8000
```

## Roadmap

- [x] Code Property Graph pipeline and labelled training corpus
- [x] NodusGNN smell detector with baselines and repository hold-out evaluation
- [x] Context compression and verified, entity-scoped refactoring
- [x] Dashboard for non-technical users
- [ ] Multi-agent debate (Architect · Programmer · Validator)
- [ ] Docker sandbox and automatic GitHub pull requests
- [ ] Hosted multi-user SaaS
- [ ] Evaluation on RefactorBench, SWE-bench and BugsInPy

## Team

- **Muddassir Asghar** — ML / data science lead: repository mining, auto-labelling pipeline, CPG extraction, feature embedding, GNN training and evaluation
- **Haider Farooq** — engineering / systems lead: compression engine, FastAPI backend, LLM integration, web studio

Final year project, FAST-NUCES Islamabad. Supervised by Ms. Mahnoor Tariq.
