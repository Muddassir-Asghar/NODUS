# Nodus — Complete Project Context & Engineering Handoff

> **Purpose of this document:** This file is the authoritative onboarding and state-of-the-project brief for developers and AI coding assistants working on **Nodus**. It reflects the **verified state of the codebase after the post-Mid-Eval engineering overhaul (2026-11-20)**; Phase-4 / Mid-Eval results are kept as a historical record in §6 and §8, reconciled directly against repository code, model checkpoints, dataset manifests, and `eval.md`.

---

## 1. Project Identity & Academic Context

- **Project Title:** Architecture-Aware Multi-Agent System for Repository-Level Refactoring  
  *(Intentionally framed as "Repository-Level" rather than "Large-Scale" to avoid defense expectations of multi-million-LOC single-shot enterprise benchmarks beyond an 8 GB VRAM student compute budget.)*
- **Short Title / Project Key:** **Nodus** *(Latin for "knot/tangle" — untangling spaghetti code and referencing "Nodes" in Code Property Graphs and Graph Neural Networks).*
- **Institution & Program:** BS Data Science / AI Final Year Project (FYP-1 Complete), FAST-NUCES, Islamabad Campus (Session 2023–2027). Classified as **R&D** and a **Complex Computing Problem (CCP)** (WP1 depth of knowledge, WP2 conflicting constraints between structural context depth vs. 8 GB VRAM, WP3 deep graph-structural analysis).
- **Supervisor:** Ms. Mahnoor Tariq
- **Team Members (2 Members — 50% / 50% Split):**
  - **Muddassir Asghar (`23I-2577`) — ML / Data Science Lead:** Repository mining, Auto-Oracle labeling pipeline, Joern CPG extraction, 152-dim feature embedding, and NodusGNN 50-epoch training & evaluation.
  - **Haider Farooq (`23I-2542`) — Engineering / Systems Lead:** Context Compression Engine, FastAPI backend, local Ollama (`qwen2.5-coder:7b`) integration, interactive Cytoscape.js web studio, and planned multi-agent / Dockerized SaaS orchestration.
- **UN Sustainable Development Goals (SDGs):**
  - **Primary:** Goal 9 — Industry, Innovation & Infrastructure.
  - **Secondary:** Goal 8 — Decent Work & Economic Growth; Goal 12 — Responsible Consumption & Production (token & compute efficiency).
- **Target Stakeholders:** Software Developers/Maintainers, Software Architects/Tech Leads, Researchers, and the FYP Supervisor & Evaluation Committee.

---

## 2. Problem Statement & Why Nodus Exists

Modern generative AI coding assistants (GitHub Copilot, Cursor, ChatGPT) accelerate code generation but create an escalating **"AI Quality Tax"** (*Volume-Quality Inverse Law*): generated code often introduces bloat, tight coupling, God Classes, and architectural decay. Maintaining poor software architecture consumes an estimated **20%–40%** of enterprise IT budgets.

### Why Existing Tools Fall Short
1. **Flat Text (RAG/grep) vs. Mathematical Graphs:** Standard LLMs and retrieval agents (`RepoCoder`, `AutoCodeRover`) treat source files as flat text or local AST snippets, missing cross-node control/dependency topology and yielding ~40% success on compound refactoring tasks (`SWE-Refactor` / `RefactorBench`). Nodus parses Python into **Code Property Graphs (CPGs)** (AST, CFG, CDG, DDG/REACHING_DEF, CALL, ARGUMENT, REF, etc.).
2. **"Lost in the Middle" & Context Compaction Thrashing:** Stuffing raw files into LLM prompts or performing lossy conversation compaction loses architectural boundaries. Nodus applies **GNN flaw localization + $k$-hop subgraph pruning** (`compression.py`) to retain only smell-relevant structure and anchors.
3. **Multi-Agent Cost Compounding ("Token Snowballing"):** Passing verbose contexts across agents multiplies token/latency costs. Nodus compresses CPGs into compact YAML/JSON schemas (achieving **~65.7%–67.3% prompt token reduction** on benchmark samples).
4. **Reactive vs. Proactive & Verified:** While detection, compression, and local patch generation are live today, Iterations 3–4 add **Multi-Agent Debate (MAD)** and an **Autonomous TDD verification loop** before Pull Request creation.

---

## 3. Crucial Project Pivots & Locked-In Decisions

1. **Target Language = Python ONLY** *(Pivoted away from Java).*
   - Because Java benchmarks (`MLCQ`, `RefactoringMiner`) target Java ecosystems, Nodus strictly targets **Python repositories**.
   - **MLCQ is NOT used.**
2. **UI Strategy: Operational FastAPI + Cytoscape.js Studio (Now) -> React/Docker SaaS (Iteration 4).**
   - Early proposal scoping built a Next.js/React Flow POC-Lite UI mockup; for Phase 3–4 execution, the operational dashboard was implemented directly in **`src/api/static/`** served by FastAPI. It was rebuilt on 2026-11-27 for non-technical users (plain ES modules, Cytoscape.js 3.28.1 + Dagre for graphs; see README_RUN.md §3).
   - **Light Mode Design System:** Clean white/off-white surfaces (`#f8fafc` / `#ffffff`), crisp orange accent (`#f97316`), blue normal nodes, crimson/rose smelly nodes, emerald green refactored nodes, and interactive smell-to-node cross-highlighting.
   - **Interactive Workflow (Implemented):** Opens on a **Welcome / Code Ingestion Landing Page** (paste Python code, upload `.py` files, or select presets) $\rightarrow$ transitions into the 3-column studio (File Explorer + Code Editor Drawer | Cytoscape CPG Canvas + YAML Overlay | Architectural Smells Panel) $\rightarrow$ runs **real-time on-demand Qwen-2.5-Coder refactoring** when clicking `Auto-Refactor (AI)` $\rightarrow$ writes directly to disk with automatic backups in `samples - Copy/` and one-click `Revert`.
   - Full React/Node multi-tenant SaaS, Docker containers, and GitHub OAuth/PR creation remain planned for Iteration 4.
3. **Hybrid AI Compute Strategy (QLoRA Deferred).**
   - **Local PyTorch GNN:** Custom-trained 3-layer GATv2 (`NodusGNN`) for node-level smell probability scoring.
   - **Local Programmer Agent:** `qwen2.5-coder:7b-instruct-q4_K_M` served locally via **Ollama** (~4.5 GB VRAM). *Note: QLoRA fine-tuning (originally planned for Weeks 5–8) was formally deferred in Mid-Eval 1 (`main.tex` Table 3.4) because 4-bit quantized Qwen2.5-Coder-7B with structured compressed-CPG prompting already meets the 8 GB VRAM budget and latency targets.*
   - **API-Based Reasoning Personas (Planned for Iteration 3 MAD):** Frontier reasoning models (e.g., GPT-4o) as Architect & Validator personas debating the local Qwen2.5-Coder Programmer Agent.

---

## 4. Hardware, OS & Verified Runtime Environment

Verified directly against the active development machine:

- **Dedicated GPU:** **NVIDIA GeForce RTX 5060 Laptop GPU — 8 GB VRAM (~7.96 GiB total, CUDA `cu130`)**
- **Free Disk Space:** **~163 GiB free** on `/mnt/c` (`925G` total, `762G` used, 83% utilization — hence streaming cleanup of intermediate Joern JSONs is mandatory).
- **OS / Runtime:** **WSL2 Ubuntu Linux on Windows**
- **Project Root Path:** `/mnt/c/Users/Muddassir/Desktop/FYP/__NODUS`
- **Python Environment:** **CPython 3.13.13** in local `venv/` (`source venv/bin/activate`)
- **Verified Software & Library Versions:**
  - `torch 2.14.1+cu130`, `torch_geometric 2.8.0.post1`, `scikit-learn 1.9.1`, `networkx 3.7`
  - `fastapi 0.143.0`, `uvicorn 0.54.0`, `pydantic 2.14.0`, `pyyaml 6.0.3`, `aiohttp 3.14.4`
  - `radon 6.0.1`, `pylint 4.1.2` (`astroid 4.3.4`), `flake8 7.4.1`, `smellcheck 0.3.10`
  - **Joern CLI:** **Joern `4.0.653`** (`io.joern.joern-cli-4.0.653.jar`) at `/home/muddassir/bin/joern/joern-cli/` (`joern-parse`, `joern-export`)
  - **Ollama:** **`0.34.4`** serving `qwen2.5-coder:7b-instruct-q4_K_M`
- **VRAM Budget Rule:**
  - Phase 4 50-epoch GNN training peaked at **2.06 GiB VRAM** (out of 7.96 GiB, capped via `--vram-fraction 0.85`, `bfloat16` AMP, node-budget batching `--max-nodes 20000`, `--batch-size 4`, `--accum-steps 4`) with **0 OOM crashes**.
  - During live inference, `NodusGNN` runs effortlessly alongside Ollama (~4.5 GB VRAM) with ample safety headroom.

---

## 5. System Architecture (Implemented vs. Planned)

> **2026-11-20 engineering overhaul.** Sections 5, 7, 9 and 10 describe the code *after* the
> post-Mid-Eval audit fixes. Sections 6 and 8 keep the Phase-4 / Mid-Eval numbers as the
> historical record; they are produced by the old (leaky, AST-only) pipeline and must be
> re-measured with `run_pipeline.sh` before they are quoted at the final defense.

Shared schemas (single source of truth): `src/common/cpg_schema.py` (20 node types, 10 edge
types, 26 structural features, `node_text()`), `src/common/smells.py` (canonical smell taxonomy
with `design` flag + projection `scope`, explicit Smellcheck/Pylint code tables).

1. **Ingestion & Web Studio Layer (Implemented):** FastAPI (`src/api/main_api.py`) serves the
   studio + `/`, `/health`, `/analyze-and-refactor`, `/refactor-smell` (`/refactor-code`),
   `/apply-refactor`, `/revert-file`. Binds to 127.0.0.1; CORS limited to the dashboard and
   foreign-Origin POSTs rejected; writes confined to `NODUS_WORKSPACE_ROOTS` (default `samples/`),
   validated (`compile`), atomic, original backed up once in `samples - Copy/`. CPU/GPU work runs
   in a thread pool. Responses carry `detector` (`gnn`/`heuristic`), `findings`, `warnings`.
2. **CPG Layer (Implemented, two interchangeable backends, same schema):**
   - `src/data_prep/python_cpg.py` (default): Python-native CPG with AST, statement-level CFG
     (branches, loops + back edges, break/continue, try/except/finally, with, match), CDG,
     CONDITION, REACHING_DEF (iterative bit-vector reaching definitions), ARGUMENT, RECEIVER,
     CALL (resolved to same-module definitions, `self.`/`cls.`, constructors) and REF edges.
     ~3 min for the whole 4.5k-file corpus.
   - Joern 4.0.653 (`cpg_extractor.py` + `joern_export.sc`; `graph_converter.parse_graphson` +
     `normalize_joern_definitions`). The Phase-4 extractor produced **zero** Joern graphs (Joern 4
     has no `--format=json`, exits 0, so the GraphSON fallback never ran). Now batched per repository
     (one `joern-parse` + one export script per ~15k lines), compact per-file export, Joern's Python
     definition model normalised to the labels' one; whole corpus in 20 min (§8).
   - The checkpoint records `graph_backend` + `feature_schema`; the API uses the same pipeline
     (Phase-4 checkpoint -> frozen `src/data_prep/legacy_v1.py` featurizer). Embedder/checkpoint
     pairing is verified by SHA-256.
3. **Auto-Oracle & Labels (Implemented):** `auto_oracle.py` runs Radon, Pylint (all files - the
   old 500-file cap is gone), **Flake8 C901** (previously claimed but never run) and Smellcheck,
   mapped through explicit code tables. `auto_oracle.py --remap` corrected the existing CSV in
   place (90,162 of 106,653 rows changed; e.g. SC601 magic numbers were "Primitive Obsession",
   SC202 naming was "Long Parameter List"). Only 28,601 rows are design smells; hygiene findings
   are kept but never positive. `label_mapper.py` projects by scope (class / function /
   signature / statement), labels a node only if its span lies *inside* the interval, and
   splits by **graph** (default) or **repo** into train/val/test; SmellyCodeDataset/Python is a
   separate **expert** split (human labels, never trained on). PySmell labels are applied only
   to version-matched checkouts (`fetch_repo.py --pysmell-subjects`); Phase 4 applied django
   1.8.2 / numpy 1.9.2 / scipy 0.16 line numbers to today's code.
4. **NodusGNN (Implemented):** 3-layer GATv2 + binary head + multi-label smell-type head
   (`num_smell_types`, trained on positive nodes); `train.py` selects on val, calibrates the
   threshold on val, evaluates test + expert once, records provenance and per-type support.
   `src/evaluation/baselines.py`: prior, type prior, size rule, logistic regression, MLP on the
   same splits (CPU).
5. **Compression & LLM (Implemented):** `compression.py` keeps the k-hop neighbourhood and the
   enclosing method/class of GNN seeds (not every CALL/PARAM in the file), ranks by
   flag/probability/hop distance, adaptive budget (35-90 nodes), semantic edges first (cap 2x
   budget), separate file outline. `ollama_client.py` sizes `num_ctx`/`num_predict` per prompt
   (max 16k), retries with a compact context, and flags truncated output (`done_reason=length`),
   which the API refuses to apply. **Iteration 2:** `src/agents/llm_client.py` talks to vLLM
   (OpenAI-compatible; Qwen3.8-27B-FP8 on a RunPod A40, reached through an SSH tunnel to
   127.0.0.1:8001) or to Ollama (`NODUS_LLM_BACKEND`), with per-role sampling, JSON-schema answers,
   truncation detection and a SQLite response cache.
6. **Multi-agent refactoring & Docker verification (Implemented, Iteration 2).**
   `src/agents/orchestrator.py`: Architect plan -> Evaluator critique / Architect revise (debate,
   at most 2 rounds) -> Programmer write -> Evaluator checks (syntax, AST "no change", interface,
   callers in other files, smell delta, behaviour, LLM patch review) -> repair (at most 3
   attempts). Behaviour runs in `src/sandbox/docker_runner.py` (no network, read-only workspace,
   2 CPUs, 2 GB, unprivileged user); targets without tests get frozen characterization tests
   (`src/sandbox/characterize.py`, `snapshot.py`). Prompts carry a three-level graph summary
   (`src/agents/graph_summary.py`: repository / file / entity) laid out for vLLM prefix caching.
   `/refactor-smell` keeps `pipeline=single` as the default (the benchmark decided it, §8);
   `pipeline=agents` and `POST /agents/refactor` run the full pipeline.

---

## 6. Research Contributions, Benchmarks & Evaluation Plan

### Research Contributions
1. **Auto-Oracle + AST Span Interval Projection:** Turning sparse/noisy multi-tool static analysis outputs into dense node-level CPG supervision (`7.07M` nodes, 51.5% / 48.5% class balance) without manual annotation.
2. **Graph-Semantic Alignment & Context Pruning:** Translating GNN smell localizations into pruned $k$-hop CPG YAML contexts under consumer 8 GB VRAM limits, achieving **65.66%–67.34% token reduction** (**76.46%–77.45% node pruning**) on sample modules.

### Primary Base Papers & Benchmarks
- **Literature Anchors:** *AI-Generated Smells* (Sharma & Gupta, 2026), *SWE-Refactor* (Xu et al., 2026), *Code Graph Model — CGM* (Li et al., NeurIPS 2025), *AgentDiet* (Chen & Zhang, 2026), *RepoCoder* (Zhang et al., 2023), *AutoCodeRover* (Zhang et al., 2024).
- **Training Corpus (Completed in Phase 4):** `SciPy`, `Django`, `NumPy`, `Requests`, `BeautifulSoup4`, `SmellyCodeDataset (HRI-EU 2025, MIT)`, `PySmell`.
- **Remaining Functional Benchmarks (Iteration 4):** `RefactorBench`, `BugsInPy`, and `SWE-bench` subsets for behavior-preserving pass rates (>85% syntax validity, >70% test pass rate targets), plus ablation studies (with/without CPG+GNN context, with/without MAD).

---

## 7. Current Project Directory Structure

```text
/mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/
├── data/
│   ├── raw/                   # 7 cloned repos: django, scipy, numpy, requests, BeautifulSoup4, SmellyCodeDataset, PySmell
│   ├── labels/                # nodus_unified_smells.csv (26 MB, 106,653 rows), 10 pysmell_result_*.csv, 2 smellycodedataset_*.csv
│   ├── cpg_json/              # Mostly cleaned via streaming cleanup (~30 empty residual dirs + .gitkeep)
│   ├── processed/             # 4,510 PyG .pt files + manifest.json (4,467 entries)
│   ├── labeled/               # 4,510 labeled PyG .pt files + manifest.json (split_mode: "node", val_ratio: 0.2)
│   ├── embedded/              # embedded PyG .pt files + embedding_meta.json
│   └── runs/<name>/           # isolated experiments (run_pipeline.sh --run-name), e.g. repo_holdout
├── src/
│   ├── common/
│   │   ├── cpg_schema.py      # node/edge vocabulary, structural features, node_text() (single source of truth)
│   │   ├── smells.py          # canonical smell taxonomy (design flag, scope) + Smellcheck/Pylint code tables
│   │   ├── io_utils.py        # file_sha256 (checkpoint <-> embedder pairing)
│   │   └── entities.py        # node -> innermost function/class, entity-level aggregation
│   ├── data_prep/
│   │   ├── fetch_repo.py      # git clone / ZIP, repos.lock.json, PySmell subjects at release tags
│   │   ├── auto_oracle.py     # Radon + Pylint + Flake8 C901 + Smellcheck; --remap fixes an existing CSV; --design-only / --drop-design
│   │   ├── design_rules.py    # rule-based design smells (Feature Envy, Data Clumps, Middle Man, Shotgun Surgery, ...), literature thresholds
│   │   ├── python_cpg.py      # Python-native CPG (AST/CFG/CDG/REACHING_DEF/ARGUMENT/RECEIVER/CALL/REF)
│   │   ├── cpg_extractor.py   # Joern 4.0.653, batched joern-parse + compact export, split-on-failure, resume
│   │   ├── joern_export.sc    # Joern script: per-file nodes/edges of a batch CPG (~20x smaller than GraphSON)
│   │   ├── graph_converter.py # python | joern backend -> PyG (schema v2), skipped files logged
│   │   └── legacy_v1.py       # frozen Phase-4 featurizer so the old checkpoint keeps working
│   ├── gnn/
│   │   ├── label_mapper.py    # scope-aware projection, graph/repo splits, expert split -> y, y_smell, masks
│   │   ├── embedder.py        # 24 structural + 128 LSA (TF-IDF 50k + TruncatedSVD) = 152 dims
│   │   ├── gnn_model.py       # NodusGNN (3x GATv2Conv) + optional smell-type head
│   │   ├── train.py           # exact grad accum, AMP, OOM recovery, val threshold, test/expert eval
│   │   └── weights/
│   │       ├── best_model.pth # schema-v2 checkpoint, seed 44 epoch 79 (val threshold 0.8775, test AUC 0.949 / AP 0.633)
│   │       ├── model_seed{42,43,44}.pth + eval_results_seed*.json  # per-seed checkpoints and held-out metrics
│   │       ├── embedder.joblib# TF-IDF + SVD fitted on training files only
│   │       ├── train_history.json
│   │       ├── runs/repo_holdout/  # repo-holdout checkpoints + eval_results_seed*.json (not served)
│   │       ├── runs/design_rules/  # experiment: graph split + design-rule labels (not served, see §8)
│   │       ├── runs/joern/         # experiment: Joern-backend graphs, graph split (not served, see §8)
│   │       └── phase4_legacy/ # archived Phase-4 checkpoint (node-split, containment labels)
│   ├── api/
│   │   ├── compression.py     # k-hop subgraph extraction + leaf pruning + YAML/JSON + compact prompt context
│   │   ├── scoping.py         # entity-scoped refactoring: choose_scope, module outline, splice
│   │   ├── verification.py    # patch verification: interface, smell delta, optional before/after tests, repair feedback
│   │   ├── ollama_client.py   # Async Ollama client (qwen2.5-coder:7b-instruct-q4_K_M), file / entity prompts
│   │   ├── main_api.py        # FastAPI app serving UI + /analyze-and-refactor, /refactor-smell, /apply-refactor, /revert-file, /health
│   │   ├── projects.py        # dashboard projects: upload / zip / GitHub ingestion, plain-language analytics, graphs, compare
│   │   └── static/            # dashboard: index.html, css/app.css, js/{app,api,state,ui,fix}.js, js/views/{start,overview,code,graphs,compare,report}.js
│   └── evaluation/
│       ├── baselines.py                     # prior / type prior / size rule / logreg / MLP on the GNN splits (CPU)
│       ├── evaluate_pipeline.py             # 3-way prompt-token accounting via the API pipeline, confusion matrix, plots
│       ├── generate_report_artifacts.py     # Loss/metrics/corpus plots + evaluation_report.md (--run-name)
│       ├── evaluate_refactoring.py          # end-to-end refactoring benchmark on requests (GNN + Qwen + its unit tests)
│       ├── plot_corrected_results.py        # corrected-results AP figure (graph split vs repo holdout)
│       ├── generate_architecture_diagrams.py# Proposal, Use Case, System Arch, Domain, Sequence, Auto-Oracle PNGs
│       └── check_latex_issues.py            # Overfull/underfull/warning analyzer on main.log
├── reports/
│   ├── evaluation_report.md   # Auto-generated Phase 4 experimental summary
│   ├── evaluation_summary.json# Measured token pruning & Epoch 50 confusion matrix JSON
│   ├── figures/               # Generated PNG plots & diagrams
│   ├── runs/<name>/           # baselines.{md,json} (+ evaluation_report.md, figures/) of isolated runs
│   ├── refactoring_benchmark.{md,json}  # patch verification benchmark (§8)
│   └── mid_eval1/             # FYP-1 Mid-Term LaTeX report (main.tex, main.pdf [62 pp.], F26_162_i232577_i232542.pdf, 13 PNGs)
├── samples/                   # 7 sample modules (main.py, user_manager.py, data_processor.py, routes.py, database.py, geometry_calculator.py, matrix_aggregator.py)
├── samples - Copy/            # Original backups created automatically by execute_file_write / revert flow
├── instructions/              # instructions_phase1.md .. instructions_phase4.md
├── tests/                     # pytest suite (111 tests, CPU only; pytest.ini limits collection to tests/)
├── run_nodus / run_nodus.bat / run_nodus.sh  # One-click launchers (bind 127.0.0.1)
├── run_pipeline.sh            # steps 1-8: fetch, oracle, graphs, labels, embed, baselines, train, report; --run-name
├── run_phase4_pipeline.sh     # deprecated alias -> run_pipeline.sh
├── setup.sh / init_project.py / requirements.txt / requirements-dev.txt / README_RUN.md
├── assumptions.md             # Methodology assumptions for Mid-Eval 1
└── eval.md                    # Post-Mid-Eval comprehensive ground-truth verification audit
```

---

## 8. Verified Implementation Progress & Empirical Results (Phases 1–4 COMPLETE)

| Component / Milestone | Status | Verified Output & Metrics |
| :--- | :--- | :--- |
| **Phase 1–2 Baseline POC** | ✅ Superseded | 36 files (48,210 reported / 24,086 POC-labeled nodes), 24 structural features, POC Val AP `0.7240`, ROC-AUC `0.7915`, F1 `0.6840` (and inflated `0.9996` AP run due to `SmellyCodeDataset` twin leakage). |
| **Phase 4 Corpus & Auto-Oracle** | ✅ Complete | `auto_oracle.py` generated **106,653 smell rows** (`nodus_unified_smells.csv`). `graph_converter.py` + `label_mapper.py` produced **4,510 labeled `.pt` graphs** (`3,293` smelly / `1,217` clean) totaling **7,072,655 nodes**: **3,639,494 positive (51.46%)** and **3,433,161 negative (48.54%)**; `5,658,229` train (80%) / `1,414,426` val (20%). Breakdown: `scipy` (997 files, 3.14M nodes), `django` (2,932 files, 2.41M nodes), `numpy` (496 files, 1.43M nodes), `requests` (37 files, 49.1k), `BeautifulSoup4` (11 files, 18.5k), `SmellyCodeDataset` (29 files, 17.1k), `PySmell` (7 files, 7.0k), `cpg_extraction_errors` (1 file, 240 nodes). |
| **Phase 4 Embeddings & 50-Epoch GNN** | ✅ Complete | `embedder.py` (`fit_on="train"`) fitted 50,000-term TF-IDF + 128-dim SVD (`75.76%` variance) $\rightarrow$ **152-dim features**. `train.py` trained `NodusGNN` (3x GATv2, `159,937` params) for **50 epochs** (~31.3s/epoch, 26m 15s total, **2.06 GiB peak VRAM**, 0 OOMs). **Epoch 50 (`best_model.pth`)**: **ROC-AUC = `0.9533`**, **AP = `0.9479`**, **F1@0.5 = `0.9053`** (`best_f1 = 0.9054`), **Recall@0.5 = `0.9762`**, **Precision@0.5 = `0.8440`**, **Val Loss = `0.2367`**, **Calibrated Threshold = `0.5104`**. Confusion Matrix (1,414,426 val nodes): **TP = 710,590 (50.2%)**, **FP = 131,366 (9.3%)**, **FN = 17,314 (1.2%)**, **TN = 555,156 (39.2%)**. |
| **Phase 3 API, Compression & Web Studio** | ✅ Complete & Enhanced | FastAPI backend loads `best_model.pth` on CUDA (`threshold=0.5104`) + `embedder.joblib`. Supports `/analyze-and-refactor` (with graceful `ast.parse` fallback on broken syntax), real-time `/refactor-smell` via Ollama `qwen2.5-coder:7b-instruct-q4_K_M`, `/apply-refactor`, `/revert-file`, and `/health`. End-to-end per-file latency: **3.48–4.74 s** (CPG ~0.4s, GNN ~0.02s, compression ~0.08s, Ollama ~3.5s). Live `evaluate_pipeline.py` compression across 7 files in `samples/`: **76.46% node pruning** (`752 -> 177`) and **65.66% token reduction** (`22,681 -> 7,789`). |
| **Post-audit re-run (2026-11-21, schema v2)** | ✅ Complete | Full oracle: **92,598 findings** (Smellcheck 79,339, Pylint 6,268, AST 4,432, Radon 1,608, Flake8 951). Python-native CPGs: **5,288 graphs** (152 Python-2 files skipped; tests/migrations excluded). **Anchor labels** (function/class smells mark only the METHOD/TYPE_DECL node): positive rate train 6.7% / val 7.1% / test 4.7% / expert 32.5%; 14 of 4,656 labelled files (0.3%) match no graph. NodusGNN 197,475 params, 154-dim features, 34 smell types, bf16 AMP, ~23 s/epoch, 1.28 GiB peak VRAM, 3 seeds (best epochs 57/74/79). **Test (mean ± std over 3 seeds): ROC-AUC 0.947 ± 0.002, AP 0.631 ± 0.002, F1 0.620 ± 0.007, macro type-AP 0.480.** Best non-graph baseline (MLP on the same features): AUC 0.797, AP 0.287. **Expert split (14 SmellyCodeDataset files): AUC 0.604 ± 0.020, AP 0.410 vs prior 0.325**; recall at the val threshold is only 2% (see §9). Token benchmark (real Qwen tokenizer, 7 samples): structural context −75.8% vs full CPG, prompt −66.5% vs full-CPG prompt, but +244% vs a raw-source prompt on these small files. |
| **Entity-level evaluation + repo holdout (2026-11-21)** | ✅ Complete | Metrics are now reported at node level and at **function/class (entity) level** (entity score = max node probability, threshold from val). Expert labels re-anchored to the named METHOD/TYPE_DECL (240 of 310 expert entities positive). **Graph split, entity test: AUC 0.952 ± 0.001, AP 0.924 ± 0.001, F1 0.831** (MLP 0.915 / 0.877, size rule 0.834 / 0.818). **Repo holdout (scipy test, ipython val, 3 seeds): node AUC 0.943 ± 0.003 / AP 0.501 ± 0.028 (MLP 0.794 / 0.259); entity AUC 0.947 ± 0.008 / AP 0.918 ± 0.013, F1 0.809 (MLP 0.935 / 0.917, size rule 0.915 / 0.909).** Expert entities, learnable types only (142, 72 positive): GNN AUC 0.81 / AP 0.79 graph split, 0.78 / 0.76 repo holdout; **size rule 0.916 / 0.890 beats it**. Scoped refactoring (`/refactor-smell scope=auto`) + compact CPG context: on 40 corpus files, with the graph context capped at half the rewritten code, the prompt is −1% vs raw source (whole-file +36%), 1.56x below 120 lines, 0.45x at >= 800 lines, and the expected output is 34% smaller. |
| **Patch verification + repair (2026-11-22)** | ✅ Complete | `src/api/verification.py`: every `/refactor-smell` answer is checked for public-interface compatibility, smell delta (oracle metric rules + design rules; a renamed target counts as unresolved) and, if `NODUS_TEST_CMD` is set on the server, before/after tests in a temp copy; failures are fed back for `repair_attempts` rounds; `require_verified` turns remaining problems into 422. Benchmark on `requests` (18 GNN-flagged targets, real Qwen, ~250 unit tests): 17 accepted (1 too large), **11 verified (9 first try + 2 repaired)**, 4 still failing (3 test regressions, 1 removed public methods) that would previously have been written silently; target smell fully resolved in 4 of 9 cases; median 48 s. |
| **Design-smell rules (2026-11-22)** | ✅ Complete, not served | `design_rules.py` with fixed literature thresholds (Lanza–Marinescu Feature Envy, Data Clumps, Middle Man, Inappropriate Intimacy, Refused Bequest, Speculative Generality, Shotgun Surgery, Parallel Inheritance): 7,288 findings on the corpus, 0 on SmellyCodeDataset. Used in verification. As training labels (`--run-name design_rules`, 3 seeds): rule-labelled test entity AP 0.918 (Data Clumps type-AP 0.66, Shotgun Surgery 0.31, Feature Envy 0.14) but **expert entity AUC 0.56 / AP 0.82 vs served 0.60 / 0.83**, design-type expert APs unchanged; so not promoted and opt-in (`run_pipeline.sh --design-labels`). |
| **Joern backend, full corpus (2026-11-22)** | ✅ Complete, not served | Batched extraction: 5,440 files / 1.6M lines in **20 min**, 0 failures, 2.7 GB (old estimate ~30 h, 30–50 GB). 5,287 graphs (one file pysrc2cpg cannot parse), identical splits, 0 missing anchor labels; graphs 1.85x larger. 3 seeds, graph split: node test AUC 0.936 / AP 0.559, entity 0.940 / 0.907, expert entity 0.581 / 0.811 vs Python backend 0.947 / 0.631, 0.952 / 0.924, 0.604 / 0.834; MLP on Joern graphs node AP 0.195. The graph advantage does not depend on the graph builder; the Python backend stays the default (better, 35 vs 44 min per seed). |
| **Iteration 2: remote LLM + re-baseline (2026-12-03)** | ✅ Complete | vLLM 0.28.0 serving Qwen3.8-27B-FP8 on a RunPod A40 (32k context, prefix caching; go/no-go checks in README_RUN). Single-agent benchmark re-run on `requests` (`reports/refactoring_benchmark_qwen38_27b.md`): 18 targets, 17 accepted, **8 verified** (8 first try), target smell fully resolved in 4 of 9, 1 test regression, median 75 s. |
| **Iteration 2: Docker sandbox + oracle strength (2026-12-03)** | ✅ Complete | Docker vs subprocess runner on requests' 18 targets x (neutral, breaking): **36/36 verdicts agree**, 3.0 s vs 10.6 s per pair (`reports/sandbox_parity.md`). The Iteration-1 oracle (5 test files) **misses 9 of 18 breaking variants**: half the targets are never executed. requests' whole offline suite catches 18/18 with 18/18 neutral passes (`reports/oracle_strength.md`) and is set R's oracle. A failing patched run is confirmed by one re-run before it counts as a regression (the extended suite flaked under load). |
| **Iteration 2: agent ablation benchmark (2026-12-04)** | ✅ Complete (human review pending) | 76 frozen cases (requests 12 with its tests; django/BeautifulSoup4 60 and expert 4 with characterization tests), 6 conditions, 576 runs (`reports/agent_benchmark.md`, generated from the records). **Improved rate (seed 0): B3 (no graph) 30.3%, S3 (graph, single agent) 26.3%, A3 (+plan) 31.6%, D3 (+debate) 27.6%, F3 (+patch review, full pipeline) 28.9%, SN (S1 x 7 samples, F3's token budget) 27.6%.** No comparison is significant after Holm (76 pairs detect ~12-15 points): graph S3 vs B3 -3.9 [-11.8, +3.9]; plan +5.3; debate -3.9; review +1.3; repair loop S3 vs S1 +7.9 [+2.6, +14.5] (p 0.03, Holm 0.22); F3 vs S3 +2.6 [-6.6, +11.8]; F3 vs SN +1.3. The patch review rejects 17.6% of patches that passed every deterministic check (verified F3 55.3% vs D3 64.5%). Median tokens per case: B3 7.1k, S3 8.7k, F3 29.9k (3.4x S3); prefix-cache hit 55-71% (SN 35%); median LLM + sandbox time F3 / S3 = 1.59. Commonest failure: a new smell in an extracted helper (Long Parameter List, Feature Envy). Run-to-run (seeds 0-2, 30 cases): the improved outcome flips on 5 of 30 cases for both S3 and F3. **§5.6 decision: `single` stays the default** (criterion 1 fails). |
| **Agents v2 benchmark (2026-12-06)** | ✅ Complete (human review pending) | Pre-registered in `instructions/instructions_agents_v2.md` (deviations D1-D5 logged before the run). 122 frozen entity test cases (repository set empty), Programmer Qwen3.8-27B-FP8 on an A40, Evaluator Mistral-Small-3.1-24B w4a16 on a second A40; 852 of 852 jobs, 0 errors (`reports/agent_benchmark_v2.md`). **Improved (seed 0): S-v2 18.9%, SN-v2 (N = 11) 16.4%, M-v2 19.7%, M-v2-same 21.3%, M-v2-K1 20.5%, M-v2-nodiag 17.2%.** Primary M-v2 vs S-v2: 6 / 5, +0.8 [-4.1, +5.7], p = 1 (not detected); comparisons 2-5 not significant after Holm. Exploratory: verified M-v2 84.4% vs S-v2 73.8% (22 / 9, p 0.029), vs K1 73.0% (23 / 9); new smells M-v2 8.2% vs K1 20.5% (5 / 20, p 0.004), so the three plans carry the safety gain and the diagnosis adds nothing measurable. M-v2 median time 2.28x S-v2. Run-to-run (30 cases, seeds 0-2): flips S-v2 1, M-v2 5. **Decision: `single` stays the default** (criterion 1 fails). Panel report: `reports/panel_report/Nodus-Panel-Report.pdf`. |
| **FYP-1 Mid-Term Report & Audit** | ✅ Complete | `reports/mid_eval1/main.tex` compiles cleanly to 62-page `main.pdf` with 13 figures, plus full ground-truth audit in `eval.md`. |

---

## 9. Status of the Post-Mid-Eval Audit (2026-11-20, re-run 2026-11-21)

### Fixed in code (verified: 111/111 tests, full pipeline steps 1-8 on the GPU, API serving the new checkpoint)
| Issue | Fix |
| --- | --- |
| Training corpus had 0 Joern graphs (AST fallback only, AST + sibling "CFG") | Joern export fixed; Python-native CPG with 9 semantic relations is the default backend |
| Node-level split leaked; no test set; threshold chosen on reported data | graph/repo splits, val for selection + threshold, test + expert reported once |
| No baselines | `src/evaluation/baselines.py` (size rule is the bar to beat) |
| Mislabelled oracle taxonomy, stale PySmell lines, Flake8 never run, Pylint capped at 500 files | `src/common/smells.py`, `--remap`, version-matched PySmell, real Flake8, no cap |
| Labels spread to containers (FILE, enclosing class); 75% of nodes positive | anchor labelling (default): function/class smells mark only their METHOD/TYPE_DECL node, statement smells keep containment (`--label-mode containment` still available) |
| Oracle paths never matched graphs (Pylint `data/raw/...`, case, PySmell `subject_raw/...`) | one path convention in `src/common/corpus.py`; PySmell subjects checked out and mapped to `pysmell@<subj>/...`; unmatched label files counted by cause |
| Whole-repo tool runs timed out (all of django lost); Radon methods reported twice | chunked, parallel tool runs that halve on timeout; per-repo cache keyed by tool version + git HEAD; Radon dedupe |
| Smell types invented by UI / prompt | type head + metric-based findings; low-support types suppressed |
| Train/inference text skew (missing `__type__` prefix at inference) | shared `node_text()` |
| LLM output written unvalidated; truncation undetected; fixed `num_ctx=8192` | compile check, `done_reason`, per-prompt context sizing, 422 on failure |
| Path traversal + `CORS *` + `0.0.0.0` | workspace sandbox, origin check, loopback bind |
| Blocking calls in async endpoints | thread pool + inference lock |
| Silent heuristic fallback with fake 0.85 probability | explicit `detector: heuristic` size-rule scores + warnings |
| Compression anchors crowded out the smell neighbourhood; strawman token metric | scope-aware compression; 3-way prompt accounting with real tokenizer |
| Hard-coded / wrong report numbers (recall table, MLP 256->64->1, 77.45/67.34) | report + figures generated from artifacts; `main.tex` errata fixed, PDF rebuilt |
| Unpinned deps, no lock of corpus commits, empty `tests/`, duplicate `assummptions.md` | pinned `requirements*.txt`, `data/raw/repos.lock.json`, `tests/` (61 tests), `pytest.ini`, file removed |

| Node-level metrics only; expert labels spread over whole class bodies (node metrics degenerate) | entity-level metrics (`src/common/entities.py`) in `train.py` + `baselines.py`; expert labels anchored to the named entity; `--relabel-dir` |
| No repository holdout | `--run-name repo_holdout` run done (scipy test, ipython val); see §8 |
| Prompt bigger than raw source; YAML context | compact context (−81% vs full CPG); entity-scoped refactoring with outline + splice; context budget (half the code); 40-file corpus token benchmark by size |
| Patch quality unmeasured; no behaviour check | `verification.py` + repair loop + `require_verified`; `evaluate_refactoring.py` benchmark (§8) |
| No design-smell labels at all | `design_rules.py` (verification + opt-in labels); training on them tested and rejected (§8) |
| Stale expert positive rate in manifests after relabel | `label_mapper.py` updates per-graph / per-split `pos_nodes` and records the relabel's own counts |
| Joern backend never run on the corpus; GraphSON 35 KB per source line; external-stub orphans; Joern's synthetic class / function-type definitions would have broken anchor labels and entity counts | batched extractor + compact export; `normalize_joern_definitions` (exact AST spans from the source); full-corpus run done (§8) |
| A named run with `--backend joern` would have reused `data/processed` (Python graphs kept as "already present") | per-run `processed/` dir; converter refuses to mix backends |

### Still open
1. **Expert split does not transfer, and the size rule beats the GNN there.** 59% of the 131 expert rows are design smells with < 200 training positives (Shotgun Surgery, Divergent Change, Feature Envy, ...), which the oracle hardly produces. On the learnable remainder the GNN reaches entity AUC 0.78-0.81 / AP 0.76-0.79 vs size rule 0.92 / 0.89, and at the val threshold it recalls 22-26% (toy-sized expert code scores below a threshold tuned on real repositories). Report this as oracle-vs-human label disagreement. Rule-based design labels were tried (§8) and did not help, so a fix needs human-labelled design smells in training, not tuning or more rules.
2. **What the graph buys is localisation.** At node level the GNN is far ahead of every baseline (repo-holdout AP 0.50 vs 0.26), but at function/class level the MLP (AP 0.917) and size rule (0.909) are within 0.01 of it on an unseen repository. Claim the GNN for statement-level localisation, not for "is this function smelly".
3. **Token cost on small files:** below ~120 lines (no scoping) the prompt is about 1.9x the raw-source prompt; with the context budget the prompt is 1.56x raw below 120 lines, breaks even overall and is 0.45x at >= 800 lines. Patch quality is now measured (§8): 11 of 17 verified, but the model is conservative (target smell fully removed in 4 of 9) and the test run is a subprocess in a temp copy, not a Docker sandbox (Iteration 2 moved it into the Docker sandbox, §5 item 6).
4. `main.tex` narrative still describes Phase-4 graphs as "Joern CPGs (AST/CFG/CDG)" and uses Phase-4 numbers. Correcting that is your call; the final thesis must use the §8 re-run numbers.
5. 152 Python-2 files are skipped (logged in `data/processed/manifest.json -> skipped`); kept out on purpose, because Radon/Pylint/Flake8 cannot parse them and their labels would be PySmell-only (122 are pysmell@ansible). Joern full-corpus extraction is done (§8; 20 min with the batched extractor). Joern parses Python 2, but those files are skipped there too, so both backends use the same file set.
6. Frontend rebuilt (2026-11-27): projects from a file, a zip or a public GitHub repository; plain-language health score, problem categories (hard to follow, design, repeated, unused), code view with highlighted problems, four switchable graphs, side-by-side compare with the analytics of both versions, AI fixes through the verified `/refactor-smell`, printable report. Verified with 11 API tests and a headless-Chrome walkthrough (23 steps + real upload / GitHub / AI-fix flows, no JavaScript errors). Private GitHub repositories are not supported yet.
7. **The agents and the graph summary did not raise the refactoring success rate (Iteration 2, §8).** Every ablation is "not detected" at 76 paired cases; effects below ~12-15 points cannot be ruled out, and no "equivalent" claim passes TOST. The thesis may claim the verification pipeline (Docker sandbox, characterization tests, external-caller check, repair loop) and the measured costs, not that the agents or the graph context help. The model's main weakness is moving a smell into a new helper; a smell-aware repair prompt or plan is the obvious next experiment.
8. **Benchmark deviations** (README_RUN §10): 76 cases instead of ~108; set E has only the 4 eligible expert classes (the Python expert split has 7 classes); 43 of set C's 60 cases come from django's training/validation files (the benchmark does not evaluate the GNN, so only the draw changes); the review sample is 33 cases, not 40 (only 33 cases reached *improved* under any condition); the Characterizer's budget was raised from 3000 to 6000 tokens between the first 17 and the last 43 set-C cases.
9. **Human review not yet done:** `reports/review/review_sheet.html` + `ratings_template.csv` (99 blinded items: B3, S3, F3 on 33 cases); both raters fill in a copy independently, then `review_sheet.py analyze`. It cannot change the §5.6 decision, but it is needed to claim that *improved* means better code.

---

## 10. Immediate Next Steps & Remaining Roadmap (Iterations 3–4)

- **Step 1 — Finish measurement:** done (§8): graph split, repo holdout, token benchmark, patch-verification benchmark, design-rule experiment.
- **Step 2 — Frontend:** done (§9 item 6). Possible next steps: private GitHub repositories (token), pull-request style export of accepted fixes.
- **Step 3 — Multi-agent pipeline, Docker sandbox, characterization tests, ablation (Iteration 2):** done (§5, §8). **§5.6 decision (2026-12-04): `/refactor-smell` keeps `pipeline=single` as its default.** Reason: criterion 1 fails, F3 (full pipeline) improved 28.9% vs S3 (single agent) 26.3%, +2.6 points [-6.6, +11.8], Holm p = 1; criterion 3 holds (F3's latency is 1.59x S3's); criterion 2 (human design rating) is pending but cannot change the outcome. Comparison 7 (F3 vs SN, +1.3 points, n.s.) means the thesis must not say the agents help. `pipeline=agents` stays available.
- **Step 4 — Human review (Iteration 2 close-out):** both team members rate `reports/review/review_sheet.html` independently; `review_sheet.py analyze` reports the means, Wilcoxon tests and weighted kappa, and `agent_benchmark.py --report-only` fills in criterion 2.
- **Step 5 — Iteration 3:** pull requests, Missing/Security categories, GitHub re-sync. A heterogeneous-model debate is not justified by Iteration 2's results; a smell-aware repair step (feed "new smell in helper" back with the helper's parameters) is the better-motivated experiment.
- **Step 6 — Iteration 4:** RefactorBench / BugsInPy / SWE-bench Python subsets, minimal CI/CD action, deployment.
