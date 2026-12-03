# Nodus — Project Workflow

How Nodus works from start to finish:

- §2 how the model is built from raw repositories (offline);
- §3–§6 how a user's code flows through the system (online);
- §7 how results are measured;
- §8 how the next milestone (Iteration 2) plugs in;
- §9 the day-to-day engineering workflow;
- §10 how the registered project scope maps to what is delivered, and when.

Commands, paths and environment variables are in `README_RUN.md`. Measured results are in
`NODUS_PROJECT_CONTEXT.md` §8, and the Iteration 2 spec is `instructions/instructions_iteration_2.md`.

Status markers: ✅ implemented and measured · 🔜 specified for Iteration 2 · ⏳ later (Iteration 3–4).

---

## 1. The big picture

```text
 OFFLINE (once per corpus / experiment)                  ONLINE (per user request)
 ───────────────────────────────────────                 ───────────────────────────────────────────
 GitHub repos ─► Auto-Oracle labels ─► CPGs ─►           user code (file / zip / GitHub)
 labels on graphs + splits ─► node features ─►              │
 NodusGNN training (3 seeds) ─► best_model.pth ──────────►  static analysis + CPG + GNN smell scores
                                  embedder.joblib            │
                                                             ▼
                                                  dashboard: score, problems, code, graphs
                                                             │  "Fix with AI"
                                                             ▼
                                                  scope target ─► compressed context ─► LLM
                                                             │
                                                             ▼
                                                  verification (interface, smells, tests) ─► repair
                                                             │
                                                             ▼
                                                  compare old/new ─► accept / restore
 EVALUATION: baselines, held-out test/expert splits, repo holdout, token benchmark,
             refactoring benchmark (✅) ─► Iteration 2 ablation benchmark (🔜) ─► thesis
```

---

## 2. Offline: building the model ✅

Run with `./run_pipeline.sh` inside WSL. Steps can be run separately (`--from N --to M`).
`--run-name NAME` writes an experiment to `data/runs/NAME/`, `src/gnn/weights/runs/NAME/` and
`reports/runs/NAME/` without touching the served model.

| Step | What happens | Main code | Input | Output |
|---|---|---|---|---|
| 1 fetch | Clone the corpus at pinned commits. PySmell subjects are checked out at their release tags. | `src/data_prep/fetch_repo.py` | GitHub | `data/raw/<repo>/`, `data/raw/repos.lock.json` |
| 2 oracle | Run Radon, Pylint, Flake8 C901 and Smellcheck. Map their codes to the canonical smell taxonomy. Hygiene findings are kept but never positive. | `src/data_prep/auto_oracle.py`, `src/common/smells.py` | `data/raw/` | `data/labels/nodus_unified_smells.csv` |
| 3 graphs | Build a Code Property Graph per file: AST, CFG, CDG, REACHING_DEF, CALL, REF, … Python-native builder by default; Joern optional. | `src/data_prep/python_cpg.py`, `cpg_extractor.py`, `graph_converter.py` | `data/raw/` | `data/processed/*.pt` + manifest |
| 4 labels | Project the labels onto graph nodes. A function/class smell marks its METHOD/TYPE_DECL node; a statement smell marks its statements. Split by graph or by repository into train/val/test. SmellyCodeDataset is a separate expert split that is never trained on. | `src/gnn/label_mapper.py` | graphs + labels | `data/labeled/` |
| 5 embed | Node features: 24 structural + 128 LSA = 152 dims (154 in schema v2). TF-IDF/SVD fitted on training files only. | `src/gnn/embedder.py` | `data/labeled/` | `data/embedded/`, `embedder.joblib` |
| 6 baselines | Prior, type prior, size rule, logistic regression and MLP on the same splits (CPU). | `src/evaluation/baselines.py` | `data/embedded/` | `reports/baselines.{md,json}` |
| 7 train | NodusGNN (3× GATv2 + smell-type head), one run per seed, bf16 AMP. The checkpoint is selected on val, with a threshold calibrated on val. Test and expert splits are evaluated once. The best seed becomes `best_model.pth`. | `src/gnn/train.py`, `gnn_model.py` | `data/embedded/` | `src/gnn/weights/model_seed*.pth`, `best_model.pth`, `eval_results_seed*.json` |
| 8 report | Prompt-token accounting on `samples/`, figures, architecture diagrams, evaluation report. | `src/evaluation/evaluate_pipeline.py`, `generate_report_artifacts.py`, `generate_architecture_diagrams.py` | served model | `reports/evaluation_report.md`, `reports/figures/` |

**Safeguards**
- **Embedder pairing.** The checkpoint records its graph backend, feature schema and the SHA-256 of
  its embedder, so the API cannot serve a model with mismatched features.
- **Phase-4 artifacts.** They are kept in `*/phase4_legacy/` and never mixed with schema-v2 data.
- **Joern experiments.** A named Joern run gets its own `processed/` directory, and the converter
  refuses to mix backends.

---

## 3. Online: starting the system ✅

1. `./run_nodus` (WSL) starts Ollama if needed, then `uvicorn src.api.main_api:app` on `127.0.0.1:8000`.
2. The FastAPI lifespan loads `best_model.pth` + `embedder.joblib` onto CUDA (or the CPU with
   `NODUS_DEVICE=cpu`). It also creates the LLM client (Ollama, `qwen2.5-coder:7b-instruct-q4_K_M`).
   The project store is created, and each project's saved `ai.json` (the GNN's per-file findings) is
   reloaded.
3. `/health` reports:
   - the checkpoint (epoch, backend, threshold, held-out metrics);
   - whether the GNN or the heuristic detector is active;
   - Ollama status;
   - warnings.
4. **Safety:**
   - loopback bind; CORS limited to the dashboard origin, and foreign-origin POSTs are rejected;
   - writes confined to `NODUS_WORKSPACE_ROOTS` or the project store;
   - heavy CPU/GPU work runs in a thread pool behind an inference lock.

---

## 4. Online: analysing a project (dashboard) ✅

```text
Start tab ─► upload .py / .zip  or  public GitHub URL (shallow clone, 3 min limit)  or  demo
   │         (only .py kept; zip entries with "..", absolute paths or symlinks dropped)
   ▼
data/workspaces/<id>/{original/, files/}
   │
   ├─► static analysis (pure AST, src/api/projects.py) ── immediately
   │     size / complexity / parameter rules, design rules, repeated code, unused code,
   │     import graph; generated files (*_pb2.py, "DO NOT EDIT") shown but not graded
   │
   └─► GNN review in the background, file by file (CPG ─► NodusGNN ─► smell types)
         results merged with the rule findings; saved to ai.json per file content hash
         (survives restarts; resumes when the project is opened)
   ▼
Overview: health score 0–100 (A–F), problems by category and seriousness, "fix these first"
Code:     file tree, highlighted problem lines, plain-language cards, "Fix with AI"
Graphs:   file imports (cycles in red), call graph, class tree, CPG of one file coloured by GNN suspicion
Report:   printable summary, JSON export, code download
```

**Merge rules** for GNN and rule findings:
- Size, parameter-count and complexity smells are measured exactly, so the GNN can only *confirm*
  them; if it confirms one, it shows as "rules+ai".
- GNN-only findings are capped at "worth a look", because agreement with human labels is only
  moderate (context §9).

---

## 5. Online: refactoring one smell ✅ (single agent, today)

This is triggered by "Fix with AI" in the dashboard, or by calling `POST /refactor-smell` directly.

1. **Analyse** the file again on the server: CPG -> GNN -> findings. The client's graph context is
   ignored, so the context always matches the source.
2. **Scope** (`src/api/scoping.py`, `scope=auto`):
   - Files under 120 lines, or targets covering > 60% of the file, are rewritten whole.
   - Otherwise only the flagged top-level function or class is rewritten, with an outline of the
     rest of the module.
3. **Compress** (`src/api/compression.py`). The context is the k-hop CPG neighbourhood of the GNN
   seeds plus the enclosing method/class, ranked by flag, probability and hop distance.
   - Budget: 35–90 nodes; graph context capped at half the target's tokens.
   - Compact text format.
4. **Generate** (`src/api/ollama_client.py`). The prompt holds the findings, compressed context,
   target code and outline.
   - `num_ctx` / `num_predict` are sized per prompt (max 16k).
   - Output cut off at the limit is refused (422).
5. **Splice** the returned definition back into the module; imports are merged.
6. **Verify** (`src/api/verification.py`):
   - interface: no public name removed, no incompatible signature;
   - smell delta: resolved / remaining / introduced, per entity, using the oracle rules + design rules;
   - optional tests: `NODUS_TEST_CMD`, run on the original and on the patched copy in a temp directory.
7. **Repair.** If verification fails and `repair_attempts > 0`, re-prompt with the problems and the
   failing test tail.
8. **Decide.** `require_verified=true` turns remaining problems into 422 (nothing written).
   Otherwise the response carries the verification report.
9. **Compare and apply** (dashboard Compare tab, `POST /api/compare`):
   - old and new side by side, with the analytics of both and the verifier's checks;
   - "use the new version" writes atomically and keeps the original;
   - "restore" brings back the original;
   - outside the dashboard: `/apply-refactor` and `/revert-file` (backups in `<root> - Copy/`).

Measured on `requests` (context §8): 17 of 18 targets produced a patch, 11 of 17 were verified
(9 on the first try, 2 after repair), with a median of 48 s.

---

## 6. Online: single-file API (scripts, evaluation) ✅

`POST /analyze-and-refactor` takes source code and returns:
- the flagged nodes, findings and compressed context, plus compression statistics;
- optionally, a single LLM patch (`invoke_llm=true`).

`src/evaluation/evaluate_pipeline.py` uses it for token accounting. Its contract stays fixed.

---

## 7. Evaluation workflow ✅

| Question | How it is measured | Code | Output |
|---|---|---|---|
| Does the GNN find smells? (node + entity level) | val-selected checkpoint, test split evaluated once, 3 seeds | `src/gnn/train.py` | `eval_results_seed*.json` |
| Does it beat simple models? | same splits, same features | `src/evaluation/baselines.py` | `reports/baselines.md` |
| Does it transfer to an unseen repository? | `--split-mode repo --test-repos scipy --val-repos ipython` | `run_pipeline.sh --run-name repo_holdout` | `reports/runs/repo_holdout/` |
| Does it agree with humans? | expert split (SmellyCodeDataset), never trained on | `train.py` | expert metrics in the eval JSON |
| Does the graph builder matter? | the same pipeline on Joern graphs | `run_pipeline.sh --backend joern --run-name joern` | `reports/runs/joern/` |
| Do design-rule labels help? | `--design-labels` run | `run_pipeline.sh --run-name design_rules` | `reports/runs/design_rules/` |
| What does the context cost? | prompt tokens with the real Qwen tokenizer: full CPG vs compressed vs raw source, by file size | `evaluate_pipeline.py` | `reports/evaluation_summary.json` |
| Are the patches any good? | 18 GNN targets in `requests`, real LLM, 5 test files before/after | `src/evaluation/evaluate_refactoring.py` | `reports/refactoring_benchmark.md` |

**Rule:** reports and figures are generated from the JSON artifacts, never typed by hand.

---

## 8. Iteration 2 workflow 🔜 (spec: `instructions/instructions_iteration_2.md`)

### 8.1 Deployment
```text
Laptop (WSL2): FastAPI + dashboard, CPG + GNN (RTX 5060), orchestrator, Docker sandbox
      │  SSH tunnel (~/.ssh/id_ed25519_runpod), localhost:8001
      ▼
RunPod A40 pod: vLLM 0.28.0 serving Qwen/Qwen3.8-27B-FP8 (32k context, prefix caching)
                (fallback: Qwen2.5-Coder-14B-Instruct bf16)
```
- **Why the split:** RunPod GPU pods cannot run Docker, so the sandbox stays on the laptop.
- **Pod start-up:** the container disk is cleared when the pod stops, so
  `scripts/runpod/setup_vllm.sh` reinstalls vLLM and downloads the model on every start.
- **Local development:** still uses Ollama (`NODUS_LLM_BACKEND=ollama`).

### 8.2 Hierarchical code graph summary (HCGS)
Agents pass a three-level summary instead of raw repository code. The prompts are laid out for vLLM
prefix caching: a shared system text, then the task block, then the graph block, with the role-specific
part last.

| Level | Content | Present in |
|---|---|---|
| repository | the target module's imports and importers; external call sites of the target | graph conditions only |
| file | the module outline (signatures, class layout) | every condition (task block) |
| entity | the k-hop CPG neighbourhood of the GNN seeds, with GNN probabilities | graph conditions only |

### 8.3 Multi-agent refactoring loop (Architect, Programmer, Evaluator)
```text
target + findings + HCGS
   │
   ▼
[Architect] plan ──► [Evaluator] critique ──► [Architect] revise      (debate, ≤ 2 rounds;
   │                       ▲                         │                 stops early on approval)
   │                       └─────────────────────────┘
   ▼ final plan
[Programmer] code block ─► splice into the module
   │                                        ▲
   ▼                                        │ repair prompt (last attempt only)
[Evaluator] syntax ─► "no change" ─► interface ─► callers in other files ─► smell delta
            ─► behaviour in Docker (project tests or characterization) ─► patch review (LLM)
   │
   ▼
improved / verified / safe / rejected
```
- **Evaluator:** replaces the scope's Security agent. It runs the deterministic checks and two LLM
  steps: the plan critique and the patch review.
- **Callers in other files:** every use of the module's names elsewhere in the repository (imports,
  calls, method calls) must still exist and still bind to the new signature. Private helpers are
  included.
- **Behaviour check:** the project's own tests, run before and after in a network-less, read-only,
  resource-capped container. A target with no tests gets **characterization tests** instead:
  - generated once, from the original code;
  - they record return values plus the state of `self` and the arguments;
  - frozen before any refactoring.
- **Outcome levels:**
  - *safe*: behaviour, interface and external callers kept;
  - *verified*: safe, no new smells, and approved by the patch review (if it ran);
  - *improved*: verified, and a target smell removed. **Improved is the goal.**
- **Wording:** "verified" means *empirically* verified against tests, never "mathematically".
- **API:** new `POST /agents/refactor`. `/refactor-smell` keeps its contract and gains
  `pipeline=single|agents`; `agents` means plan + debate + patch review.
- **Status (2026-12-03):** steps 3-5 are implemented and tested offline with a fake LLM, without
  the pod: Docker sandbox, characterization, external-caller check, HCGS, orchestrator and API.
  Modules: `src/sandbox/`, `src/agents/{graph_summary,orchestrator,behaviour,prompts,schemas}.py`.
  `/refactor-smell`'s `single` pipeline still uses the Iteration 1 prompts, because the §5.6
  benchmark decides the default. `/agents/refactor` and `pipeline=agents` use the new prompts.

### 8.4 Ablation benchmark
**Cases** (frozen in `data/eval/agent_cases.json`), pure-Python only:
- `requests` (project tests);
- `django` and `BeautifulSoup4`, plus the expert set (characterization tests).

**Conditions.** All get the same task, the same tests and up to 3 attempts:

| Condition | Graph summary | Plan | Debate | Patch review |
|---|---|---|---|---|
| B3 | no | no | no | no |
| S3 | yes | no | no | no |
| A3 | yes | yes | no | no |
| D3 | yes | yes | yes | no |
| F3 | yes | yes | yes | yes |
| SN | yes | no | no | no |

- **Single-shot results** come from each condition's first attempt.
- **F3** is the full scope pipeline.
- **SN** is the equal-compute control: the single agent sampled N independent times, with N set so
  that it spends as many tokens as F3. Only if F3 also beats SN can the thesis say the *agents* help,
  rather than the extra compute.

**Reproducibility:**
- the case file is frozen with a SHA-256 hash;
- each run writes a manifest (git commit, prompts hash, model, vLLM version);
- an LLM response cache gives bit-identical reruns;
- jobs run case by case, so a partial run still has complete pairs;
- every agent message is saved as a trace.

**Seven paired comparisons**, all on the *improved* outcome:

| Question | Comparison |
|---|---|
| graph | S3 vs B3 |
| plan | A3 vs S3 |
| debate | D3 vs A3 |
| patch review | F3 vs D3 |
| repair loop | S3 vs S1 |
| full pipeline | F3 vs S3 |
| agents vs equal compute | F3 vs SN |

**Statistics:**
- exact McNemar tests with a Holm correction, plus bootstrap confidence intervals;
- a TOST equivalence test for any "no difference" claim;
- prefix-cache hit rate and tokens per summary level are reported;
- blind human rating of a sample of patches by both team members.

**Decision:** `agents` becomes the default only if F3 beats S3 significantly, is not rated worse by
the raters, and is at most 2.5× slower.

- **Status (2026-12-03):** the case builder, the benchmark runner (resumable, with manifest checks
  and traces), the statistics, the report generator and the review sheet are implemented and tested
  without the pod, including an end-to-end run with a fake model in the Docker sandbox
  (`src/evaluation/{build_agent_cases,agent_cases,agent_benchmark,agent_report,agent_stats,review_sheet}.py`).
  Set R's oracle is requests' whole offline suite: the original 5 test files never execute 9 of
  the 18 targets (`reports/oracle_strength.md`). The model runs, sets C and E (their
  characterization suites need the model) and the human review are still to do; see README_RUN §10.

### 8.5 Order of work
0. **Platform checks:** pod disk, VRAM and prefix-cache metrics; the tunnel; Docker in WSL.
1. **LLM client and RunPod scripts.**
2. **Re-baseline** the current single agent on the 14B model.
3. **Docker sandbox.**
4. **Characterization tests.**
5. **Graph summary, external-caller check, orchestrator (with debate) and API.**
6. **Benchmark**, statistics and the decision.
7. **Docs.**

The core is steps 0–3, 5 and 6 on the `requests` set.

---

## 9. Engineering workflow ✅

**Where things run**
- Everything runs **inside WSL2 Ubuntu**:
  `/mnt/c/Users/Muddassir/Desktop/FYP/__NODUS` with `venv/bin/python` (CPython 3.13).
- The GPU is the RTX 5060 (8 GB) locally; the A40 on RunPod is for Iteration 2's LLM only.

**Tests and lint**
- Tests: `CUDA_VISIBLE_DEVICES= python -m pytest -q`. `pytest.ini` limits collection to `tests/`,
  because `data/raw/` holds the corpus's own test suites.
- Lint: `flake8 --select=F,E9`.
- **UI changes:** checked with a headless-Chrome walkthrough of the dashboard (no JavaScript errors
  allowed) in addition to the API tests.

**Git**
- Work on a branch (currently `post-audit-rerun`).
- Commit and push from **WSL git**, where the GitHub SSH key lives; merge into `main` by fast-forward.
- Never commit `data/workspaces/` (user projects), secrets (pod address, API keys) or large data.

**Rules learned the hard way**
- Never edit `run_pipeline.sh` (or any script) while it is running; bash reads it while executing.
- In `wsl bash -c`, `pkill -f` matches its own wrapper. Find the PID with `ps` + `awk`, then `kill`.
- Treat downloaded or cloned code as untrusted:
  - keep it in its own directory;
  - run Python that reads it with `-I`;
  - in Iteration 2, run its tests only in the Docker sandbox.

**Documentation upkeep**
- After every milestone, update `NODUS_PROJECT_CONTEXT.md` (§8 results, §9 status, §10 roadmap)
  and `README_RUN.md` (commands).
- Thesis numbers come only from the current artifacts. The old Phase-4 numbers in `main.tex` must
  be replaced before the final defense.

---

## 10. Project scope vs delivery

How each feature of the registered project scope is covered. The scope's Security agent is replaced
by the Evaluator agent.

| Scope feature | Status | How / where | Iteration |
|---|---|---|---|
| GitHub & manual ingestion | ✅ partly | upload, zip and public GitHub clone (§4). "Synchronizes / monitors" means a re-sync button; air-gapped use means the local Ollama backend | re-sync: 3 |
| CPG parsing | ✅ | Python-native builder (default) + Joern (§2) | done |
| Multi-agent collaboration & debate (Architect, Programmer, Evaluator) | 🔜 | plan → critique/revise debate → write → evaluate → repair (§8.3), each step measured (§8.4) | 2 |
| Categorized issue dashboard (Extra / Missing / Messy / Security) | ✅ partly | today: hard to follow, design, repeated, unused. Extra = repeated + unused; Messy = hard to follow + design; Missing (Pylint subset) and Security (Bandit) to be added, static rules only | 3 |
| Autonomous refactoring that avoids breaking hidden dependencies | 🔜 | entity-scoped edits, plus the Evaluator's check of callers in other files (§8.3) | 2 |
| Automated test generation & verification | 🔜 | characterization tests + project tests in the Docker sandbox. Behaviour is *empirically* verified, not proven | 2 |
| Automated pull requests | ⏳ | branch + commit + GitHub API, with the verification report as the PR body (needs a token with write access) | 3 |
| Graph-based context compression (HCGS) | 🔜 | repository / file / entity summary (§8.2); entity level exists today | 2 |
| Cost optimization (trajectory reduction, prefix caching) | 🔜 | repair prompts carry only the last attempt; vLLM prefix caching with cache-friendly prompt layout; hit rate measured | 2 |
| Self-healing CI/CD | ⏳ | minimal version: a GitHub Action running the static analysis + GNN (CPU) on each PR, commenting and failing on new serious problems; patches stay manual | 4 |
| SaaS platform, "large-scale" | ⏳ | local web app today. The thesis says *repository-level*; confirm the wording with the supervisor | 4 / wording now |

---

## 11. Roadmap at a glance

| Stage | Content | Status |
|---|---|---|
| Phases 1–4 | corpus, Auto-Oracle, CPGs, NodusGNN, API, compression | ✅ |
| Post-audit overhaul | leak-free splits, anchor labels, baselines, entity metrics, repo holdout, Joern full corpus, design rules, scoped refactoring, patch verification | ✅ |
| Dashboard rebuild | non-technical UI, projects from file/zip/GitHub, graphs, compare, report | ✅ |
| Iteration 2 | remote vLLM, Docker sandbox, characterization tests, HCGS, external-caller check, Architect/Programmer/Evaluator with debate, prefix caching, ablation benchmark | 🔜 |
| Iteration 3 | pull requests, Missing/Security categories, GitHub re-sync; optional heterogeneous-model debate (if Iteration 2 shows the agents help) | ⏳ |
| Iteration 4 | minimal CI/CD action, RefactorBench / BugsInPy / SWE-bench subsets, deployment | ⏳ |
| Final thesis | `main.tex` rewritten with current numbers and honest limitations | ⏳ |
