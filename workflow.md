# Nodus — Project Workflow

How Nodus works from start to finish:

- §2 how the model is built from raw repositories (offline);
- §3–§6 how a user's code flows through the system (online);
- §7 how results are measured;
- §8 Iteration 2: remote LLM, Docker sandbox, multi-agent pipeline and its ablation benchmark;
- §9 the day-to-day engineering workflow;
- §10 how the registered project scope maps to what is delivered, and when.

Commands, paths and environment variables are in `README_RUN.md`. Measured results are in
`NODUS_PROJECT_CONTEXT.md` §8, and the Iteration 2 spec is `instructions/instructions_iteration_2.md`.
The Iteration 2 benchmark is explained in plain terms in `reports/agent_benchmark_summary.md`.

Status markers: ✅ implemented and measured · ⏳ later (Iteration 3–4).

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
                                                  scope target ─► compressed context ─► LLM (vLLM or Ollama)
                                                             │   (optional: Architect plan + debate)
                                                             ▼
                                                  verification (interface, callers, smells,
                                                  behaviour in Docker) ─► repair
                                                             │
                                                             ▼
                                                  compare old/new ─► accept / restore
 EVALUATION: baselines, held-out test/expert splits, repo holdout, token benchmark,
             refactoring benchmark (✅) ─► Iteration 2 ablation benchmark (✅) ─► thesis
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
   `NODUS_DEVICE=cpu`). It also creates the LLM clients (`src/agents/llm_client.py`):
   `NODUS_LLM_BACKEND=openai` for vLLM on the RunPod pod (Qwen3.8-27B-FP8, through the SSH tunnel
   on `127.0.0.1:8001`), or `ollama` for local development (`qwen2.5-coder:7b-instruct-q4_K_M`).
   The project store is created, and each project's saved `ai.json` (the GNN's per-file findings) is
   reloaded.
3. `/health` reports:
   - the checkpoint (epoch, backend, threshold, held-out metrics);
   - whether the GNN or the heuristic detector is active;
   - the LLM backend, model and reachability, and whether the Docker sandbox is available
     (`/health/ready` returns 503 unless both are);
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

## 5. Online: refactoring one smell ✅ (single agent by default)

This is triggered by "Fix with AI" in the dashboard, or by calling `POST /refactor-smell` directly.
Since Iteration 2 the request runs through the orchestrator (`src/agents/orchestrator.py`).
`pipeline=single` (the default) keeps the Iteration 1 prompts; `pipeline=agents` adds the
Architect plan, the debate and the patch review (§8.3).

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
4. **Generate.** The prompt holds the findings, compressed context, target code and outline. It goes
   to vLLM or Ollama through the same client.
   - The context and output budget are sized per prompt.
   - Output cut off at the limit is never applied.
5. **Splice** the returned definition back into the module; imports are merged.
6. **Verify** (the Evaluator's deterministic checks, `src/api/verification.py` + `src/agents/`):
   - syntax, and "no change" (an AST-identical answer is not a fix);
   - interface: no public name removed, no incompatible signature;
   - callers in other files of the project still resolve and still match the new signature;
   - smell delta: resolved / remaining / introduced, per entity, using the oracle rules + design rules;
   - behaviour (`behaviour=tests|characterization|auto|none`; the dashboard sends `auto`): the
     project's own tests (`NODUS_TEST_CMD`, or the tests found in an uploaded project), or
     characterization tests generated from the original when there are none. Uploaded code is only
     ever run in the Docker sandbox (no network, read-only workspace, 2 CPUs, 2 GB).
7. **Repair.** If verification fails and `repair_attempts > 0`, re-prompt with the problems of the
   last attempt only.
8. **Decide.** The response carries a status: *improved* (a target smell removed), *verified*,
   *safe* (behaviour, interface and callers kept), *unverified* (not tested), *rejected*,
   *no_change*. `require_verified=true` turns anything below *verified* into 422 (nothing written).
9. **Compare and apply** (dashboard Compare tab, `POST /api/compare`):
   - old and new side by side, with the analytics of both and the verifier's checks; a confirmation
     is asked before using a version below *verified* ("Not tested" when behaviour was not checked);
   - "use the new version" writes atomically and keeps the original;
   - "restore" brings back the original;
   - outside the dashboard: `/apply-refactor` and `/revert-file` (backups in `<root> - Copy/`).

Measured on `requests` (context §8): with the 7B model, 11 of 17 patches were verified (median
48 s). Re-run on Qwen3.8-27B (Iteration 2 step 2): 17 of 18 targets produced a patch, 8 were
verified, median 75 s. The Iteration 1 oracle (5 test files) turned out to miss half the targets
(§7), so these numbers overstate how well behaviour was checked.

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
| Are the patches any good? | 18 GNN targets in `requests`, real LLM, 5 test files before/after | `src/evaluation/evaluate_refactoring.py` | `reports/refactoring_benchmark.md`, `refactoring_benchmark_qwen38_27b.md` |
| Does the Docker sandbox give the same verdicts? | 18 targets x (neutral rewrite, every function raises), Docker vs subprocess | `src/evaluation/sandbox_parity.py` | `reports/sandbox_parity.md` (36/36 agree) |
| Do the tests actually check the target? | the same variants under the 5-file and the whole offline suite | `src/evaluation/oracle_strength.py` | `reports/oracle_strength.md` (5 files miss 9/18) |
| Do the graph summary and the agents help? | 76 frozen cases x 6 conditions, paired statistics (§8.4) | `src/evaluation/agent_benchmark.py` | `reports/agent_benchmark.md` |
| Is *improved* really better code? | blinded ratings of B3 / S3 / F3 patches by both team members | `src/evaluation/review_sheet.py` | `reports/review/` (pending) |

**Rule:** reports and figures are generated from the JSON artifacts, never typed by hand.

---

## 8. Iteration 2 workflow ✅ (spec: `instructions/instructions_iteration_2.md`)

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
- **Status (2026-12-04):** implemented, tested, and measured on the pod: Docker sandbox,
  characterization, external-caller check, HCGS, orchestrator and API.
  Modules: `src/sandbox/`, `src/agents/{graph_summary,orchestrator,behaviour,prompts,schemas}.py`.
  The §5.6 benchmark kept `single` as the default of `/refactor-smell` (see §8.4); `agents` stays
  available through `pipeline=agents` and `/agents/refactor`.

### 8.4 Ablation benchmark
**Cases** (frozen in `data/eval/agent_cases.json`), pure-Python only, 76 in total:
- R: 12 `requests` targets (its whole offline test suite);
- C: 60 `django` / `BeautifulSoup4` targets (characterization tests); 17 from the django test
  split and BeautifulSoup4, 43 added with `build_agent_cases.py --extend C` from django's
  training and validation files, because the test split ran out of eligible targets;
- E: 4 classes of the expert set (characterization tests); the Python expert split has only 7.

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
- the case file is frozen with a SHA-256 hash, and each result records the hash of its own case, so
  growing the case file keeps the results of unchanged cases;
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

- **Status (2026-12-04):** run on the pod (Qwen3.8-27B-FP8, vLLM 0.28.0). 76 cases (R 12, C 60,
  E 4), all six conditions at seed 0, SN with N = 7, and S3/F3 repeated with seeds 1 and 2 on 30
  cases. Report: `reports/agent_benchmark.md` (generated from the records only).
  - **No comparison is significant after Holm.** Improved: B3 30.3%, S3 26.3%, A3 31.6%,
    D3 27.6%, F3 28.9%, SN 27.6% (76 paired cases detect differences of roughly 12-15 points).
  - The graph summary did not raise the improved rate (S3 vs B3 -3.9 points, n.s.); the repair
    loop is the largest effect (S3 vs its own first attempt +7.9 points, p = 0.03, 0.22 after
    Holm); the patch review rejects 17.6% of patches that pass every deterministic check, which
    lowers *verified* (F3 55.3% vs D3 64.5%) without raising *improved*.
  - The commonest failure is a new smell in an extracted helper (Long Parameter List, Feature
    Envy), not broken behaviour.
  - **Decision (§5.6): `single` stays the default**, because criterion 1 fails (F3 does not beat
    S3). The human review (criterion 2) is still reported, but cannot change the decision.
  - Deviations from the spec (76 instead of ~108 cases, set C drawn partly from django's
    training files, set E limited to the 4 eligible expert classes, set R on requests' whole
    offline suite): README_RUN §10.

### 8.5 Order of work (all done)
0. ✅ **Platform checks:** pod disk, VRAM and prefix-cache metrics; the tunnel; Docker in WSL.
1. ✅ **LLM client and RunPod scripts.**
2. ✅ **Re-baseline** the current single agent on the new model (Qwen3.8-27B-FP8; the go/no-go passed).
3. ✅ **Docker sandbox.**
4. ✅ **Characterization tests.**
5. ✅ **Graph summary, external-caller check, orchestrator (with debate) and API.**
6. ✅ **Benchmark**, statistics and the decision (human review still to be rated).
7. ✅ **Docs.**

The core was steps 0–3, 5 and 6 on the `requests` set; sets C and E were the extension.

---

## 9. Engineering workflow ✅

**Where things run**
- Everything runs **inside WSL2 Ubuntu**:
  `/mnt/c/Users/Muddassir/Desktop/FYP/__NODUS` with `venv/bin/python` (CPython 3.13).
- The GPU is the RTX 5060 (8 GB) locally; the A40 on RunPod serves the LLM only. Everything else,
  including the Docker sandbox and all benchmark records, stays on the laptop. Stop the pod when
  a run is over: it bills while it is up, and its disk is wiped on stop.

**Tests and lint**
- Tests: `CUDA_VISIBLE_DEVICES= python -m pytest -q`. `pytest.ini` limits collection to `tests/`,
  because `data/raw/` holds the corpus's own test suites. Docker tests skip when Docker is absent;
  `NODUS_REQUIRE_DOCKER=1` turns a skip into a failure (use it before a commit).
- Lint: `flake8 --select=F,E9`.
- **UI changes:** checked with a headless-Chrome walkthrough of the dashboard (no JavaScript errors
  allowed) in addition to the API tests.

**Git**
- Work on a branch (currently `iteration-2`).
- Commit and push from **WSL git**, where the GitHub SSH key lives; merge into `main` by fast-forward.
- Never commit `data/workspaces/` (user projects), secrets (pod address, API keys) or large data.
  The benchmark's records, traces and LLM cache (~150 MB) and the review key are git-ignored:
  back them up separately.

**Rules learned the hard way**
- Never edit `run_pipeline.sh` (or any script) while it is running; bash reads it while executing.
- In `wsl bash -c`, `pkill -f` matches its own wrapper. Use a bracket pattern
  (`pkill -f "[a]gent_benchmark"`) or find the PID with `ps` + `awk`, then `kill`.
- To change a long run's settings, start a new script and stop the old run; the benchmark resumes
  from its records, and the LLM cache replays finished calls.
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
| Multi-agent collaboration & debate (Architect, Programmer, Evaluator) | ✅ | plan → critique/revise debate → write → evaluate → repair (§8.3), each step measured (§8.4); not the default, because it did not beat the single agent | 2 |
| Categorized issue dashboard (Extra / Missing / Messy / Security) | ✅ partly | today: hard to follow, design, repeated, unused. Extra = repeated + unused; Messy = hard to follow + design; Missing (Pylint subset) and Security (Bandit) to be added, static rules only | 3 |
| Autonomous refactoring that avoids breaking hidden dependencies | ✅ | entity-scoped edits, plus the Evaluator's check of callers in other files (§8.3) | 2 |
| Automated test generation & verification | ✅ | characterization tests + project tests in the Docker sandbox. Behaviour is *empirically* verified, not proven | 2 |
| Automated pull requests | ⏳ | branch + commit + GitHub API, with the verification report as the PR body (needs a token with write access) | 3 |
| Graph-based context compression (HCGS) | ✅ | repository / file / entity summary (§8.2); measured: it did not raise the improved rate (§8.4) | 2 |
| Cost optimization (trajectory reduction, prefix caching) | ✅ | repair prompts carry only the last attempt; vLLM prefix caching with cache-friendly prompt layout; prompt-cache hit rate 55-71% per condition (§8.4) | 2 |
| Self-healing CI/CD | ⏳ | minimal version: a GitHub Action running the static analysis + GNN (CPU) on each PR, commenting and failing on new serious problems; patches stay manual | 4 |
| SaaS platform, "large-scale" | ⏳ | local web app today. The thesis says *repository-level*; confirm the wording with the supervisor | 4 / wording now |

---

## 11. Roadmap at a glance

| Stage | Content | Status |
|---|---|---|
| Phases 1–4 | corpus, Auto-Oracle, CPGs, NodusGNN, API, compression | ✅ |
| Post-audit overhaul | leak-free splits, anchor labels, baselines, entity metrics, repo holdout, Joern full corpus, design rules, scoped refactoring, patch verification | ✅ |
| Dashboard rebuild | non-technical UI, projects from file/zip/GitHub, graphs, compare, report | ✅ |
| Iteration 2 | remote vLLM, Docker sandbox, characterization tests, HCGS, external-caller check, Architect/Programmer/Evaluator with debate, prefix caching, ablation benchmark | ✅ (human review pending) |
| Iteration 3 | pull requests, Missing/Security categories, GitHub re-sync. The heterogeneous-model debate is not justified by Iteration 2 (the agents did not help) | ⏳ |
| Iteration 4 | minimal CI/CD action, RefactorBench / BugsInPy / SWE-bench subsets, deployment | ⏳ |
| Final thesis | `main.tex` rewritten with current numbers and honest limitations | ⏳ |
