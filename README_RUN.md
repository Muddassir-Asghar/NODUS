# Nodus - Setup & Run Guide

All commands run **inside WSL2 Ubuntu** from the project root
(`/mnt/c/Users/Muddassir/Desktop/FYP/__NODUS`) with `source venv/bin/activate`.

---

## 1. Environment

```bash
./setup.sh                                   # venv, requirements, Joern v4.0.653
# or manually:
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt              # pinned, verified versions
pip install -r requirements-dev.txt          # + pytest / httpx
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
```

| Service | Device | Budget |
| --- | --- | --- |
| Ollama `qwen2.5-coder:7b-instruct-q4_K_M` | GPU | ~4.5 GB VRAM + KV cache (num_ctx sized per request, max 16k) |
| NodusGNN inference | GPU or CPU (`NODUS_DEVICE=cpu`) | ~150 MB |
| CPG builder, compression, oracles | CPU | 0 |

## 2. Tests (CPU only)

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q        # pytest.ini restricts collection to tests/
```

Do not point pytest at the project root without `pytest.ini`: `data/raw/` holds the cloned corpus
(django, numpy, ...) and pytest would try to collect their own test suites.

The Docker sandbox tests (and the Joern tests) skip when Docker (Joern) is missing; `pytest.ini`
lists every skipped test with its reason. Before reporting results, run with
`NODUS_REQUIRE_DOCKER=1`: the run then fails instead of skipping the sandbox tests.

## 3. Dashboard + API

```bash
./run_nodus            # starts ollama if needed, binds 127.0.0.1:8000
```

* Dashboard `http://localhost:8000/` · Swagger `http://localhost:8000/docs` · Health `http://localhost:8000/health`
* `/health` reports the graph pipeline the checkpoint was trained with (`python`, `joern`, or
  `legacy_v1` for the Phase-4 checkpoint), its held-out metrics, and any warnings.
* Every analysis response carries `detector` (`gnn` or `heuristic`) and `warnings`.

### The dashboard (`src/api/static/`, plain ES modules, no build step)

Written for non-technical readers; every term has a plain explanation (? button, top right).

| Tab | What it shows |
| --- | --- |
| Start | upload a `.py` file or a `.zip` project (drag and drop), connect a public GitHub repository (`https://github.com/owner/repo[/tree/branch]`), or open the demo; earlier projects |
| Overview | health score 0–100 with grade A–F, problems by type (hard to follow, design problems, repeated code, unused code) and by seriousness, "fix these first", files table, repeated-code groups, unused code, most complex functions |
| Code | file tree, highlighted source with problem lines marked, plain-language cards (why it matters, how to fix), filters, "Fix with AI" |
| Graphs | how files connect (import cycles in red), who calls what, class family tree, inside a file (CPG coloured by the GNN's suspicion); search, layouts, save as PNG |
| Compare | old and new version side by side with the analytics of both (health, problems fixed / new, complexity, maintainability), the patch verifier's safety checks for AI fixes, "use the new version" / restore original / download |
| Report | printable summary (print or save as PDF), JSON export, code download |

Projects live in `data/workspaces/<id>/` (`files/` current, `original/` as uploaded; set
`NODUS_PROJECTS_DIR` to move them). Only `.py` files are kept; zip entries with `..`, absolute
paths or symlinks are dropped; GitHub repositories are shallow-cloned (`git clone --depth 1`,
public only, 3 min limit). Static analysis (`src/api/projects.py`) is pure AST and runs on upload;
the GNN then reviews each file in the background and the dashboard updates as results arrive.
Its findings are saved to `ai.json` (tied to each file's content hash), so they survive a server
restart; an interrupted review resumes when the project is opened. Generated code (`*_pb2.py`,
`*_pb2_grpc.py`, or a `DO NOT EDIT` / `@generated` header) is shown and graphed but not graded.
Size, parameter-count and complexity smells are measured exactly by the rules, so the model can
only confirm them, never add them on its own.
AI-only findings are capped at "worth a look" because the model agrees only moderately with
human-labelled smells (§5); a rule-based finding the model confirms keeps its severity and shows
the model's confidence. Comparisons analyse both versions inside the project (same checks as the
Overview), so the numbers match.

Project API: `GET/POST /api/projects[/upload|/github|/sample]`, `GET /api/projects/{id}[/file|/original|/graph|/structure|/download|/status]`,
`POST /api/projects/{id}/files|restore`, `DELETE /api/projects/{id}`, `POST /api/compare`.

Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `NODUS_HOST` | `127.0.0.1` | bind address (the API writes files - keep it on loopback) |
| `NODUS_WORKSPACE_ROOTS` | `samples` | comma-separated dirs the API may write to; backups in `<root> - Copy/` |
| `NODUS_CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | allowed browser origins (others get 403 on POST) |
| `NODUS_DEVICE` | auto | `cpu` forces CPU inference |
| `NODUS_WEIGHTS` / `NODUS_EMBEDDER` | `src/gnn/weights/...` | alternative checkpoint / embedder |

Refactoring safety: the LLM answer is only accepted if it is complete (not cut off at the
generation limit) and compiles; otherwise the endpoint returns 422 and nothing is written.
Writes are atomic; the pristine original is backed up once.

## 4. Rebuilding the corpus and retraining

```bash
./run_pipeline.sh --to 6                        # CPU: remap labels, build CPGs, label, embed, baselines
./run_pipeline.sh --from 7 --seeds "42 43 44"   # GPU: train 3 seeds, then report
```

| Step | What | Notes |
| --- | --- | --- |
| 1 fetch | clone repos, write `data/raw/repos.lock.json` | `fetch_repo.py --from-lock` reproduces the exact corpus; `--pysmell-subjects all` checks out PySmell's subjects at their release tags |
| 2 oracle | `auto_oracle.py --remap` (seconds) or `--oracle full` (re-run tools, ~1-2 h) | chunked parallel tool runs, per-repo cache in `data/labels/.oracle_cache/` (`--no-resume` to ignore); canonical taxonomy in `src/common/smells.py`; hygiene findings never become positives; `--design-labels` also adds the rule-based design smells (`src/data_prep/design_rules.py`), otherwise step 2 removes them |
| 3 graphs | `graph_converter.py --backend python --workers N` (default) or `--backend joern` | both emit the schema in `src/common/cpg_schema.py`; the converter refuses to add graphs to a directory of the other backend; tests/migrations skipped unless `--include-tests`; Joern: see below |
| 4 labels | `label_mapper.py --split-mode graph` (default) or `repo --test-repos scipy` | anchor labels by default (`--label-mode containment` for the old projection); train/val/test by file or repository; SmellyCodeDataset = expert test split; logs why label files match no graph |
| 5 embed | TF-IDF/SVD fit on training files only | |
| 6 baselines | prior, type prior, size rule, logistic regression, MLP | `reports/baselines.md` |
| 7 train | `train.py` per seed; threshold from val; test + expert evaluated once | `src/gnn/weights/eval_results_seed*.json` |
| 8 report | `evaluate_pipeline.py`, `generate_report_artifacts.py` | token counts exact only with the Qwen tokenizer (see `requirements-dev.txt`) |

The first schema-v2 run moves the Phase-4 graphs to `data/_phase4_legacy/` and the Phase-4
weights to `src/gnn/weights/phase4_legacy/`; the API keeps serving the Phase-4 checkpoint with
its own embedder until a new `best_model.pth` exists.

All tools share one path convention (`src/common/corpus.py`): a label or graph is keyed by its
path relative to `data/raw`, lower-cased for matching.

### Joern backend

```bash
./run_pipeline.sh --from 3 --to 7 --backend joern --run-name joern --seeds "42 43 44"
```

`cpg_extractor.py` groups the files of each repository into batches (`--batch-lines 15000`),
runs one `joern-parse` per batch (pysrc2cpg + control-flow + data-flow layers) and one
`joern --script src/data_prep/joern_export.sc`, which writes each file's own nodes and the
relations between them to `data/cpg_json/<repo>/<slug>/export.json` (about 20x smaller than
`joern-export --format=graphson`). A failing batch is split in half and retried; the run resumes
where it stopped. `graph_converter.py --backend joern` then maps Joern's Python definition model
onto the one the labels use (`normalize_joern_definitions`: one METHOD per function, one
TYPE_DECL per class spanning its body; synthetic `<meta>` / `<fakeNew>` / `<metaClassAdapter>`
definitions, function-type TYPE_DECLs and unpositioned stubs removed; decorated definitions start
at their first decorator). On requests, tornado, BeautifulSoup4, PySmell and SmellyCodeDataset
all 2,093 definitions get the same start line as with the Python backend. Joern also parses
Python-2 files; they are skipped, as with the Python backend, and a file the Joern frontend cannot
parse (only its FILE node is exported) is skipped too. Resources: 4 workers x 2.5 GB heap
(`--joern-workers`, `--joern-heap`), staging in `$TMPDIR` on the Linux filesystem.

Full corpus (2026-11-22): 5,440 files / 1.6M lines extracted in **20 min**, 0 failures, 2.7 GB of
exports; 5,287 graphs (the Python backend's 5,288 minus `pysmell@nltk/nltk/app/wordnet_app.py`, which
pysrc2cpg cannot parse); identical splits; every anchor label found (`anchor_missing` 0).
Joern graphs have 1.85x more nodes (median) than the Python-native ones.

| Graph split, 3 seeds | Node test AUC / AP | Entity test AUC / AP | Expert entity AUC / AP | min / seed |
| --- | --- | --- | --- | --- |
| NodusGNN, **Python backend** (served) | **0.947 / 0.631** | **0.952 / 0.924** | **0.604 / 0.834** | 35 |
| NodusGNN, Joern backend | 0.936 / 0.559 | 0.940 / 0.907 | 0.581 / 0.811 | 44 |
| MLP on Joern graphs | 0.742 / 0.195 | 0.894 / 0.859 | 0.469 / 0.786 | - |

The graph's advantage over the non-graph baselines holds on Joern's CPG as well, so it does not
depend on our own graph builder; the Python-native backend is slightly better and faster and stays the
default. Tables: `reports/runs/joern/`, `src/gnn/weights/runs/joern/`.

### Isolated experiment runs

```bash
# whole repositories held out: scipy (+ its PySmell releases) = test, ipython = val
./run_pipeline.sh --from 4 --to 7 --run-name repo_holdout --seeds "42 43 44" \
    --split-mode repo --test-repos scipy --val-repos ipython
```

`--run-name NAME` writes to `data/runs/NAME/`, `src/gnn/weights/runs/NAME/` and `reports/runs/NAME/`
and never touches the served checkpoint (step 8 is skipped). Other tools:

* `train.py --eval-only` re-scores existing checkpoints with the current metric code (no training).
* `label_mapper.py --relabel-dir DIR --relabel-splits expert` re-labels already-built graphs in place.

## 5. Current results (2026-11-21, 3 seeds, mean ± std)

Two levels are reported. **Node** = every CPG node. **Entity** = per function/class
(entity label = any node positive, score = max node probability, own threshold from val); this is
the level a refactoring tool acts on. *Learnable* drops entities whose only smells are types with
fewer than 200 training positives (mostly design smells such as Shotgun Surgery, Feature Envy).

**Graph split** (files of the same repos in train and test; served checkpoint)

| Model | Node test AUC / AP | Entity test AUC / AP | Expert entity (learnable) AUC / AP |
| --- | --- | --- | --- |
| prior | 0.500 / 0.047 | 0.500 / 0.326 | 0.500 / 0.507 |
| size rule | 0.553 / 0.139 | 0.834 / 0.818 | **0.916 / 0.890** |
| MLP (same features, no graph) | 0.797 / 0.287 | 0.915 / 0.877 | 0.728 / 0.761 |
| **NodusGNN** | **0.947 / 0.631** | **0.952 / 0.924** (F1 0.831) | 0.814 / 0.793 |

**Repo holdout** (scipy never seen in training; `reports/runs/repo_holdout/`)

| Model | Node test AUC / AP | Entity test AUC / AP | Expert entity (learnable) AUC / AP |
| --- | --- | --- | --- |
| prior | 0.500 / 0.036 | 0.500 / 0.333 | 0.500 / 0.507 |
| size rule | 0.560 / 0.148 | 0.915 / 0.909 | **0.916 / 0.890** |
| MLP | 0.794 / 0.259 | 0.935 / 0.917 | 0.731 / 0.757 |
| **NodusGNN** | **0.943 ± 0.003 / 0.501 ± 0.028** | **0.947 ± 0.008 / 0.918 ± 0.013** (F1 0.809) | 0.777 ± 0.022 / 0.760 ± 0.027 |

Reading the tables:

* The graph matters most at node level (localising the smelly statements: AP 0.50 vs 0.26 for the
  MLP on an unseen repository). At function/class level a per-node MLP and even a size rule are
  close behind, because most oracle smells (Long Method, Large Class, Complex Method) are size-driven.
* The expert split (14 hand-labelled SmellyCodeDataset files, 310 entities, 77% positive) does not
  transfer: the size rule beats the GNN there, and at the val threshold the GNN recalls only
  9-12% of expert entities (22-26% of the learnable ones). Expert node-level AUC is not meaningful
  (positives are only definition nodes).
* Rule-based design-smell labels do not fix this. `--run-name design_rules --design-labels`
  (graph split, 7,288 rule findings: Data Clumps, Shotgun Surgery, Feature Envy, ...; fixed
  literature thresholds) learns the rules on rule-labelled test data (type AP Data Clumps 0.66,
  Shotgun Surgery 0.31, Feature Envy 0.14), but the expert entity AUC / AP is 0.56 / 0.82 against
  0.60 / 0.83 for the served model, and design-type APs on the expert files stay at 0.02-0.16.
  The checkpoint is not served; the rules are used for patch verification (§7) instead.

Full tables: `reports/baselines.md`, `reports/evaluation_report.md`,
`src/gnn/weights/[runs/repo_holdout/]eval_results_seed*.json`.

## 6. LLM context and scoped refactoring

`/refactor-smell` takes `scope` = `auto` (default) | `entity` | `file`. In `auto`, a module with
>= 120 lines whose flagged function/class is <= 60% of the file is refactored **entity-scoped**:
the prompt holds only that top-level definition, a valid-Python outline of the rest of the module,
the compact CPG context and the findings; the answer is spliced back (new imports hoisted) and the
whole file is compile-checked. Otherwise the whole file is sent. The server always builds the CPG
context itself (one line per node, edges grouped by relation, about 3.5x smaller than YAML); a
client-supplied `compressed_graph_context` is ignored. `llm_metrics.scope` reports what was done.
The graph context is capped at half the size of the code being rewritten (`CONTEXT_SHARE` in
`main_api.py`): flagged nodes first, then by smell probability, edges only between kept nodes.

Prompt tokens (real Qwen tokenizer), 40 test-split corpus files spread over sizes:

| File size (lines) | Whole-file prompt / raw | Scoped prompt / raw | Scoped output / whole-module output |
| --- | --- | --- | --- |
| < 120 | 1.56 | 1.56 (file scope) | 1.00 |
| 120-300 | 1.76 | 1.50 | 0.82 |
| 300-800 | 1.74 | 0.97 | 0.39 |
| >= 800 | 1.37 | 0.45 | 0.31 |
| all 40 | +36% | **−1%** | −34% |

NODUS still adds tokens on small files (the graph context and findings cost about half the raw
prompt), breaks even overall with scoping, and saves input and output tokens on large files.

## 7. Patch verification and repair

Every `/refactor-smell` answer is verified (`src/api/verification.py`) and the result is returned
as `verification`:

* **interface**: public functions/classes/methods must survive with call-compatible signatures;
* **smells**: the oracle's metric rules and the design rules run before and after; resolved /
  remaining / introduced smells (a renamed target counts as unresolved);
* **tests** (optional): start the server with `NODUS_TEST_CMD="python -m pytest -q -x"` (and
  `NODUS_TEST_ROOT` if the tests live outside the workspace root). The command runs in a temporary
  copy, once with the original and once with the patch; pass -> fail is a regression. The command
  is read only from the server environment, never from a request.

When verification fails, the model is re-prompted with the problems (removed names, failing test
output), `repair_attempts` times (default 1); the candidate with the fewest problems is returned.
`require_verified=true` turns any remaining problem into a 422 with nothing written.

End-to-end benchmark (`python src/evaluation/evaluate_refactoring.py`, real GNN + Qwen on
`data/raw/requests`, behaviour = its ~250 offline unit tests; `reports/refactoring_benchmark.md`):

| Flagged targets | Accepted | Unchanged | Verified (1st try + repaired) | Still failing (flagged / refused) | Target smell fully resolved | Median latency |
| --- | --- | --- | --- | --- | --- | --- |
| 18 | 17 (1 too large: 413) | 2 | **11** (9 + 2) | 4: 3 test regressions (one renamed the public auth classes), 1 removed public methods | 4 of 9 | 48 s |

6 first attempts failed verification; the repair round fixed 2. Without verification all 6 would
have been applied silently. The model is also conservative: many verified patches leave the
target's metric smells in place.

Live check (real GNN + Qwen, `apply_to_file=false`): for `requests/sessions.py` (921 lines) and
`requests/utils.py` (1,156 lines), `scope=auto` refactored `SessionRedirectMixin` / `super_len`
in 46 s / 19 s (7.4k / 6.1k prompt tokens), and the spliced file compiled. `scope=file` was
refused with 413 (12-13k prompt + 6k output > 16k context). Without scoping these files cannot
be refactored locally at all.

## 8. Remote LLM on RunPod (Iteration 2, step 0/1)

The 27B model runs on a RunPod A40 (48 GB) with vLLM. The laptop reaches it through an SSH tunnel:
laptop `127.0.0.1:8001` -> pod `127.0.0.1:18001`. On the pod, port 8001 belongs to the RunPod
template's nginx. The server never listens on a public port.

```bash
# once: pod address from the Connect panel ("SSH over exposed TCP"), kept out of the repo
printf 'export RUNPOD_SSH_HOST=<ip>\nexport RUNPOD_SSH_PORT=<port>\n' > ~/.nodus_runpod; chmod 600 ~/.nodus_runpod
source ~/.nodus_runpod
SSH="-P $RUNPOD_SSH_PORT -i ~/.ssh/id_ed25519_runpod"

# every pod start (the container disk is wiped on stop, so this reinstalls, re-downloads and recompiles)
scp $SSH scripts/runpod/setup_vllm.sh root@$RUNPOD_SSH_HOST:/root/
ssh -p $RUNPOD_SSH_PORT -i ~/.ssh/id_ed25519_runpod root@$RUNPOD_SSH_HOST 'bash /root/setup_vllm.sh'

# laptop
scripts/runpod/tunnel.sh &                                            # Ctrl+C / kill closes it
NODUS_LLM_BACKEND=openai venv/bin/python -m scripts.runpod.smoke_test  # step-0 go/no-go checks
NODUS_LLM_BACKEND=openai venv/bin/python -m uvicorn src.api.main_api:app --port 8000
```

Without `NODUS_LLM_BACKEND=openai`, the API keeps using local Ollama as before.

Served command (`setup_vllm.sh` builds it):

```text
vllm serve Qwen/Qwen3.8-27B-FP8 --host 127.0.0.1 --port 18001 --served-model-name nodus-coder
  --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching
  --enable-prompt-tokens-details --language-model-only --mamba-cache-mode align --max-num-seqs 16
```

Each Qwen3.x flag fixes a start-up failure seen on vLLM 0.28.0:

| Flag | Without it |
| --- | --- |
| `--language-model-only` | start-up profiles a dummy image through the vision tower and fails (`Found 1 <\|image_pad\|> tokens ... but no images`) |
| `--mamba-cache-mode align` | prefix caching cannot reuse the recurrent state of shared prefixes |
| `--max-num-seqs 16` | `max_num_seqs (256) exceeds available Mamba cache blocks (202)` |
| `ninja` on `PATH` | warm-up JIT compilation fails (`No such file or directory: 'ninja'`) |

Step-0 results (2026-12-02, A40 48 GB, vLLM 0.28.0, Qwen3.8-27B-FP8):

| Check | Result |
| --- | --- |
| Disk (container, 50 GB) | 38 GB used after install + download (model cache 29 GB) |
| VRAM | weights 28.0 GiB; KV cache 9.2 GiB = 131,072 tokens (4.0x 32k requests); 38.8 / 46.1 GiB in use |
| Load time | weights 6 s; ready 227 s after launch (torch.compile 65 s + warm-up 100 s; the compile cache is on the container disk, so a fresh pod pays this again) |
| Thinking off | `chat_template_kwargs.enable_thinking=false` -> no reasoning text |
| JSON schema | `response_format` json_schema -> valid, schema-conforming JSON |
| 32k context | 24.7k-token prompt accepted |
| Prefix caching | second request on the same 24.7k prefix: 24,304 tokens cached, 21.8 s -> 1.6 s; `vllm:prefix_cache_hits_total` / `_queries_total` in `/metrics` |
| Speed | ~20 output tokens/s for one request |
| `/refactor-smell` (API, `NODUS_LLM_BACKEND=openai`) | 25-line function: verified, 1,099 prompt + 1,363 output tokens, 69 s |

The 27B model writes longer answers than the 7B: it split one 25-line function into seven
classes behind a facade. On the OpenAI backend the adapter therefore allows at least 4,096
output tokens. Over-engineering like this is what the Iteration 2 Evaluator and the "improved"
outcome are meant to measure.

### Step 2: re-baseline on Qwen3.8-27B-FP8 (2026-12-03)

Same 18 GNN-flagged targets in `requests`, same pipeline (`scope=auto`, 1 repair round,
behaviour = the ~250 offline unit tests). Run with
`NODUS_LLM_BACKEND=openai python src/evaluation/evaluate_refactoring.py --out-json reports/refactoring_benchmark_qwen38_27b.json --out-md reports/refactoring_benchmark_qwen38_27b.md`.
Iteration 2 results are compared with this run, not with the 7B numbers.

| Model | Patches | Unchanged | Changed and verified (1st try + repaired) | Smells introduced | Tests regress | Cut off (422) / too long (413) | Median s | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-Coder-7B q4 (Ollama, laptop) | 17 | 2 | **11** (9 + 2) | 2 | 3 | 0 / 1 | 48 | 18 min |
| Qwen3.8-27B-FP8 (vLLM, A40) | 17 | 3 | **8** (8 + 0) | 5 | 1 | 1 / 0 | 75 | 57 min |

The bigger model is *not* better in this pipeline:

* **Small targets (22-69 lines, 10 targets):** 27B passed all 10, but 3 of those were unchanged
  code. That leaves 7 real verified changes, including `should_bypass_proxies`, which 7B failed.
  `RequestEncodingMixin` (144 lines) is the 8th.
* **Large classes (231-591 lines, 7 targets):** 27B verified none; 7B verified 3 changes (plus 1
  unchanged). 27B splits classes into new helper classes (`_CookieView`, `_BodyPreparer`,
  `RedirectExecutor`, ...). The design rules then flag the new classes (Data Clumps, Middle Man,
  Feature Envy), and the patch fails verification. `Session` regressed the tests. `HTTPAdapter`
  (591 lines) was cut off at the 6,144-token output cap.
* **Repairs:** two repair rounds returned the original code unchanged (`BaseAdapter`,
  `HTTPBasicAuth`). No repair produced a verified change.

This is the over-engineering seen in step 1. The Iteration 2 changes address it: a larger output
cap on vLLM, a "smallest change that removes the smell" rule in the task block, and the Architect's
plan with the Evaluator's critique.

## 9. Sandbox, characterization and the agents (Iteration 2, steps 3-5)

Everything here runs on the laptop (WSL2 + Docker). The tests use a fake LLM, so none of it
needs the pod.

### Docker sandbox (`docker/Dockerfile.sandbox`, `src/sandbox/docker_runner.py`)

Behaviour checks run the project's pytest suite twice, on the original and on the patch, in a
container with `--network none --read-only` (tmpfs `/tmp`), 2 GB memory, 2 CPUs, 256 pids, all
capabilities dropped, `no-new-privileges` and uid 10001. The base image `nodus-sandbox:3.13-1`
(pytest 9.2.0, pytest-timeout 2.4.0, coverage 7.18.0) is built on first use. A project's
dependencies go into a cached `nodus-sandbox-dep:<hash>` image, installed from wheels only, so no
dependency's `setup.py` runs. Run directories are hard-linked copies (`cp -al`) mounted read-only.
The original run's result is cached.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NODUS_SANDBOX` | `docker` | `docker`, or `none` for the host-interpreter runner |
| `NODUS_ALLOW_UNSANDBOXED` | `0` | must be `1` for `NODUS_SANDBOX=none` (trusted server-workspace code only; uploads and GitHub imports never run unsandboxed) |
| `NODUS_SANDBOX_DIR` | `~/.cache/nodus/sandbox` | clean copies, run directories, cached results, characterization suites |
| `NODUS_TEST_CMD` / `NODUS_TEST_ROOT` / `NODUS_TEST_TIMEOUT` | - / workspace root / 300 | as in §7; in Docker the command must be a pytest command |
| `NODUS_CONFIRM_REGRESSIONS` | `1` | a patched suite that fails (after passing on the original) is run once more; only a second failure is a regression. Some suites (local test servers, timeouts) fail intermittently under load |

Uploaded and GitHub projects never get a server test command. If such a project ships its own tests
(`test_*.py` / `*_test.py`), Nodus runs them with `pytest -q` in the sandbox (`src/api/refactoring.py`,
`discovered_tests`). Otherwise a fix limited to one function or class is checked with
characterization. A whole-file fix without tests is `not_checked`, and the dashboard says "Not
tested" instead of showing it as safe.

`evaluate_refactoring.py` sets `NODUS_SANDBOX=none` + `NODUS_ALLOW_UNSANDBOXED=1` by default, so
the step-2 numbers stay reproducible. Set `NODUS_SANDBOX=docker` to use the container instead.

Parity check (`venv/bin/python -m src.evaluation.sandbox_parity`,
`reports/sandbox_parity.md`): 18 `requests` targets x 2 variants (neutral rewrite, every function
raises). **The Docker and subprocess verdicts agree in 36 of 36 runs** (27 pass, 9 regression).
The median is 3.0 s per pair in Docker and 10.6 s for the subprocess runner. **In 9 of the 18
breaking variants the suite still passes**: its 5 test files never execute those targets, so for
them "tests pass" says nothing about a patch. See §10 for the stronger oracle the benchmark uses.

### Characterization (`src/sandbox/characterize.py`, `src/sandbox/snapshot.py`)

These are for targets without project tests. The Characterizer role (temperature 0, JSON) proposes
up to 12 call cases. The model never writes expected values. Each case is recorded on the original
twice, with `PYTHONHASHSEED` 0 and 1, in its own forked child (5 s limit), inside the sandbox.
Cases that differ between the two runs, fail in setup, or cannot be snapshotted are dropped. A
suite counts only with at least 3 cases and at least 50 % target-line coverage; otherwise the
behaviour is `not_checked`. Suites are frozen per (file hash, target) and reused for every patch.

### Agents (`src/agents/`)

* `graph_summary.py`: the HCGS repository level, capped at 400 tokens. It lists imports,
  importers, external call sites and other-file definitions, nearest first.
* `verification.external_breaks`: callers in other files (imports, calls, constructors,
  methods via resolvable receivers) must still exist and bind. Private names are included.
  Unresolvable receivers are counted, not flagged.
* `orchestrator.py`: plan -> debate -> write -> evaluate -> repair. It stops at the first failed
  check, and the patch review runs only after every deterministic check has passed.
* `behaviour.py`: project tests or characterization. `auto` tries tests, then characterization.

API:

* `POST /agents/refactor`. Body: `source_code`, `file_path`, `project_id`, `target`,
  `pipeline` (`single` / `agents` / `custom`), `max_attempts` (1-4), `behaviour`, `test_code`
  (Docker only), `seed`, `scope`; with `custom` also `graph_context`, `plan`, `debate_rounds`,
  `patch_review`. It returns the full `RefactoringResponse` (status, plan, debate, every attempt,
  token usage) and never writes to disk.
* `/refactor-smell` gains `pipeline` (default `single`), `project_id` (callers in the project are
  checked; the dashboard sends it) and `behaviour` (default `tests` for existing clients; the
  dashboard sends `auto`: project tests, else characterization). `verification` keeps its
  Iteration 1 keys and adds `status` (improved / verified / safe / unverified / rejected /
  no_change), `safe`, `verified_strict`, `improved`, `behaviour_status` and the external-caller
  counts.
* Every response carries `X-Request-ID`; it also appears in every log line and in the sandbox
  container names.
* `GET /health` adds `components` {gnn, llm per role, sandbox}. `GET /health/ready` returns 503
  unless the LLM and the sandbox are available.

Compatibility notes for `/refactor-smell`:

* With the fake LLM, the responses match the pre-orchestrator implementation on the three captured
  cases (`tests/fixtures/refactor_smell_golden.json`, `tests/test_orchestrator.py`).
* Code that comes back AST-identical now adds the problem "the code is unchanged", so it is no
  longer `verified`.
* `verification.verified` keeps its Iteration 1 meaning (no verifier problem and no failing
  behaviour check). Without a configured behaviour check it can still be true. `status` and
  `verified_strict` give the §4.2 level, which always needs a passing behaviour check.
* The `single` pipeline still uses the Iteration 1 prompts. The new prompts (task block with the
  "smallest change" rule, graph block, roles) are used by `/agents/refactor` and `pipeline=agents`.
  The benchmark (§5.6 of the spec) decides the default.
* The dashboard's verdict badge uses `status`: "Passed every check" needs passing tests or
  characterization; a fix that was never run says "Not tested". Saving a fix that did not pass every
  check asks for confirmation. Reviews saved before Iteration 2 (no `status`) fall back to the old
  flag, labelled "No check failed (saved before behaviour checks)".

## 10. Agent ablation benchmark (Iteration 2, step 6)

The code and the tests need no GPU (`tests/test_agent_benchmark.py`, and
`tests/test_agent_benchmark_e2e.py`, which runs the whole benchmark with a fake model, the real
analysis and the Docker sandbox). Only the runs below that call the model need the pod.

### Behaviour oracle of set R (`src/evaluation/oracle_strength.py`, `reports/oracle_strength.md`)

The 5 unit-test files used since Iteration 1 never execute 9 of the 18 `requests` targets (their
"breaking" variant, where every function raises, still passes). Set R therefore uses requests'
whole offline suite (`extended`: about 615 tests, including the local httpbin / test-server tests
of `test_requests.py` and `test_lowlevel.py`, with the `test` dependency group installed in the
sandbox image and the 4 connect-timeout tests, which need a routable network, deselected). It
catches all 18 breaking variants. It takes about 50 s per run with pytest-xdist on the
container's 2 CPUs (the original's run is cached), against about 3 s for the 5 files. Under load
its local-server tests occasionally fail, which is why a failing patched run is confirmed once
(`NODUS_CONFIRM_REGRESSIONS`).

### Commands

```bash
# 1. freeze the cases (set R needs Docker only; sets C and E need the model for characterization)
venv/bin/python src/evaluation/build_agent_cases.py --sets R
venv/bin/python src/evaluation/build_agent_cases.py --sets R,C,E --overwrite        # pod up
venv/bin/python src/evaluation/build_agent_cases.py --extend C --concurrency 12      # top set C up to 60
# 2. run (pod up, tunnel open); resumable: rerun the same command after an interruption
venv/bin/python src/evaluation/agent_benchmark.py --conditions B3,S3,A3,D3,F3,SN --seeds 0 --concurrency 4
venv/bin/python src/evaluation/agent_benchmark.py --limit 2 --conditions S3,F3 --phases 1 \
    --out reports/agent_smoke.json                                                   # smoke run
venv/bin/python src/evaluation/agent_benchmark.py --report-only                     # rebuild the reports
# 3. human review (both raters, blind), then the analysis
venv/bin/python src/evaluation/review_sheet.py make
venv/bin/python src/evaluation/review_sheet.py analyze reports/review/ratings_rater1.csv reports/review/ratings_rater2.csv
```

* Set R (built 2026-12-03): 12 of the 18 targets are eligible. The other 6 have no target smell by
  `smell_delta`'s rules, so "improved" is impossible for them. 12 paired cases only detect very
  large differences (see each comparison's detectable difference); sets C and E are what give the
  benchmark its power.
* Final case file (2026-12-04): **76 cases = R 12 + C 60 + E 4** (the spec planned about 108).
  * Set E: the Python part of the expert split (`SmellyCodeDataset`) has only 7 classes in 7 files
    (one pizza-shop example); its 131 human labels are mostly method-level. Cases are top-level
    definitions, so 7 candidates exist; 4 are eligible (2 have no target smell, 1 has an unusable
    characterization suite). E = 30 is not reachable; set E is "all eligible", like set R.
  * Set C: the django test split + BeautifulSoup4 gave 283 candidates and 17 eligible cases (219
    have no target smell by `smell_delta`'s rules although the GNN flagged them; 44 have an
    unusable characterization suite). Set C was then topped up to 60 with `--extend C` from
    django's train and validation files (1,624 candidates, 297 drawn, 43 kept). The spec limits
    set C to test-split files so that the GNN is not evaluated on code it was trained on; this
    benchmark does not evaluate the GNN (targets are fixed per case), so the training files only
    change which targets are drawn. Each extension case records its `split`.
  * The extension kept the existing 33 cases byte for byte (their per-case hashes, and the
    benchmark records made with them, stay valid); its funnel is under `extensions` in
    `agent_cases.meta.json`.
  * The Characterizer's output budget was raised from 3000 to 6000 tokens before the extension:
    with 3000, answers for large classes were cut off mid-JSON (13 cached answers, all
    `finish_reason = length`), which dropped 3 candidates of the first set-C build. The 17 first
    cases were built with 3000, the 43 extension cases with 6000.
  * 76 paired cases detect differences of roughly 15-20 points at 80% power (the exact value is
    reported per comparison); smaller effects are reported as "not detected".
* Concurrency: phase 1 of set R ran 4 jobs at a time (alongside the set-C/E case build); phase 1
  of sets C and E ran 8 at a time, SN and the seed repeats 12 (SN's first 8 cases at 8; vLLM had
  spare batch capacity). Within each set, all five conditions of phase 1 ran at the same
  concurrency, so the latency comparison of the §5.6 rule (F3 vs S3) is like for like; latencies
  are not comparable across sets or with a single interactive request.
* Human review sample: 33 cases, not 40. Only 33 of the 76 cases reached *improved* under any
  condition, so all of them are sampled (99 blinded items: B3, S3 and F3 on each).
* `data/eval/agent_cases.json` is written once, and its SHA-256 is recorded in
  `agent_cases.meta.json` together with the selection funnel and a cost estimate. The hash is
  checked on every load.
* Phases: 1 = seed 0, F3 first and then S3, B3, A3, D3, case by case; 2 = SN, with N chosen from
  phase 1 (the smallest N with N x median S1 tokens >= median F3 tokens); 3 = S3 and F3 with
  seeds 1 and 2 on a fixed random subset of 30 cases.
* Files: `reports/agent_benchmark.records.jsonl` (one line per run, with the full response;
  kept local because of its size), `.manifest.json` (argv, git commit, case hash, prompt version
  and template hash, model, vLLM version, sampling; a run with a different prompt set
  or model is refused, and each record is tied to its own case's hash), `.traces.jsonl` (every agent message), `.cache_metrics.jsonl` (vLLM
  prefix-cache counters after each case block), and `agent_benchmark.json` / `.md` / `.csv`
  (generated from the records only).
* LLM responses are cached in `data/eval/llm_cache.sqlite`, so a lost pod costs only the runs
  that were in flight.
* Statistics (`src/evaluation/agent_stats.py`, fixed before the run): exact McNemar with a Holm
  correction over the 7 comparisons; TOST (±5 points) for any "equivalent" claim; 95% paired
  bootstrap CI (10,000 resamples); the detectable difference at 80% power is reported for each
  comparison.
* Differences from the spec text: the records are JSON Lines next to the summary JSON (so a
  resumed run appends instead of rewriting a ~100 MB file); the prefix-cache counters are read per
  case block, because the conditions of a case run interleaved (per-condition hit rates come from
  each response's `usage`); in the human review each version is rated on its own (the order is
  blind), and design improvement = design(patched) - design(original).
* Each record carries the hash of its own case (`case_sha256`), and a resumed or reported run
  refuses a record whose case changed. The case file's hash is kept in the manifest as
  `case_file_sha256` for information only, so the file can be rebuilt with more sets (R, then
  R + C + E) without invalidating the records of the cases that did not change.
* TOST uses the Bonett-Price adjusted Wald statistic (0.5 added to each cell of the paired 2x2
  table). The plain Wald standard error is 0 when no pair is discordant, which would let a handful
  of identical outcomes "prove" equivalence; with the adjustment 8 such cases do not, ~100 do.
* Latency for the §5.6 rule (criterion 3) is the median of LLM + sandbox time per run, not wall
  time. Identical calls are answered from the response cache (for example D3 repeats F3's plan,
  critique and first write), and a cached completion keeps the latency it was measured with, so
  this measure is not shortened by reuse; wall time is. All conditions ran under the same
  concurrency, so their latencies are comparable with each other, not with a single interactive
  request.
* The report evaluates the §5.6 rule itself (section "Decision rule"): criteria 1 and 3 from the
  pooled seed-0 results, criterion 2 from `reports/review/review_results.json` once the human
  review has been analysed (until then it is "pending"; any failed criterion already means
  "keep single").
* Human review, analysed 2026-12-05. Both raters rated all 99 items: 33 cases × B3/S3/F3, blind.
  The rating files are `data/human/*_ratings.csv`; the results are in
  `reports/review/review_results.md`.
  * Design improvement: B3 −0.02, S3 +0.08, F3 +0.05. F3 vs S3: Wilcoxon p = 0.67, so
    criterion 2 holds.
  * Verdict unchanged: keep single.
  * Agreement between the raters is low: quadratic-weighted kappa 0.11–0.13 on design, 0.26–0.35
    on readability, −0.02 on "behaviour obviously the same".
  * The raters used the scales differently:
    * one rated the two versions identically on 42 of 99 items, the other on 12;
    * behaviour_same was 5 on 62 items for one rater and on 3 for the other.
  * So the human ratings are weak evidence either way, and the report must say so.

## 11. Agents v2 (`instructions/instructions_agents_v2.md`)

Code for steps 2-5 of the plan is done and tested without a model. GPU session 1 started on
2026-12-04 on the coder pod (A40); its measurements are below.

### Coder pod, measured (2026-12-04, A40 48 GB, vLLM 0.28.0, Qwen3.8-27B-FP8, same command as Iteration 2)

| Check | Result |
| --- | --- |
| Setup | vLLM install 2 min 7 s; model download (29 GB) 19 s; ready 231 s after launch |
| VRAM | weights 28.02 GiB (loaded in 5.9 s); KV cache 9.2 GiB = 131,072 tokens (4.00x 32k requests); 38,763 / 46,068 MiB in use |
| Smoke test | thinking off (0 reasoning tokens); JSON schema valid; 24,681-token prompt accepted (cold 22.1 s); prefix cache 24,304 tokens cached, warm 1.9 s; `/metrics` counters present |

Identical to the Iteration 2 step-0 numbers, as expected for the same model, command and GPU.

### Two pods: coder + Evaluator (`PROFILE=SPLIT`, deviation D3)

| Pod | Port | Served name | Role | Model | GPU share |
| --- | --- | --- | --- | --- | --- |
| A40 48 GB | 18001 | `nodus-coder` | Architect, Programmer, Characterizer | `Qwen/Qwen3.8-27B-FP8` | 0.90 (Iteration 2) |
| RTX A5000 24 GB (fallback RTX 3090 24 GB) | 18002 | `nodus-judge` | Evaluator (other model family, M1) | `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16` | 0.90 |

The orchestrator runs on the laptop and calls each role's endpoint, so the two servers need not
share a machine. Each pod runs one server on its whole card. Mistral checkpoints get
`--tokenizer-mode mistral --config-format mistral` (as their model cards serve them), and
`--load-format mistral` only when the download has `consolidated*.safetensors`: the FP8 3.2 build
has it, the w4a16 3.1 build ships Hugging Face shards. Image inputs are set to 0.

Evaluator pod, measured 2026-12-05 (RTX A5000, vLLM 0.28.0):

| Check | Result |
| --- | --- |
| Setup | model download 15 GB; ready 156 s after launch (45 s on a restart, with the compile cache) |
| VRAM | weights 13.26 GiB; KV cache 42,832–48,464 tokens over two starts (160 KiB per token); 20.8 of 24.6 GB in use |
| Smoke test | PatchVerdict, PlanCritique and Diagnosis all schema-valid; JSON schema valid |

Three settings are needed for this server; the coder server is unchanged from session 1:

* `transformers==5.16.1` (`TRANSFORMERS_JUDGE`). vLLM 0.28.0's Mistral code imports a class
  that `transformers` renamed in 5.17.0. The coder is pinned to the 5.26.0 it ran in session 1
  (`TRANSFORMERS_CODER`).
* `--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'`.
  Without it, Mistral can answer a JSON schema with one field and then whitespace until
  `max_tokens`.
* `NODUS_LLM_EVALUATOR_TEMPLATE_KWARGS=0` on the laptop. Mistral's tokenizer rejects the
  `chat_template_kwargs` field, which only switches off Qwen's thinking.

```bash
# ~/.nodus_runpod (outside the repo): the coder pod and the Evaluator pod
export RUNPOD_SSH_HOST=<coder ip>        RUNPOD_SSH_PORT=<coder port>
export RUNPOD_JUDGE_SSH_HOST=<judge ip>  RUNPOD_JUDGE_SSH_PORT=<judge port>

# each pod (every start)
scp -P $RUNPOD_SSH_PORT -i ~/.ssh/id_ed25519_runpod scripts/runpod/setup_vllm.sh scripts/runpod/setup_pod_v2.sh root@$RUNPOD_SSH_HOST:/root/
ssh -p $RUNPOD_SSH_PORT -i ~/.ssh/id_ed25519_runpod root@$RUNPOD_SSH_HOST 'PROFILE=SPLIT ROLE=coder bash /root/setup_pod_v2.sh'
scp -P $RUNPOD_JUDGE_SSH_PORT -i ~/.ssh/id_ed25519_runpod scripts/runpod/setup_vllm.sh scripts/runpod/setup_pod_v2.sh root@$RUNPOD_JUDGE_SSH_HOST:/root/
ssh -p $RUNPOD_JUDGE_SSH_PORT -i ~/.ssh/id_ed25519_runpod root@$RUNPOD_JUDGE_SSH_HOST 'PROFILE=SPLIT ROLE=judge bash /root/setup_pod_v2.sh'

# laptop: 8001 -> coder pod 18001, 8002 -> Evaluator pod 18002 (two SSH connections; if one drops, both close)
scripts/runpod/tunnel.sh --two --check
scripts/runpod/tunnel.sh --two &
export NODUS_LLM_BACKEND=openai
export NODUS_LLM_EVALUATOR_BASE_URL=http://127.0.0.1:8002/v1 NODUS_LLM_EVALUATOR_MODEL=nodus-judge
export NODUS_LLM_EVALUATOR_TEMPLATE_KWARGS=0
venv/bin/python -m scripts.runpod.smoke_test     # also checks the Evaluator: health + PatchVerdict / PlanCritique / Diagnosis schemas
```

`PROFILE=P2` (one A100, both servers at 0.50 / 0.42) and `PROFILE=P1` (one A40, both int4) are still
available. Without `RUNPOD_JUDGE_SSH_HOST`, `tunnel.sh --two` forwards both ports to the same pod.
Each server logs to its own file: `/root/vllm.log` for 18001, `/root/vllm-18002.log` for 18002.

The client sends `chat_template_kwargs {"enable_thinking": false}` (read by Qwen3 templates). A
server that rejects the field can have it turned off per role (`NODUS_LLM_EVALUATOR_TEMPLATE_KWARGS=0`)
or for every role (`NODUS_LLM_TEMPLATE_KWARGS=0`).

### Test set, run and review

```bash
venv/bin/python src/evaluation/build_agent_cases_v2.py --dry-run     # static repository funnel only (no model, no Docker)
venv/bin/python src/evaluation/build_agent_cases_v2.py               # pod up: boundary suites, oracle validation, entity set
venv/bin/python src/evaluation/agent_benchmark.py --design v2 ...    # cases/out default to agent_cases_v2.json / agent_benchmark_v2.*
venv/bin/python src/evaluation/review_sheet.py --design v2 make      # reports/review_v2/, key data/eval/review_key_v2.json (gitignored)
venv/bin/python src/evaluation/review_sheet.py --design v2 analyze reports/review_v2/ratings_rater1.csv reports/review_v2/ratings_rater2.csv
```

* Each design has its own cases, records, reports and human review. With `--design v2`, the
  benchmark reads `reports/review_v2/review_results.json` and never the Iteration 2 ratings.
  `--sets` accepts `entity,repository` (v2) as well as `R,C,E` (v1).
* Repository cases freeze their call sites with a SHA-256 of each call-site file. A task refuses
  to start if any of those files has changed.
* Static repository funnel (2026-12-04, dry run): 704 entities with an R1 smell, 594 of them
  public, 6 static candidates (all in django). The target was ≥ 80; this is logged as deviation D1
  in the plan, §8.

### Built test set and A40 dev runs, measured (2026-12-04/05)

| Item | Result |
| --- | --- |
| Test set (`data/eval/agent_cases_v2.json`) | **122 cases**, all entity (repository 0 of 6 passed the oracle); sha256 `918d6b5c…16eb`; 5,126 s at concurrency 12; accepted as the test set (D1) |
| Dev run (`reports/agent_benchmark_dev_v2_a40.*`) | 76 dev cases × S-v2, M-v2-same, seed 0; 152 runs, 0 crashes; about 1 h 55 min wall time at concurrency 8 |
| Improved (dev, not a test) | S-v2 25/76 (32.9%); M-v2-same 34/76 (44.7%); discordant pairs 12 for M-v2-same, 3 for S-v2 |
| Median seconds per run | S-v2 239, M-v2-same 451 (ratio 1.9; the decision rule allows 2.5) |
| Problem found | 54 of 127 diagnoses truncated at 800 tokens and lost; fixed by `DIAGNOSIS_TOKENS = 2000` (orchestrator). The M-v2-same dev run must be repeated with the fix |

### Two-pod dev runs, measured (2026-12-05, A40 coder + A5000 Mistral Evaluator, prompts `agents-v2.1`)

`reports/agent_benchmark_dev_v2.*` (76 dev cases, seed 0). There were 192 runs and 0 job errors.
Logs are in `reports/pod_logs/2026-12-05_session1b_two_pods/`. The S-v2 comparison is the A40 run
(25/76 improved); S-v2 does not use the Evaluator.

| Condition | n | Improved | Only this condition improved / only S-v2 improved (same cases) | Verified | Introduced smells | Diagnosis lost |
| --- | --- | --- | --- | --- | --- | --- |
| M-v2 (Mistral Evaluator) | 76 | 29 (38.2%) | 8 / 4 | 62 | 10 | 2 |
| M-v2-same (Qwen Evaluator) | 76 | 30 (39.5%) | 9 / 4 | 62 | 9 | 1 |
| M-v2-K1 | 20 | 9 (S-v2 on these cases: 10) | 1 / 2 | 12 | 5 | 1 |
| M-v2-nodiag | 20 | 14 (S-v2 on these cases: 10) | 5 / 1 | 16 | 1 | 0 |

* These are dev results, used for tuning. They test nothing.
* Run times are not comparable here. Many answers came from the LLM cache of the earlier
  attempts, and K1/nodiag ran on 20 cases only.
* Evaluator answers: 22 Diagnosis retries, of which 4 gave up; 2 PlanOptions retries.
* Three earlier attempts were discarded, and kept for the record:
  * `_aborted_prompt_v2.0`: looping diagnoses, before the prompt and retry fix;
  * `_collided_rundirs`: the sandbox run-directory bug;
  * a launch without Docker, which recorded nothing.
  The fixes are in deviation D3.

### GPU session 2: the v2 test run (A40 coder + Evaluator pod, both at once; the Evaluator ran on an A40, plan D3)

The test set and the code are frozen in `data/eval/agent_cases_v2.freeze.json`. This was done
2026-12-05 at commit c8734b9. A `--design v2` run on `agent_cases_v2.json` first checks the
following against that file, and refuses to start if any of them differs:

* the prompts hash;
* the hash of the agent, sandbox and benchmark code (line endings normalised);
* sampling and the retry temperature;
* the role → model mapping;
* the sha256 of the case file.

1. **Setup on both pods.** Use the per-pod commands in the block under "Evaluator pod" above
   (`setup_pod_v2.sh`, `ROLE=coder` and `ROLE=judge`). One thing differs from session 1: the
   coder server also starts with compact JSON (`COMPACT_JSON=1`, now the default)
   because of the rare Qwen whitespace loop (D3). Server settings are not part of the hash; they
   are recorded in the freeze file under `servers`.
2. **Tunnel and smoke test.** Run `tunnel.sh --two`, then set these in the shell for the run:

   ```bash
   export NODUS_LLM_BACKEND=openai
   export NODUS_LLM_EVALUATOR_BASE_URL=http://127.0.0.1:8002/v1
   export NODUS_LLM_EVALUATOR_MODEL=nodus-judge
   export NODUS_LLM_EVALUATOR_TEMPLATE_KWARGS=0
   venv/bin/python -m scripts.runpod.smoke_test
   ```

3. **Short dev batch (dev cases, not frozen).** This checks that the coder's compact JSON changes
   nothing for the worse before any test case runs. If code has to change after this, the run
   needs a new `--freeze` and an entry in plan §8, made before the test run.
4. **Test run.**

   ```bash
   venv/bin/python src/evaluation/agent_benchmark.py --design v2 --phases 1,2,3 --seeds 0 --concurrency 8
   ```

   Output goes to `reports/agent_benchmark_v2.*`. Run it from a WSL checkout of the frozen
   commit. A Git Bash checkout writes CRLF, which the code hash ignores; but always use WSL git.
5. **Before stopping the pods.** Pull the pod logs into `reports/pod_logs/<date>_session2/`.
6. **After the run, no GPU needed.** Make the review sheet (`review_sheet.py --design v2 make`).
   Each rater rates alone. Then `analyze` and the report.

### Session 2 servers, measured

Measured at the start of session 2 (2026-12-05, both pods A40 48 GB, vLLM 0.28.0; the Evaluator
moved from the A5000 to an A40, plan D3):

| Server | transformers | Weights | KV cache | GPU memory in use | Ready after |
| --- | --- | --- | --- | --- | --- |
| coder (Qwen3.8-27B-FP8, compact JSON) | 5.26.0 | 28.02 GiB | 131,072 tokens (4.00× of 32,768) | 38.8 of 46.1 GB | 232 s |
| Evaluator (Mistral Small 3.1 w4a16) | 5.16.1 | 13.26 GiB | 165,904 tokens (5.06× of 32,768) | 40.1 of 46.1 GB | 146 s |

The smoke test passed on both: Evaluator PatchVerdict, PlanCritique and Diagnosis schema-valid;
thinking off; 24,681-token prompt accepted; prefix cache hit 24,304 tokens.

### Session 2 test run, results (2026-12-05 19:38 to 2026-12-06 04:02 PKT)

Run in the D5 order (`s2_test.sh` in the pod-log folder), concurrency 8, git `7f1c38f`, prompts
`agents-v2.1`. **852 of 852 jobs recorded, each once, none in an error status.** Report:
`reports/agent_benchmark_v2.md` / `.json`; server logs, metrics and the run log:
`reports/pod_logs/2026-12-05_session2_two_a40/` (addresses removed, `SHA256SUMS`).

| Condition (122 cases, seed 0) | Improved | Verified | New smells | Median tokens | Median s |
| --- | --- | --- | --- | --- | --- |
| S-v2 | 18.9% | 73.8% | 13.1% | 10,508 | 118 |
| SN-v2 (N = 11) | 16.4% | 64.8% | 10.7% | 35,665 | 455 |
| M-v2 | 19.7% | 84.4% | 8.2% | 33,452 | 270 |
| M-v2-same | 21.3% | 90.2% | 6.6% | 37,576 | 364 |
| M-v2-K1 | 20.5% | 73.0% | 20.5% | 26,442 | 181 |
| M-v2-nodiag | 17.2% | 86.1% | 8.2% | 27,539 | 277 |

* Primary, M-v2 vs S-v2: 6 / 5 discordant, +0.8 [-4.1, +5.7], p = 1: difference not detected.
  Comparisons 2-5 (SN-v2, M-v2-same, K1, nodiag): none significant after Holm.
* Decision (plan §5.4): criterion 1 fails, 2 and 4 hold (time ratio 2.28), 3 waits for the human
  review. **`single` stays the default.**
* Exploratory, uncorrected: verified M-v2 vs S-v2 22 / 9 (p 0.029); vs K1 23 / 9 (p 0.020); new
  smells M-v2 vs K1 5 / 20 (p 0.004); nodiag does not differ from M-v2.
* Run-to-run (seeds 0-2, 30 cases): the improved outcome flips on 1 of 30 cases for S-v2 and 5 of
  30 for M-v2.
* Human review: `reports/review_v2/` (35 cases, 70 items), generated after the run; see its README.
