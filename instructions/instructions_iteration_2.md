# Iteration 2: Multi-Agent Refactoring, Docker Sandbox, Remote vLLM & Ablation Benchmark

> Spec for the next milestone of **Nodus**. It builds on `main` @ `4cb7cdc` (2026-11-27).
>
> - **Read first:** `NODUS_PROJECT_CONTEXT.md` §5, §8 and §9. Several pieces this iteration needs
>   already exist and must be **extended, not rewritten** (§2).
> - **External platform facts:** step 0 (§6) checks each one before any code is built on it.
> - **Scope mapping:** `workflow.md` §10 maps every feature of the registered project scope to the
>   iteration that delivers it.

---

## 1. Objective

Turn the current single-agent refactoring path into a measured **multi-agent** pipeline. Today
`/refactor-smell` runs: GNN target -> scoped compressed context -> Qwen -> `verification.py` -> repair.

The three agents of the project scope:
- the **Architect**;
- the **Programmer**;
- the **Evaluator**, which replaces the scope's Security agent.

The pipeline:

1. **Plan.** The Architect plans the refactoring from the smell findings and a hierarchical graph
   summary (§4.3).
2. **Debate.** The Evaluator critiques the plan and the Architect revises it, for at most 2 rounds.
3. **Write.** The Programmer writes the replacement for the target function or class.
4. **Evaluate.** The Evaluator accepts or rejects the patch.
   - Deterministic checks: syntax, interface, **callers elsewhere in the repository**, smell delta,
     and behaviour in an isolated Docker container.
   - Then an LLM review of the diff against the plan.
5. **Repair.** Rejected patches go back to the Programmer with the reasons, for a bounded number of
   attempts.

Then show, with paired ablations on the same model, targets, task text and tests, **which part
improves the result**: the graph context, the plan, the debate, the patch review, and the repair
loop. The agent pipeline replaces the current single-agent path only if the decision rule in §5.6
says so.

**Wording used in code, reports and the thesis**
- "Verified" means *empirically verified*: checked against the project's tests and/or generated
  characterization tests. It is never "mathematically verified"; tests show behaviour is preserved on
  the cases checked, they do not prove it.
- The project is *repository-level* refactoring: analysis spans the repository, edits are scoped to
  one entity at a time, and cross-file callers are checked.

**Not in this iteration**

| Item | Iteration |
|---|---|
| automated pull requests; "Missing code" and "Security" issue categories (Pylint subset + Bandit); GitHub re-sync | 3 |
| CI/CD integration (a GitHub Action that runs the analysis and comments on pull requests) | 4 |
| RefactorBench / SWE-bench subsets; SaaS deployment | 4 |
| private repositories | later |

Also not here: changes to GNN training, and an end-to-end evaluation of the GNN's *choice of target*.
Targets are fixed per case (§5.1), and localisation quality is already measured (context §8).

---

## 2. What already exists (extend, do not duplicate)

| Need | Existing code | This iteration |
|---|---|---|
| Interface check (public names + call-compatible signatures) | `src/api/verification.py` `interface_changes` | add a syntax gate, an AST "no change" check and the cross-file caller check (§4.6) |
| Cross-file structure | `src/api/projects.py` `ModuleIndex` (import resolution), `call_graph`, `module_graph` | reused for the caller check and for the repository level of the graph summary |
| Smell delta (oracle metric rules + design rules, per entity) | `verification.py` `smell_delta`, `metric_smells` | reuse; add the size metrics of §5.4 |
| Before/after test run; `inconclusive` when the original already fails | `verification.py` `run_tests` (subprocess in a temp copy) | becomes the *unsandboxed* fallback of the Docker runner |
| Repair loop with verifier feedback | `main_api.py` `/refactor-smell` (`repair_attempts`, `require_verified`), `verification.repair_feedback` | moves into the orchestrator; `/refactor-smell` calls it |
| Entity scoping, module outline, splice | `src/api/scoping.py` | reuse; the outline becomes the file level of the graph summary |
| Compressed context, adaptive budget (graph context ≤ half the target's tokens) | `src/api/compression.py`, `main_api.py` | becomes the entity level of the graph summary |
| Context sizing, truncation detection | `ollama_client.py` `plan_generation`, `done_reason=length` -> refuse | same rules in the new client (`finish_reason == "length"`) |
| Lifespan, Pydantic request models | `main_api.py` | type the remaining response fields (§4.6) |
| Single-agent benchmark on `requests` | `src/evaluation/evaluate_refactoring.py`, `reports/refactoring_benchmark.md` (11 of 17 verified, 7B q4) | its 18 targets become benchmark cases; it is re-run on the new model in step 2 |

**Locked decisions** (measured; see context §8):
- **Graph backend.** The Python-native CPG (`python_cpg.py`) stays the default. Joern stays available
  (`--backend joern`) but was worse on every split and slower.
- **Entity-scoped refactoring** (`scope=auto`), not whole-file. Whole-file prompts cost +36% tokens vs
  raw source, and the model cannot rewrite 500-line classes within its output budget.
- **Paths.** Code goes in `src/evaluation/`, output in `reports/` (there is no `src/eval/`).

---

## 3. Deployment: laptop + RunPod A40

### 3.1 Why the split
- RunPod GPU pods are containers and cannot start their own Docker daemon
  ([Pods overview](https://docs.runpod.io/pods/overview)), so the **sandbox cannot run on the pod**.
- The GNN (197k parameters, ~1.3 GB peak VRAM) runs on the laptop's RTX 5060.
- Only the LLM needs the A40.

```text
Laptop (WSL2)                                         RunPod pod (A40 48 GB, 50 GB container disk)
┌──────────────────────────────────────────┐          ┌─────────────────────────────────────────┐
│ FastAPI + dashboard (127.0.0.1:8000)      │          │ vLLM OpenAI-compatible server            │
│ CPG + NodusGNN (RTX 5060, CUDA)           │  SSH -L  │ 127.0.0.1:18001, prefix caching on       │
│ graph summary / scoping / verification    │ ───────> │ Qwen/Qwen3.8-27B-FP8 (official)          │
│ orchestrator (Architect/Programmer/Eval.) │ 8001 →   │ --max-model-len 32768                    │
│                                           │ 18001    │ (8001 on the pod is RunPod's nginx)      │
│ Docker sandbox (Docker Engine in WSL)     │          │                                          │
└──────────────────────────────────────────┘          └─────────────────────────────────────────┘
```

**Privacy.** Source code of the analysed project is sent to the pod inside prompts.
- Use only your own pod.
- Keep vLLM on the pod's loopback interface and reach it through the SSH tunnel. The only exception
  is the key-protected proxy fallback (§3.3).
- For air-gapped use, the local Ollama backend (§3.3) is the supported mode; nothing leaves the laptop.

### 3.2 RunPod pod (no network volume)
- **Pod.** A RunPod PyTorch template (it starts `sshd` and exposes TCP 22), an A40 GPU and a 50 GB
  container disk.
- **The container disk is cleared when the pod stops**
  ([storage types](https://docs.runpod.io/pods/storage/types)). Everything is reinstalled on each
  start by one committed script, `scripts/runpod/setup_vllm.sh`.
  - The model is downloaded again from Hugging Face rather than copied from the laptop: the pod's
    download is far faster than a home upload.
  - A network volume can be added later if start-up time becomes a problem.
- **Model: `Qwen/Qwen3.8-27B-FP8`** (official Qwen checkpoint, 30.9 GB).
  - **Why.** It is the largest current Qwen model that fits both the 50 GB disk and the 48 GB card.
    The bf16 original is 55.6 GB, and fits neither.
  - **Known to work.** The same model runs on vLLM 0.28.0 on an RTX 3090, which has the same Ampere
    architecture (sm86) as the A40. See the `qwen38-27b-rtx3090` serving repository and the
    `route-aegis` project, which already uses it.
  - **Precision.** Weights are 8-bit; on Ampere, vLLM runs them weight-only (FP8 weights, 16-bit
    compute). The thesis states this as "FP8 weights", not "bf16".
  - **Architecture.** It is a hybrid model (attention plus recurrent layers) with a vision tower.
    Nodus sends text only.
  - **Thinking mode is off**: every request sets `chat_template_kwargs={"enable_thinking": false}`
    (§4.1).
- **Fallback.** `Qwen/Qwen2.5-Coder-14B-Instruct` bf16 (29.6 GB), if Qwen3.8 fails step 0 on stock
  vLLM. Typical reasons: prefix caching on the hybrid layers, or structured outputs. Every report
  records the model that ran.
- **Disk budget.** Measured in step 0:

  | Item | Size |
  |---|---|
  | vLLM 0.28.0 and the PyTorch it pins | ~10 GB |
  | Qwen3.8-27B-FP8 weights | 30.9 GB |
  | Total | ~41 GB of 50 GB |
- **VRAM.** About 31 GB of weights. `--gpu-memory-utilization 0.90` leaves ~10 GB for the KV cache and
  the recurrent state, which step 0 checks at 32k context and the benchmark's concurrency of 4.
- **Prefix caching** is enabled (`--enable-prefix-caching`). Prompts are laid out so the agents and the
  attempts on one case share a cached prefix (§4.3).
- **Pinned versions and explicit sampling.**
  - Pin the vLLM version in the script and record it in every report: the structured-output API and
    the default sampling settings changed between versions.
  - The client sends **every** sampling parameter explicitly (§4.1), so the model's
    `generation_config.json` defaults never apply silently.

`setup_vllm.sh` (idempotent, `set -euo pipefail`) must:
1. create a venv and `pip install vllm==<pinned>`;
2. `export HF_HOME=/root/hf` and download the model with `hf download <model>` before serving, so a
   failed download is visible (older `huggingface_hub`: `huggingface-cli download`);
3. start the server under `nohup`, logging to `/root/vllm.log`:
   `vllm serve <model> --max-model-len 32768 --host 127.0.0.1 --port 18001 --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-prompt-tokens-details --served-model-name nodus-coder`, plus
   `--language-model-only --mamba-cache-mode align --max-num-seqs 16` for Qwen3.x. Without these
   three, vLLM 0.28.0 fails to start (vision-tower profiling, recurrent-state blocks), or prefix
   caching cannot reuse shared prefixes. `ninja` must be on `PATH` for warm-up JIT compilation
   (README_RUN §8).
   Port 18001 is used because the RunPod template's nginx already holds 8001, 8081, 3001, 7270, 7861
   and 9091. `--enable-prompt-tokens-details` makes `usage` report cached prompt tokens;
4. poll `http://127.0.0.1:18001/v1/models` until **vLLM** answers (timeout 15 min). Any other web
   server on the port is an error, not "ready". Then print:
   - the model name and `vllm --version`;
   - `df -h /`;
   - `nvidia-smi --query-gpu=memory.used --format=csv`.

### 3.3 Laptop side

**SSH tunnel.** `scripts/runpod/tunnel.sh` reads the host and port from the environment; they are never
committed. The key is `~/.ssh/id_ed25519_runpod` inside WSL.
```bash
ssh -i ~/.ssh/id_ed25519_runpod -p "$RUNPOD_SSH_PORT" root@"$RUNPOD_SSH_HOST" \
    -N -L 127.0.0.1:8001:127.0.0.1:18001 -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes
```
- Use the pod's **SSH over exposed TCP** address: the public IP and port from the Connect panel.
- RunPod's docs don't say whether the proxied `ssh.runpod.io` login can forward ports; step 0 checks it.
- If neither works, use the fallback:
  - start vLLM with `--host 0.0.0.0 --api-key "$NODUS_LLM_API_KEY"`, and expose port 18001 as an
    HTTP port in the pod settings;
  - use `https://<POD_ID>-18001.proxy.runpod.net/v1`;
  - keep the key only in the environment.

**Docker Engine in WSL.** Not installed yet.
1. Install Docker Engine inside the WSL distro (systemd enabled), or enable Docker Desktop's WSL
   integration.
2. Add the user to the `docker` group.
3. Verify with `docker run --rm hello-world`.

`README_RUN.md` gets the exact commands.

**Sandbox work directory.** It lives on the WSL ext4 filesystem (`~/.cache/nodus/sandbox`), not under
`/mnt/c`. Hard links (§4.4) need one filesystem, and NTFS through `/mnt/c` is slow.

**Environment variables.** Read once at startup and documented in `README_RUN.md`.

| Variable | Default | Meaning |
|---|---|---|
| `NODUS_LLM_BACKEND` | `ollama` | `openai` (vLLM or any OpenAI-compatible server) or `ollama` (local / air-gapped) |
| `NODUS_LLM_BASE_URL` | `http://127.0.0.1:8001/v1` | OpenAI-compatible base URL |
| `NODUS_LLM_MODEL` | `nodus-coder` | served model name |
| `NODUS_LLM_API_KEY` | unset | only for the proxy fallback |
| `NODUS_LLM_MAX_CTX` | `32768` (openai) / `16384` (ollama) | context limit used for prompt sizing |
| `NODUS_LLM_<ROLE>_BASE_URL`, `NODUS_LLM_<ROLE>_MODEL` | unset (= the defaults) | per-role override; `<ROLE>` is `ARCHITECT`, `PROGRAMMER`, `EVALUATOR` or `CHARACTERIZER` |
| `NODUS_SANDBOX` | `docker` | `docker` or `none` (§4.4) |
| `NODUS_ALLOW_UNSANDBOXED` | `0` | must be `1` to run tests with `NODUS_SANDBOX=none` |
| `NODUS_SANDBOX_DIR` | `~/.cache/nodus/sandbox` | clean project copies and run directories (ext4) |
| `NODUS_TEST_CMD`, `NODUS_TEST_ROOT`, `NODUS_TEST_TIMEOUT` | existing | unchanged meaning; timeout default 300 s |

Local development without the pod keeps working: `NODUS_LLM_BACKEND=ollama` with
`qwen2.5-coder:7b-instruct-q4_K_M`.

---

## 4. Modules

New files:

```text
docker/Dockerfile.sandbox
scripts/runpod/setup_vllm.sh
scripts/runpod/tunnel.sh
src/agents/__init__.py
src/agents/schemas.py        # Pydantic v2 models for plans, critiques, verdicts, attempts, responses
src/agents/llm_client.py     # async client: OpenAI-compatible (vLLM) + Ollama, per-role endpoints
src/agents/prompts.py        # versioned Architect / PlanCritique / Programmer / Repair / PatchReview / Characterizer prompts
src/agents/graph_summary.py  # hierarchical code graph summary (HCGS): repository / file / entity levels
src/agents/orchestrator.py   # plan -> debate -> write -> evaluate -> repair state machine
src/sandbox/__init__.py
src/sandbox/docker_runner.py # dependency images, isolated before/after runs
src/sandbox/characterize.py  # characterization tests: generation, recording, comparison
src/sandbox/snapshot.py      # canonical, address-free snapshots of values and object state
src/evaluation/build_agent_cases.py
src/evaluation/agent_benchmark.py
src/evaluation/review_sheet.py # blind human-rating sheet + agreement statistics
tests/test_llm_client.py
tests/test_graph_summary.py
tests/test_orchestrator.py
tests/test_external_callers.py
tests/test_docker_runner.py
tests/test_snapshot.py
tests/test_characterize.py
tests/test_agent_benchmark.py
```

Changed files:
- `src/api/verification.py`: syntax gate, "no change", cross-file caller check;
- `src/api/main_api.py`;
- `src/api/ollama_client.py`: prompt text moves to `prompts.py`; the class stays as the Ollama transport;
- `requirements.txt`, `README_RUN.md`, `NODUS_PROJECT_CONTEXT.md`, `workflow.md`.

### 4.1 LLM client (`src/agents/llm_client.py`)
- **Transports.** One async `LLMClient`, with the transport chosen by `NODUS_LLM_BACKEND`:
  - `openai`: `POST {base}/chat/completions` through one pooled `httpx.AsyncClient`, created in the
    FastAPI lifespan and closed on shutdown;
  - `ollama`: the existing `OllamaClient` transport, including `plan_generation` context sizing.
- **Per-role endpoints.** `client.for_role(role)` returns the endpoint and model for that role (env
  overrides in §3.3). The primary benchmark uses one model for every role. A run with a different
  Evaluator or Architect model is an optional, separately labelled experiment.
- **Interface.** `complete(messages, *, role, temperature, top_p=1.0, max_tokens, seed, json_schema=None) -> Completion`.
  `Completion` carries `text`, `parsed`, `prompt_tokens`, `cached_prompt_tokens`, `completion_tokens`,
  `latency_ms`, `finish_reason`, `model` and `sampling` (the exact parameters sent).
- **Explicit sampling.** Every request sets `temperature`, `top_p`, `max_tokens`, `seed`,
  `presence_penalty=0` and `frequency_penalty=0`, plus vLLM's extra parameter `repetition_penalty=1.0`.
  Every OpenAI-backend request also sends `chat_template_kwargs={"enable_thinking": false}`. It
  can't depend on the model name, because vLLM serves the model as `nodus-coder`, and templates
  without the variable ignore it. Any text
  before `</think>` that still appears is stripped and its tokens are counted as `reasoning`.
- **Response cache.** An SQLite cache (`data/eval/llm_cache.sqlite`, benchmark only) is keyed by
  the SHA-256 of (model, messages, sampling, schema). It makes reruns bit-identical and lets a crashed
  run resume without paying again.
- **Token counts** come from the server's `usage` field. `cached_prompt_tokens` comes from
  `usage.prompt_tokens_details.cached_tokens`, or is `null` if the server does not report it.
  Counts are estimated only when the server reports none, and then marked `estimated=true`.
- **Structured output** is used only for small JSON objects: plan, critique, verdict, characterization
  cases.
  - `openai`: `response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": Model.model_json_schema(), "strict": true}}`;
  - `ollama`: the native `format` schema.

  The text is validated with `Model.model_validate_json`, with one retry on a validation error. After
  that the attempt fails and the parse error is recorded.
- **Code is never requested inside JSON.** The Programmer returns one fenced Python block, extracted
  with the existing fence logic.
- **Sizing and truncation.** `max_tokens` is sized from the prompt and the target size, as in
  `plan_generation`, within `NODUS_LLM_MAX_CTX`.
  - A prompt that does not fit gives the existing 413.
  - `finish_reason == "length"` marks the attempt `truncated`, and a truncated patch is never applied.
- **Errors.** One retry on a connection error, then 503 "LLM server unreachable at <url>".
- **Health.** `GET {base}/models` (openai) or `/api/tags` (ollama), cached for 10 s.
- **Cache metrics.** `prefix_cache_stats()` reads vLLM's Prometheus `/metrics` (same host and port,
  without `/v1`) and returns the raw prefix-cache counters. Metric names depend on the vLLM version and
  are recorded as found.

### 4.2 Schemas (`src/agents/schemas.py`)
Strict Pydantic v2. Models the LLM fills in use `ConfigDict(extra="forbid")`.

```python
Role = Literal["architect", "programmer", "evaluator", "characterizer"]

class RefactoringPlan(BaseModel):          # Architect output (JSON)
    target: str                             # entity, e.g. "Session.request" or "super_len"
    root_cause: str
    target_smells: list[str]                # filtered to types present in the task's findings
    steps: list[str]                        # 1-8 concrete edits
    invariants: list[str]                   # behaviour/interface that must not change
    new_helpers: list[str] = []

class PlanCritique(BaseModel):             # Evaluator output on a plan (JSON)
    approve: bool
    objections: list[str]                   # concrete: missed caller, invariant at risk, smell not addressed

class DebateRound(BaseModel):
    round: int                              # 1-based
    plan: RefactoringPlan
    critique: PlanCritique

class PatchVerdict(BaseModel):             # Evaluator output on a patch (JSON)
    approve: bool
    concerns: list[str]                     # behaviour changes not covered by tests, plan steps skipped

class LLMUsage(BaseModel):
    role: Role
    step: Literal["plan", "critique", "revise", "write", "repair", "patch_review", "characterize"]
    model: str
    prompt_tokens: int
    cached_prompt_tokens: int | None
    completion_tokens: int
    estimated: bool
    latency_ms: float
    finish_reason: str

class BehaviourRun(BaseModel):
    kind: Literal["project_tests", "characterization"]
    sandbox: Literal["docker", "none"]
    command: str
    returncode_before: int | None
    returncode_after: int | None
    timed_out: bool
    duration_ms: float
    verdict: Literal["pass", "regression", "inconclusive", "error"]
    cases: int | None = None                # characterization: cases kept
    target_line_coverage: float | None = None
    output_tail: str = ""                   # failing output only, <= 1500 chars

class Verification(BaseModel):
    syntax_ok: bool
    changed: bool                           # AST differs from the original target
    interface_preserved: bool
    removed: list[str]
    incompatible: list[str]
    target_missing: bool
    external_callers: int                   # call/import sites of this module's names in other files
    external_breaks: list[str]              # "pkg/other.py:42 calls Session.request(..., verify=...)"
    smells_resolved: list[str]              # entries "Type @ entity"
    smells_remaining: list[str]
    smells_introduced: list[str]
    target_smells_resolved: list[str]       # resolved ∩ the task's target smells
    loc_before: int
    loc_after: int
    helpers_added: int
    behaviour: BehaviourRun | None
    behaviour_status: Literal["tests_pass", "characterized_pass", "not_checked",
                              "regression", "inconclusive"]
    patch_review: PatchVerdict | None = None
    problems: list[str]
    safe: bool                              # see the definitions below
    verified: bool
    improved: bool

class AttemptRecord(BaseModel):
    number: int                             # 1-based
    kind: Literal["initial", "repair"]
    seed: int
    usage: list[LLMUsage]
    truncated: bool
    verification: Verification | None       # None when no code could be extracted
    error: str | None = None

class ContextMetrics(BaseModel):
    scope: Literal["entity", "file"]
    target: str | None
    graph_context: bool
    repo_level_tokens: int                  # 0 without graph context
    file_level_tokens: int                  # outline (task block, all conditions)
    entity_level_tokens: int                # 0 without graph context
    entity_level_nodes: int
    raw_target_tokens: int

class RefactoringResponse(BaseModel):
    request_id: str
    pipeline: Literal["single", "agents", "custom"]
    status: Literal["improved", "verified", "safe", "unverified", "rejected",
                    "no_change", "truncated", "failed"]
    plan: RefactoringPlan | None
    debate: list[DebateRound]
    final_code: str | None                  # full module after splice
    attempts: list[AttemptRecord]
    context: ContextMetrics
    total_prompt_tokens: int
    total_cached_prompt_tokens: int | None
    total_completion_tokens: int
    total_latency_ms: float
    model: str
    prompt_version: str
    warnings: list[str] = []
```

**Outcome definitions.** Each level includes the one above it.
- **safe**: all of the following hold:
  - syntax ok and the AST changed;
  - interface preserved, target not missing and `external_breaks` empty;
  - `behaviour_status` is `tests_pass` or `characterized_pass`.
- **verified**: safe, no smells introduced (including in new helpers), and, if a patch review ran, it
  approved.
- **improved**: verified, and at least one of the task's target smells resolved. **This is the primary
  outcome.** A cosmetic edit can be verified, but it is not an improvement.

`status` is the highest level the returned attempt reached. If it reached none:

| Status | When |
|---|---|
| `no_change` | the code is AST-identical |
| `truncated` | the output was cut off |
| `rejected` | no attempt kept the interface and its external callers |
| `unverified` | any other failure |

The existing `/refactor-smell` field `verification.verified` maps to **verified**.

### 4.3 Graph summary (HCGS) and prompts

**Hierarchical code graph summary** (`src/agents/graph_summary.py`). Agents pass this summary between
them instead of raw repository code. It has three levels:

| Level | Content | Source | Cap | In which conditions |
|---|---|---|---|---|
| repository | the target module's imports and importers; the external call sites of the target and of the names it uses (file, line, the call as written) | `projects.ModuleIndex`, `call_graph`, `module_graph` | 400 tokens; the nearest items first | graph context only |
| file | the module outline (signatures, class layout) | `scoping.module_outline` | existing 6,000 chars | **all** conditions (part of the task block) |
| entity | the k-hop CPG neighbourhood of the GNN seeds, with GNN probabilities | `compression.py` (compact text) | half the target's tokens (as today) | graph context only |

- The file level is plain AST, not graph-derived, so it belongs to the task block that every condition
  gets. The comparison B3 vs S3 therefore measures exactly the graph-derived levels.
- Each level's token count is recorded in `ContextMetrics`.
- For a single uploaded file (no repository), the repository level is empty and says so.

**Prompt layout** (`src/agents/prompts.py`). Built for prefix caching: the stable parts come first and
are byte-identical across roles and attempts.
1. System text: one constant shared by all roles. It describes the project and output conventions,
   with no role-specific wording.
2. Task block, identical in every condition (§5.2):
   - target entity name;
   - the target's findings (smell type, lines, message);
   - target source;
   - module outline (file level);
   - the Programmer rules: output the complete replacement for the target only, keep every public
     name and signature, add no imports of packages the module does not already use, and never write
     "..." or "rest unchanged".
3. Graph block (only with graph context): the repository level, then the entity level.
4. The role-specific part, last:
   - **Architect:** "produce a plan" -> `RefactoringPlan`. The orchestrator drops `target_smells` that
     are not in the findings.
   - **PlanCritique (Evaluator):** the current plan -> `PlanCritique`. It must check the plan against
     the findings, the invariants and the external call sites of the repository level.
   - **Revise (Architect):** the current plan plus the critique's objections -> `RefactoringPlan`. Only
     the latest plan and critique are included.
   - **Programmer:** the final plan, if any -> one fenced Python block, then at most 3 bullet points.
   - **Repair (Programmer):** the final plan + the *last* attempt's code + its `problems` and failing
     output tail (`repair_feedback`). Earlier attempts are never included; this is the trajectory
     reduction.
   - **PatchReview (Evaluator):** the final plan, the unified diff of the target and the behaviour
     verdict -> `PatchVerdict`. It runs only after the deterministic checks pass. It reviews the same
     model's work, so it is reported as *self-review* unless a different Evaluator model is configured.
   - **Characterizer** (§4.5): target source + outline -> call cases (JSON). It uses its own prefix,
     since it runs before any condition.

**Versioning.** Every template is a constant. A single `PROMPT_VERSION` (`"agents-v1"`) is stored in
every response and benchmark row, and changing any template bumps it.

**Sampling**
- Architect, Programmer, Revise and Repair: `temperature=0.2`, `top_p=1.0`.
- Evaluator (critique, patch review) and Characterizer: `temperature=0`.
- Seeds: attempt *n* of a run with seed *s* uses seed `s * 100 + n`; debate round *r* uses
  `s * 100 + 50 + r`.

### 4.4 Docker sandbox (`docker/Dockerfile.sandbox`, `src/sandbox/docker_runner.py`)

**Base image** `nodus-sandbox:<python>-1`, built for each Python version the cases need (default 3.13):
- `python:<version>-slim`;
- `pytest`, `pytest-timeout` and `coverage` at pinned versions;
- non-root user `sandbox` (uid 10001) and `WORKDIR /workspace`;
- `PYTHONDONTWRITEBYTECODE=1` and `PIP_NO_CACHE_DIR=1`.

**Dependency images** `nodus-sandbox-dep:<sha1(python, dependency files, pip flags)>`:
- **Contents.** The project's *declared* dependencies: its `requirements*.txt` files and the
  `[project.dependencies]` / test extras named in the case or project config.
  *As implemented:* `requirements.txt` always counts. Other `requirements*.txt` files (dev, docs,
  lint) count only when the case names them in `requirement_files`, because they often pin heavy
  or wheel-less tools the tests do not need. Editable and local references (`-e .`, paths) are
  skipped, and a self-reference such as `requests[socks]` becomes that extra.
- **The project itself is never pip-installed.** Its source goes on `PYTHONPATH`, so the patched copy
  is the code that runs.
- **Wheels only** (`--only-binary=:all:`), so no `setup.py` of any dependency runs. A dependency without
  a wheel makes the image fail with the pip error, and the behaviour verdict is then `inconclusive`.
- **Network** is on only during this build, never during a test run.
- **Caching.** Images are cached by the hash above and rebuilt only when it changes.
- **Scope.** Only pure-Python projects (no compiled extension modules of their own) are supported in
  this iteration. Compiled projects such as numpy or scipy are rejected with a clear message.

**Run directories**
1. A clean copy of each project lives under `NODUS_SANDBOX_DIR/clean/<content hash>`. It is created
   once, with the ignore list `verification._IGNORE_DIRS`.
2. Each run gets `NODUS_SANDBOX_DIR/runs/<request_id>-<n>`, made with `cp -al` (hard links,
   near-instant). The patched file is **replaced** by removing the link and writing a new file, so the
   clean copy is never modified.
3. The run directory is mounted **read-only** at `/workspace`, because the hard links share content
   with the clean copy. Tests write to `/tmp` (`--basetemp=/tmp/pytest`, `HOME=/tmp`).
4. A case whose suite must write into the source tree sets `writable_workspace: true`. It then gets a
   full copy mounted read-write.

**Container flags**
- `--network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m`;
- `--memory 2g --memory-swap 2g --cpus 2 --pids-limit 256`;
- `--cap-drop ALL --security-opt no-new-privileges`;
- `--user 10001:10001 -e HOME=/tmp -e PYTHONPATH=/workspace/<source root>`;
- `--label nodus.sandbox=1 --name nodus-<request_id>-<n>`.

**Execution**
- **Command.** The case's or `NODUS_TEST_CMD`'s pytest command, plus
  `-p no:cacheprovider --basetemp=/tmp/pytest --timeout=<per-test>`.
- **Wall-clock timeout.** `NODUS_TEST_TIMEOUT` (300 s) for project suites, 60 s for characterization.
  On timeout: `docker kill`, `timed_out=True`, verdict `error`.
- **Caching.** The original run's result is cached per (clean content hash, command, image).
- **Verdict:**

  | Original | Patched | Verdict |
  |---|---|---|
  | fails | any | `inconclusive` |
  | passes | passes | `pass` |
  | passes | fails | `regression` |

- **Clean-up.**
  - In `finally`: `docker rm -f` the container and delete the run directory.
  - At startup: remove containers labelled `nodus.sandbox=1` and run directories older than 1 h.
- **Output tail.** The last pytest failure section, ≤ 1500 chars, goes into the repair prompt.

**Fallback and trust**
- `NODUS_SANDBOX=none` runs the existing subprocess runner, **only** with `NODUS_ALLOW_UNSANDBOXED=1`,
  and records `sandbox: "none"`.
- Code from a GitHub import or an upload never runs unsandboxed.
- Request-supplied `test_code` is accepted only with the Docker sandbox.

### 4.5 Characterization tests (`src/sandbox/characterize.py`, `src/sandbox/snapshot.py`)
These are for targets with no project tests. Smoke tests (import and instantiate) are not a behaviour
check: they are not offered as one, and they never count toward safe, verified or improved.

1. **Cases.** The Characterizer proposes up to 12 call cases as JSON. Each case has:
   - a setup snippet (imports and object construction; for methods, the instance);
   - a call expression;
   - optional argument names to observe for mutation.

   The model never writes expected values.
2. **Snapshots** (`snapshot.py`). After each call, take a canonical snapshot of:
   - the return value, or the exception type and message;
   - every observed argument, plus `self` for methods, after the call;
   - the output of a generator or iterator, up to 100 items.

   Canonical form:
   - primitives as-is; floats compared with `math.isclose(rel_tol=1e-9, abs_tol=1e-12)`;
   - lists and tuples kept apart; sets and dict keys sorted by their canonical form;
   - objects as `(qualified class name, canonical vars/slots)`, depth ≤ 4;
   - no `id()`, no memory addresses, no default `repr`.

   A value that cannot be snapshot (open file, socket, thread) makes the case invalid.
3. **Recording.** Run every case against the **original** in the sandbox **twice**: once with
   `PYTHONHASHSEED=0` and once with `PYTHONHASHSEED=1`. A case is dropped if:
   - the two snapshots differ;
   - its setup fails;
   - it times out (5 s per case).
4. **Coverage.** Record the line coverage of the target by the kept cases (`coverage`).
5. **Usability.** A target counts as characterized only with **≥ 3 kept cases and ≥ 50% target line
   coverage**. Otherwise `behaviour_status = "not_checked"`.
6. **Comparing.** Run the kept cases against the patched code and compare the snapshots. Any difference
   is a `regression`, and the first 3 differences go into the repair feedback.
7. **Fairness.** The suite is generated **once per target, from the original code**, and frozen before
   any refactoring.
   - In the API it is cached per (file content hash, target).
   - In the benchmark it is part of the case (§5.1), so every condition is judged by the same tests.
8. **Isolation.** Characterization runs only in the Docker sandbox.

### 4.6 Orchestrator (`src/agents/orchestrator.py`) and API (`src/api/main_api.py`)

```text
RefactoringOrchestrator.run(source, file_path, *, project=None, target=None, graph_context=True,
                            plan=False, debate_rounds=0, patch_review=False, max_attempts=1,
                            behaviour=None, seed=0) -> RefactoringResponse
```

1. **Analyse.** Reuse the existing analysis (CPG -> GNN -> findings) and `scoping.choose_scope`.
   - An explicit `target` overrides the GNN's choice.
   - `findings` are the target's findings.
   - With a `project`, build the graph summary's repository level and the external-caller index.
2. **Plan** (if `plan`). The Architect produces a `RefactoringPlan`.
3. **Debate** (if `debate_rounds > 0`; requires `plan`). For round = 1 .. `debate_rounds`:
   1. The Evaluator critiques the current plan.
   2. If it approves, stop.
   3. Otherwise the Architect revises the plan from the objections.

   The last plan is used either way. Every round is recorded in `debate`.
4. **Write.** The Programmer writes the code, using the final plan if there is one. Extract the code,
   then `scoping.splice` it into the module.
5. **Evaluate**, cheapest check first, stopping at the first failure:
   1. `ast.parse`, AST "no change", `interface_changes`;
   2. **external callers** (below);
   3. smell delta;
   4. behaviour (project tests or the frozen characterization suite, in Docker);
   5. patch review by the Evaluator, if `patch_review` is set. A rejection counts as a failed attempt.
6. **Repair.** If the attempt is not *verified* and `attempt < max_attempts`, build the Repair prompt
   from this attempt and go back to step 4. `max_attempts` counts every attempt (1–4).
7. **Stop** at the first *verified* attempt. If one is *improved*, return it. Otherwise return the best
   attempt by, in order:
   1. verified over safe over interface-and-callers-kept;
   2. fewest introduced smells;
   3. most target smells resolved.

**External-caller check** (`verification.external_breaks`)
- **What it collects.** Using `projects.ModuleIndex` and the project's ASTs, every use in *other* files
  of a name defined in the patched module. Private names (`_helper`) count too: interface checks
  ignore them, but other files may still use them. A use is one of:
  - `from mod import name`, `import mod` + `mod.name`;
  - calls of those names;
  - method calls whose receiver resolves to a class defined in the module.
- **What counts as a break**, for each use:
  - the name no longer exists in the patched module;
  - or the call site's actual arguments no longer bind to the new signature (`inspect.Signature.bind`
    on a signature rebuilt from the AST, with positional count and keyword names as written).
- **Precision.** Calls through untyped receivers that cannot be resolved are counted in
  `external_callers` but not checked. The report gives the resolved share.
- **Without a project** (single file), `external_callers = 0` and the check passes trivially; the
  response says so in `warnings`.

**`pipeline` presets** (API)
- `single`: `graph_context=True`, no plan, no debate, no patch review.
- `agents`: `graph_context=True, plan=True, debate_rounds=2, patch_review=True`. This is the pipeline
  of the project scope.
- `custom`: the parameters as given (benchmark only).

**API changes**
- **New `POST /agents/refactor`.**
  - Request fields: `source_code`, `file_path`, `project_id`, `target`, `pipeline`, `max_attempts`,
    `debate_rounds`, `patch_review`, `test_code`.
  - Returns `RefactoringResponse` and never writes to disk.
- **`/refactor-smell`** keeps its request/response contract, because the dashboard uses it. It
  delegates to the orchestrator.
  - New field `pipeline: "single" | "agents" = "single"`.
  - `max_attempts = 1 + repair_attempts`.
  - The default changes only per §5.6.
  - Dashboard fixes pass the project, so callers in other files are checked.
- **`POST /analyze-and-refactor`** is unchanged; `evaluate_pipeline.py` uses it.
- **Request IDs.** Each request gets a UUID `request_id`:
  - returned in the `X-Request-ID` header and in the body;
  - added to every log line through a `contextvars` logging filter;
  - used in the sandbox container names.
- **`GET /health`** always returns 200, with per-component status:
  - `gnn`: checkpoint and device;
  - `llm`: backend, URL, model and reachability, per role;
  - `sandbox`: Docker reachable and base image present.
- **`GET /health/ready`** returns 503 if the LLM or the sandbox is unavailable. The benchmark calls it
  first. Analysis and graphs keep working in the dashboard without the LLM.
- **Typing.** Replace with models the `Dict[str, Any]` response fields whose shape is ours:
  `llm_metrics`, `verification`, `compression_summary` and `findings`. Project endpoints that return
  plain dicts get response models.

---

## 5. Ablation benchmark

### 5.1 Cases (`src/evaluation/build_agent_cases.py` -> `data/eval/agent_cases.json`, committed)

Each case is fixed before any condition runs. It records:
- repository, commit, file, target entity and size bucket (< 60, 60–200, > 200 lines);
- the target's findings (the task text);
- the Python version and the dependency files;
- the behaviour oracle: a pytest command, or the frozen characterization suite (stored inline);
- `writable_workspace`;
- the project root, used for the repository level and the caller check.

**Sources** (pure-Python only, §4.4):

| Set | Source | Behaviour oracle |
|---|---|---|
| R | the 18 `requests` targets of `evaluate_refactoring.py` | its 5 test files |
| C | GNN-flagged top-level definitions from `django` (test-split files) and `BeautifulSoup4` | characterization |
| E | entities of the expert split (`SmellyCodeDataset`), which carry human smell labels | characterization |

Excluded: `numpy` and `scipy` (compiled extensions), and the `pysmell@*` checkouts (2015-era, mostly
Python 2).

**Eligibility** is decided on the original code only, before any refactoring:
- the oracle works: the test suite passes on the original, or characterization reaches the thresholds
  of §4.5;
- the original has at least one target smell according to `smell_delta`'s rules.

**Selection**
- Candidates are drawn in a fixed-seed random order, stratified by size bucket.
- Ineligible candidates are skipped and counted by reason.
- Selection stops at **R = all eligible of the 18, C = 60, E = 30**.
- The builder reports the funnel: drawn, dropped by reason, kept.
- The characterization suites are generated by the Characterizer with seed 0 and frozen in the case
  file.

### 5.2 Conditions

Every condition gets the identical task block (§4.3); only the listed parts differ. Every condition
runs with `max_attempts = 3`. The first attempt of each run **is** that condition's single-shot result,
so the ×1 variants need no extra runs.

| ID | Graph block (repo + entity levels) | Architect plan | Debate (≤ 2 rounds) | Patch review | ×1 variant from attempt 1 |
|---|---|---|---|---|---|
| B3 | no | no | no | no | B1 |
| S3 | yes | no | no | no | S1 (= current single agent) |
| A3 | yes | yes | no | no | A1 |
| D3 | yes | yes | yes | no | D1 |
| F3 | yes | yes | yes | yes | F1 (= `agents` preset, the full scope pipeline) |
| SN | yes | no | no | no | - (equal-compute control, below) |

**Equal-compute control (SN).** The agent pipeline spends more tokens than a single agent, so
"F3 beats S3" could just mean "more tokens help".
- **What SN is.** The single agent (S1's prompt), sampled independently N times with seeds
  `s * 100 + 70 + i`.
- **How N is chosen.** N is the smallest number whose median total tokens per case reach F3's median,
  measured on the F3 run.
- **Selection.** The first sample that is *improved* is kept (else the best by the §4.6 order), using
  the same deterministic Evaluator checks F3 uses. Its patch review is not used.
- **Why it matters.** If F3 does not beat SN, the claim is "more compute helps", not "the agents
  help".

**Run plan**
- F3 runs first, because SN's N depends on it.
- Every case × 6 conditions with seed 0.
- S3 and F3 again with seeds 1 and 2 on a fixed random subset of 30 cases, to measure run-to-run
  variation.
- The benchmark records the vLLM version, and notes that batching can make vLLM outputs slightly
  non-deterministic.

**Expected cost.** About 108 cases × 6 + 120 repeat runs ≈ 770 runs. At a median of about 1.5
attempts, 60–90 s per attempt plus about 20 s per debate round, and a concurrency of 4, that is about
7–9 hours of pod time. The builder prints its own estimate before the run starts.

### 5.3 Execution (`src/evaluation/agent_benchmark.py`)
- **Preflight.** Calls `/health/ready` and stops if the LLM or the sandbox is unavailable.
- **Flags:** `--cases data/eval/agent_cases.json --conditions B3,S3,A3,D3,F3 --seeds 0 --concurrency 4 --out reports/agent_benchmark.json`.
- **Frozen inputs.** `agent_cases.json` is written once with its SHA-256 in
  `agent_cases.meta.json`, and the hash is verified on every load.
- **Manifest.** A run writes `reports/agent_benchmark.manifest.json`, recording:
  - argv and the git commit;
  - the case-file hash and the prompt version, plus a hash of all prompt templates;
  - the model, vLLM version and sampling settings.

  A results file refuses records made with a different case file, prompt set or model.
- **Job order.** Jobs run case by case (all conditions of one case, then the next), so a partial run
  still has complete paired blocks.
- **Resumable.** Each (case, condition, seed) result is appended to the JSON as one record holding the
  full `RefactoringResponse`, and existing records are skipped. Together with the response cache
  (§4.1), a lost pod costs only the runs that were in flight.
- **Traces.** Every message of every agent is written to `reports/agent_benchmark.traces.jsonl`, for
  audit and for the qualitative examples in the thesis.
- **Cache metrics.** Before and after each condition's batch, the run records vLLM's prefix-cache
  counters (`prefix_cache_stats()`).
- **Reports.** `reports/agent_benchmark.md` and `.csv` are generated from the JSON only, with no
  hand-typed numbers.

### 5.4 Metrics (per case × condition, then aggregated)
- **Primary:** the **improved** rate (§4.2).
- **Secondary:**
  - produced code, syntax valid, changed;
  - interface preserved; external callers found, resolved share, external breaks caught;
  - safe, verified;
  - target smells fully / partly resolved; smells introduced;
  - `loc_after / loc_before` and helpers added, to detect smell "resolution" by mechanical splitting;
  - distribution of behaviour statuses;
  - debate: rounds used, share of plans changed by the critique, share approved in round 1;
  - patch review: share of deterministically passing patches it rejects.
- **Attempts:** improved or verified on the first attempt, and within 3 attempts. Never call these
  pass@1 / pass@3: pass@k means k independent samples.
- **Cost:**
  - total prompt and completion tokens over all LLM calls, by role, by step and by size bucket;
  - tokens per graph-summary level (`ContextMetrics`);
  - **cached prompt tokens and prefix-cache hit rate** per condition, from `usage` and from
    `/metrics`;
  - latency (LLM, sandbox, total) and sandbox time per attempt.
- **Breakdown:** every metric per set (R, C, E) and pooled.
- **Run-to-run variation** on the 30-case subset: how often the improved outcome flips between seeds.

### 5.5 Statistics (fixed before the run)

**Primary comparisons**, all paired on cases, on the improved outcome, at seed 0:

| # | Question | Comparison |
|---|---|---|
| 1 | does the graph summary help | S3 vs B3 |
| 2 | does the plan help | A3 vs S3 |
| 3 | does the debate help | D3 vs A3 |
| 4 | does the patch review help | F3 vs D3 |
| 5 | does the repair loop help | S3 vs S1 (attempt 1) |
| 6 | does the full scope pipeline beat the current single agent | F3 vs S3 |
| 7 | do the agents beat the same compute spent on independent samples | F3 vs SN |

- **Test.** Exact McNemar for each comparison, with a Holm correction over the seven.
- **"No difference" claims** need a TOST equivalence test with a ±5-point margin. A non-significant
  McNemar result alone is reported as "not detected", never as "equal".
- **Effect size.** Difference in proportions with a 95% paired bootstrap CI (10,000 resamples).
- **Power.** Stated in the report, not hidden. With ~108 paired cases, only differences of about 12–15
  percentage points or more are likely to be detected. Smaller effects are reported as "not
  detected", never as "no effect".

**Human review** (`src/evaluation/review_sheet.py`)
- **Sample.** A stratified random 40 cases where at least one condition reached *improved*. For each,
  the B3, S3 and F3 patches.
- **Blinding.** The sheet shows the original and the patched target in random order, with the
  condition hidden.
- **Raters.** Both team members rate independently, 1–5 on:
  - readability;
  - design improvement;
  - "behaviour obviously the same".
- **Reported.** Mean rating per condition, a Wilcoxon signed-rank test (S3 vs B3, F3 vs S3), and
  weighted Cohen's κ between the raters.
- **Why.** Smell rules can be satisfied by mechanical splitting; the ratings check that "improved"
  means better code.

### 5.6 Decision rule for the `/refactor-smell` default
Switch the default from `single` to `agents` only if **all** of these hold:
1. comparison 6 (F3 vs S3) is significant after Holm correction, in favour of F3;
2. the human design-improvement rating of F3 is not lower than S3's (the Wilcoxon test is not
   significant against F3);
3. the median latency of F3 is at most 2.5× that of S3.

Otherwise `single` stays the default and `agents` stays available. Comparison 7 decides how the
thesis may phrase the result: only if F3 also beats SN can it say the *agents* help, rather than the
extra compute. Comparisons 2–4 say which agent steps earn their cost. A step that does not help is reported as such, and can be dropped from the
preset in a later iteration. Comparison 1 decides whether the thesis can claim that the graph context
helps refactoring.

---

## 6. Order of work and acceptance criteria

**Core:** steps 0–3, 5 and 6 on set R.
**Extension:** step 4, then sets C and E, then the human review, in that order once the core is done.

**Step 0 — Platform checks** (no code). Record the results in `README_RUN.md`.
- On a fresh pod, run the manual equivalent of `setup_vllm.sh`, and record:
  - `df -h /` after the install and after the download;
  - peak VRAM and the load time;
  - that `/metrics` shows prefix-cache counters.
- The SSH tunnel works over exposed TCP; also check whether it works over `ssh.runpod.io`.
- Docker Engine runs in WSL, and `docker run --rm --network none python:3.13-slim python -c 1` works.
- Go/no-go for Qwen3.8-27B-FP8 on vLLM 0.28.0. It goes ahead only if all of these hold:
  - disk ≤ 45 GB;
  - it serves 32k context with prefix caching on;
  - a JSON-schema request returns valid JSON;
  - `enable_thinking=false` takes effect.

  Otherwise switch to the Qwen2.5-Coder-14B bf16 fallback.

**Step 1 — LLM client and RunPod scripts**
- `setup_vllm.sh` brings the model up on a fresh pod in one command.
- With `tunnel.sh` running, `/health` shows the LLM as reachable from the laptop.
- The existing `/refactor-smell` works with `NODUS_LLM_BACKEND=openai`.
- `tests/test_llm_client.py` (mocked HTTP) covers:
  - usage and cached-token parsing, and the estimated flag when usage is missing;
  - `enable_thinking=false` sent, and stray `<think>` text stripped;
  - explicit sampling parameters in the request body;
  - schema validation and its single retry;
  - `finish_reason=length` -> truncated;
  - connection error -> 503;
  - per-role overrides;
  - parsing the `/metrics` counters.

**Step 2 — Re-baseline.** Run `evaluate_refactoring.py` on the new model. Later results are compared
with this run, not with the 7B q4 numbers.

**Step 3 — Docker sandbox.** `tests/test_docker_runner.py` (skipped when Docker is unavailable):
- no network: `socket.create_connection(("1.1.1.1", 53), timeout=3)` raises;
- `while True: pass` is killed at the timeout with `timed_out=True`;
- after a success and after a timeout, no `nodus-*` container and no run directory remain;
- writes to `/workspace` (read-only) and to `/` fail, and writes to `/tmp` succeed;
- the clean copy is byte-identical after a run that replaced the patched file;
- original fails -> `inconclusive`;
- a dependency without a wheel -> the image build fails with the pip message, and the behaviour
  verdict is `inconclusive`.

**Integration check:** the `requests` suite runs in its dependency image and gives the same verdicts as
the subprocess runner on the 18 cases.

**Step 4 — Characterization**
- `tests/test_snapshot.py`:
  - canonical forms: floats, sets, dict order, nested objects, depth limit;
  - no addresses;
  - unsnapshotable values rejected.
- `tests/test_characterize.py`:
  - a behaviour-changing patch is a regression, including one that only mutates `self`;
  - a pure refactor passes;
  - a hash-order-dependent case is dropped;
  - fewer than 3 cases, or < 50% coverage -> `not_checked`;
  - the suite is generated once and reused for a second patch.

**Step 5 — Graph summary, orchestrator and API**
- `tests/test_graph_summary.py`:
  - the repository level lists importers and external call sites, nearest first, within its cap;
  - the repository level is empty for a single file;
  - without graph context, neither the repository nor the entity level appears;
  - the file level is identical with and without graph context.
- `tests/test_external_callers.py`:
  - each of these is caught: a removed name imported elsewhere; a renamed keyword used by a caller in
    another file; a private helper used from another file;
  - a compatible change (new optional parameter) passes;
  - an unused name may change;
  - an unresolvable receiver is counted but not flagged.
- `tests/test_orchestrator.py` (fake LLM, fake runner):
  - fails on attempt 1, verified on attempt 2 -> 2 attempts, with the status following §4.2;
  - the repair prompt holds only the last attempt;
  - a static-gate or external-caller failure skips the runner;
  - AST-identical output -> `no_change`;
  - truncated output is never applied;
  - `max_attempts` is respected;
  - the debate stops early on approval, stops at `debate_rounds` otherwise, and only the latest
    plan and critique reach the Revise prompt;
  - a rejecting patch review makes the attempt fail;
  - the task block is identical across conditions;
  - **all prompts of one case share a byte-identical prefix** up to the role-specific part;
  - seeds follow §4.3.
- **Compatibility.** All existing API tests pass. With the fake LLM, `/refactor-smell`
  (`pipeline="single"`) returns the same response as the pre-change implementation.

**Step 6 — Benchmark**
- `tests/test_agent_benchmark.py` covers:
  - resuming a run;
  - reading the ×1 variant from attempt 1;
  - the McNemar test, the Holm correction and TOST;
  - the bootstrap CI, on a fixed toy table;
  - SN's choice of N from F3's tokens;
  - refusal of records from a different case hash, prompt set or model;
  - a cache hit returning the identical completion.
- The full run follows §5.2, and the report is generated from the JSON.
- The §5.6 decision and its reason are recorded in `NODUS_PROJECT_CONTEXT.md`.

**Step 7 — Docs**
- `README_RUN.md`:
  - the step-0 findings;
  - RunPod setup and the tunnel;
  - Docker install in WSL and the sandbox image builds;
  - environment variables;
  - the case-builder, benchmark and review-sheet commands.
- `NODUS_PROJECT_CONTEXT.md` §5, §8, §9 and §10: updated with the measured results, including results
  that went against the pipeline.
- `workflow.md` §8 and §10: updated to match what was built.

**Applies to every step**
- complete code, no placeholders;
- `pytest` green, with the Docker tests skipping cleanly when Docker is absent;
- `flake8 --select=F,E9` clean;
- new dependencies (`httpx`) pinned in `requirements.txt`, and the sandbox tool versions pinned in the
  Dockerfile;
- secrets (pod address, API key) only in the environment, never committed;
- no step edits a script while it is running.
