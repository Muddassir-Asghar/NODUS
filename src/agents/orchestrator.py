"""
Nodus - multi-agent refactoring orchestrator (src/agents/orchestrator.py).

    analyse -> [plan -> debate] -> write -> evaluate -> [repair ...] -> best attempt

  analyse   the caller's analysis (CPG -> GNN -> findings -> scope; an explicit target overrides
            the GNN's choice) and the graph summary (repository / file / entity levels)
  plan      Architect -> RefactoringPlan (target_smells filtered to smells present in the task)
  debate    Evaluator critiques, Architect revises; stops on approval or after debate_rounds;
            only the latest plan and critique reach the Revise prompt
  write     Programmer -> one fenced block -> splice into the module
  evaluate  cheapest first, stopping at the first failure:
              syntax, AST "no change", interface -> external callers -> smell delta ->
              behaviour (project tests / frozen characterization suite, Docker) -> patch review
  repair    a non-verified attempt goes back to the Programmer with the *last* attempt's code,
            problems and failing output only (trajectory reduction), up to max_attempts in total
  stop      at the first verified attempt; return an improved one if any, else the best by
            (verified > safe > interface-and-callers-kept, fewest introduced smells, most target
            smells resolved)

Every prompt of a case shares a byte-identical prefix (system, task block, graph block); the
role-specific part comes last (prompts.py). Seeds: attempt n of seed s uses s*100+n, the plan
s*100+50 and debate round r s*100+50+r.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from src.agents import prompts
from src.agents.graph_summary import GraphSummary
from src.agents.llm_client import Completion, LLMError
from src.agents.schemas import (AttemptRecord, BehaviourRun, ContextMetrics, DebateRound, Diagnosis, LLMUsage,
                                PatchVerdict, PlanCritique, PlanOption, PlanOptions, RefactoringPlan,
                                RefactoringResponse, Verification)
from src.api import repo_patch as rp
from src.api import verification as ver
from src.api.compression import estimate_tokens
from src.api.ollama_client import plan_generation
from src.api.scoping import RefactorScope, splice

logger = logging.getLogger("nodus.orchestrator")

PRESETS: Dict[str, Dict[str, Any]] = {
    "single": dict(graph_context=True, plan=False, debate_rounds=0, patch_review=False),
    "agents": dict(graph_context=True, plan=True, debate_rounds=2, patch_review=True),
}
PLAN_TOKENS = 1200
CRITIQUE_TOKENS = 800
REVIEW_TOKENS = 800
# M4 diagnosis: at 800 tokens 54 of 127 diagnoses on the A40 dev run (2026-12-05) were cut off and
# lost (valid ones: median 264, max 794 tokens); a diagnosis quotes code from the failing diff, so it
# needs more room than a plan critique. 2000 is a cap, not a target: short answers stay short.
DIAGNOSIS_TOKENS = 2000
OPENAI_OUTPUT_MARGIN = 256
ERR_TRUNCATED = "The model's answer was cut off at the generation limit; it is never applied."
ERR_NO_CODE = "The model did not return a Python code block."
ERR_INVALID = "invalid Python"


# ------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------
@dataclass
class TaskInput:
    """What the analysis produced for one refactoring task (built by the caller)."""
    source: str
    rel: str                                    # repository-relative path of the module
    scope: RefactorScope
    findings: List[str]                         # GNN findings of the target, one line each
    summary: GraphSummary
    sources: Optional[Dict[str, str]] = None    # the project (other files), for the caller check
    warnings: List[str] = field(default_factory=list)
    mode: str = "entity"                        # "entity" | "repository" (R1: callers may be edited too)
    call_sites: List[Any] = field(default_factory=list)   # repository mode: repo_patch.CallSite


class Behaviour(Protocol):
    """A behaviour check: project tests or the frozen characterization suite."""
    async def prepare(self, task: TaskInput) -> List[LLMUsage]: ...
    # ``files`` (repository mode only): the other files the patch changes
    async def check(self, original: str, patched: str, attempt: int,
                    files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]: ...


class NoBehaviour:
    async def prepare(self, task: TaskInput) -> List[LLMUsage]:
        return []

    async def check(self, original: str, patched: str, attempt: int,
                    files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
        return None


class CallableBehaviour:
    """Wraps a (blocking) function (original, patched, attempt) -> BehaviourRun | None; run in a thread."""

    def __init__(self, fn: Callable[[str, str, int], Optional[BehaviourRun]],
                 prepare: Optional[Callable[[TaskInput], Awaitable[List[LLMUsage]]]] = None):
        self.fn, self._prepare = fn, prepare

    async def prepare(self, task: TaskInput) -> List[LLMUsage]:
        return await self._prepare(task) if self._prepare else []

    async def check(self, original: str, patched: str, attempt: int,
                    files: Optional[Dict[str, str]] = None) -> Optional[BehaviourRun]:
        if files:
            return await asyncio.to_thread(self.fn, original, patched, attempt, files)
        return await asyncio.to_thread(self.fn, original, patched, attempt)


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
_BLOCK_RE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> Tuple[str, str]:
    """(code, explanation): the longest fenced Python block, or the whole answer if it is valid
    Python; code "" when there is none (never guessed)."""
    blocks = list(_BLOCK_RE.finditer(text))
    if blocks:
        best = max(blocks, key=lambda m: len(m.group(1)))
        explanation = (text[:blocks[0].start()] + text[best.end():]).strip()
        return best.group(1).strip("\n"), explanation
    if text.strip() and ver.syntax_error(text) is None:
        return text.strip("\n"), ""
    return "", text.strip()


def measured_smells(code: str, target: Optional[str]) -> List[str]:
    """The task's target smells: oracle metric + design rules inside the target."""
    try:
        found = ver.metric_smells(code)
    except SyntaxError:
        return []
    return sorted(f"{t} @ {e}" for t, e in found if ver._in_target(e, target))


def behaviour_status(run: Optional[BehaviourRun]) -> str:
    if run is None:
        return "not_checked"
    if run.verdict == "pass":
        return "tests_pass" if run.kind == "project_tests" else "characterized_pass"
    if run.verdict == "regression":
        return "regression"
    return "inconclusive"


def _usage(c: Completion, role: str, step: str) -> LLMUsage:
    return LLMUsage(role=role, step=step, model=c.model, prompt_tokens=c.prompt_tokens,
                    cached_prompt_tokens=c.cached_prompt_tokens, completion_tokens=c.completion_tokens,
                    estimated=c.estimated, latency_ms=round(c.latency_ms, 1), finish_reason=c.finish_reason)


def _top_names(code: str) -> set:
    try:
        return {n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    except SyntaxError:
        return set()


def _smell_type(s: str) -> str:
    return s.split(" @ ", 1)[0].strip().lower()


def _level(v: Optional[Verification]) -> int:
    if v is None:
        return -1
    if v.improved:
        return 4
    if v.verified:
        return 3
    if v.safe:
        return 2
    if v.syntax_ok and v.changed and v.interface_preserved and not v.target_missing and not v.external_breaks:
        return 1
    return 0


# ------------------------------------------------------------------------------------------
# orchestrator
# ------------------------------------------------------------------------------------------
Writer = Callable[[int, Optional[AttemptRecord]], Awaitable[Completion]]


class RefactoringOrchestrator:
    """``writer`` replaces the Programmer call (n, previous attempt) -> Completion; /refactor-smell's
    ``single`` pipeline uses it to keep the Iteration 1 prompts until the §5.6 decision."""

    def __init__(self, llm: Any, *, max_ctx: Optional[int] = None, backend: Optional[str] = None,
                 model: Optional[str] = None, writer: Optional[Writer] = None,
                 trace: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.llm = llm
        ep = getattr(llm, "endpoint", None)
        self.max_ctx = int(max_ctx or getattr(ep, "max_ctx", 32768))
        self.backend = backend or getattr(ep, "backend", "openai")
        self.model = model or getattr(ep, "model", "unknown")
        self.writer = writer
        self.trace = trace

    # ---------------------------------------------------------------- LLM calls
    async def _call(self, msgs, *, role: str, step: str, temperature: float, max_tokens: int, seed: int,
                    schema=None) -> Tuple[Completion, LLMUsage]:
        comp = await self.llm.complete(msgs, role=role, temperature=temperature, max_tokens=max_tokens,
                                       seed=seed, json_schema=schema)
        usage = _usage(comp, role, step)
        if self.trace is not None:
            self.trace({"role": role, "step": step, "seed": seed, "messages": msgs, "text": comp.text,
                        "usage": usage.model_dump()})
        return comp, usage

    def _write_budget(self, msgs, out_basis: str) -> Tuple[int, int]:
        """(max_tokens, estimated prompt tokens) for a Programmer call."""
        system, user = msgs[0]["content"], msgs[1]["content"]
        _, num_predict, est = plan_generation(user, system, out_basis, self.max_ctx)
        if self.backend == "openai":
            # vLLM reserves nothing for max_tokens up front: let the answer use the rest of the context
            num_predict = max(num_predict, self.max_ctx - est - OPENAI_OUTPUT_MARGIN)
        return num_predict, est

    # ---------------------------------------------------------------- main entry
    async def run(self, task: TaskInput, *, pipeline: str = "custom", graph_context: bool = True, plan: bool = False,
                  debate_rounds: int = 0, patch_review: bool = False, max_attempts: int = 1,
                  behaviour: Optional[Behaviour] = None, seed: int = 0, request_id: Optional[str] = None,
                  exhaustive: bool = False, stop_on_unusable: bool = False,
                  attempt_seed_offset: int = 0, stop_at: str = "verified", explain_smells: bool = False,
                  review_mode: str = "veto", plan_candidates: int = 0,
                  diagnose: bool = False) -> RefactoringResponse:
        """``exhaustive`` runs every deterministic check on every attempt instead of stopping at
        the first failure, and ``stop_on_unusable`` ends the loop at an attempt without usable code
        (truncated, no block, invalid Python): both are the Iteration 1 /refactor-smell semantics.
        ``attempt_seed_offset`` shifts the Programmer seeds to s*100+offset+n (the benchmark's
        equal-compute control draws sample i with offset 69+i, i.e. seed s*100+70+i).

        Agents v2 (instructions_agents_v2.md; the defaults keep the Iteration 2 behaviour):
          stop_at          "verified" (Iteration 2) or "improved": a verified attempt that removed no
                           target smell gets a repair round asking for it (S1)
          explain_smells   new / remaining smells carry the rule that fired and a hint (S2)
          review_mode      "veto" (Iteration 2: a rejecting review fails the attempt) or "advise":
                           verified is deterministic only, and a rejection sends the patch back with
                           the review's concerns (M2)
          plan_candidates  K > 0: the Architect proposes K plans with different strategies, a
                           deterministic pre-check drops plans whose helpers would trip a smell
                           rule, the Programmer writes each surviving plan and repairs go to the
                           best attempt; replaces plan / debate (M3)
          diagnose         before each repair the Evaluator explains the failure and names the change
                           to make (M4)
        With K plans an attempt budget of max_attempts means K initial writes + (max_attempts - 1)
        repairs."""
        if stop_at not in ("verified", "improved"):
            raise ValueError(f"stop_at must be 'verified' or 'improved', not {stop_at!r}")
        if review_mode not in ("veto", "advise"):
            raise ValueError(f"review_mode must be 'veto' or 'advise', not {review_mode!r}")
        plan_candidates = max(0, min(4, int(plan_candidates)))
        t_start = time.perf_counter()
        rid = request_id or uuid.uuid4().hex
        behaviour = behaviour or NoBehaviour()
        max_attempts = max(1, min(4, int(max_attempts)))
        debate_rounds = max(0, min(2, int(debate_rounds))) if plan else 0
        scope = task.scope
        target = scope.name if scope.mode == "entity" else None
        target_smells = measured_smells(task.source, target)
        kind = self._kind(task.source, scope)
        repo = task.mode == "repository"
        if repo and scope.mode != "entity":
            raise ValueError("repository mode needs an entity target")
        task_obj = prompts.Task(
            module=task.rel, scope_mode=scope.mode, target=scope.name, kind=kind, start=scope.start, end=scope.end,
            target_source=scope.target, outline=scope.outline if scope.mode == "entity" else "",
            findings=task.findings, measured_smells=target_smells, mode=task.mode, call_sites=task.call_sites)
        task_text = prompts.task_block(task_obj)
        system = prompts.system_for(task_obj)
        graph_text = task.summary.graph_block() if graph_context else ""
        warnings = list(task.warnings)
        if task.sources is None or len(task.sources) < 2:
            warnings.append("Single file: callers in other files were not checked.")
        planning_usage: List[LLMUsage] = []
        planning_usage += await behaviour.prepare(task)

        def msgs(role_part: str):
            return prompts.messages(system, task_text, graph_text, role_part)

        # ---- plan + debate, or (v2) alternative plans
        the_plan: Optional[RefactoringPlan] = None
        debate: List[DebateRound] = []
        options: List[PlanOption] = []
        rejected: List[str] = []
        survivors: List[Tuple[int, PlanOption]] = []
        if plan_candidates > 0:
            options = await self._plan_options(msgs(prompts.role_architect_options(plan_candidates)),
                                               seed * 100 + 50, target_smells, task.findings, planning_usage,
                                               warnings)
            survivors, rejected = self._precheck(options)
            if options and not survivors:
                warnings.append("every plan failed the deterministic pre-check; writing without a plan")
        elif plan:
            the_plan = await self._plan(msgs(prompts.role_architect()), "plan", seed * 100 + 50, target_smells,
                                        task.findings, planning_usage, warnings)
            for r in range(1, debate_rounds + 1):
                if the_plan is None:
                    break
                try:
                    c, u = await self._call(msgs(prompts.role_critique(the_plan)), role="evaluator", step="critique",
                                            temperature=0.0, max_tokens=CRITIQUE_TOKENS, seed=seed * 100 + 50 + r,
                                            schema=PlanCritique)
                    planning_usage.append(u)
                except LLMError as e:
                    warnings.append(f"plan critique (round {r}) failed: {e}")
                    break
                critique: PlanCritique = c.parsed
                debate.append(DebateRound(round=r, plan=the_plan, critique=critique))
                if critique.approve:
                    break
                revised = await self._plan(msgs(prompts.role_revise(the_plan, critique.objections)), "revise",
                                           seed * 100 + 50 + r, target_smells, task.findings, planning_usage, warnings)
                if revised is not None:
                    the_plan = revised

        # ---- write / evaluate / repair
        attempts: List[AttemptRecord] = []
        failure_status: Optional[int] = None
        last: Optional[AttemptRecord] = None
        out_basis = scope.target if scope.mode == "entity" else task.source
        if repo:     # the answer may rewrite the target and every call site
            out_basis = "\n".join([scope.target] + [cs.source for cs in task.call_sites])
        # initial writes: one per surviving plan (v2), else one with the (optional) single plan
        initial: List[Tuple[Optional[int], Optional[RefactoringPlan]]] = (
            [(i, p) for i, p in survivors] if survivors else [(None, the_plan)])
        plan_of: Dict[Optional[int], Optional[RefactoringPlan]] = dict(initial)
        total = len(initial) - 1 + max_attempts

        def done(rec: AttemptRecord) -> bool:
            v = rec.verification
            if v is None:
                return False
            ok = v.improved if (stop_at == "improved" and target_smells) else v.verified
            if ok and review_mode == "advise" and v.patch_review is not None and not v.patch_review.approve:
                ok = False
            return ok

        for n in range(1, total + 1):
            is_initial = n <= len(initial)
            kind_n = "initial" if is_initial else "repair"
            step = "write" if is_initial else "repair"
            a_seed = seed * 100 + attempt_seed_offset + n
            # a repair continues the previous attempt; with several plans, the best one so far
            base = None if is_initial else (self._choose(attempts) if len(initial) > 1 else last)
            p_idx = initial[n - 1][0] if is_initial else (base.plan_index if base is not None else None)
            cur_plan = plan_of.get(p_idx, the_plan)
            diagnosis: Optional[Diagnosis] = None
            extra_usage: List[LLMUsage] = []
            try:
                if self.writer is not None:
                    comp = await self.writer(n, last)
                    usage = _usage(comp, "programmer", step)
                else:
                    if base is None or base.code is None:
                        role_part = prompts.role_programmer(cur_plan, repository=True) if repo else \
                            prompts.role_programmer(cur_plan)
                    else:
                        probs, tail = self._repair_problems(base, stop_at, review_mode, explain_smells,
                                                            target_smells)
                        if diagnose:
                            diagnosis, du = await self._diagnose(task, base, cur_plan, probs, tail, msgs,
                                                                 seed * 100 + 60 + n, warnings)
                            extra_usage += du
                        diag_text = (f"Cause: {diagnosis.cause}\nChange: {diagnosis.change}"
                                     if diagnosis is not None else None)
                        role_part = (prompts.role_repair(cur_plan, base.code, probs, tail, diag_text, repository=True)
                                     if repo else prompts.role_repair(cur_plan, base.code, probs, tail, diag_text))
                    m = msgs(role_part)
                    max_tokens, est = self._write_budget(m, out_basis)
                    if est + 256 > self.max_ctx:
                        raise LLMError(f"prompt too large for the model context ({est} tokens > {self.max_ctx})",
                                       status=413)
                    comp, usage = await self._call(m, role="programmer", step=step, temperature=0.2,
                                                   max_tokens=max_tokens, seed=a_seed)
            except LLMError as e:
                attempts.append(AttemptRecord(number=n, kind=kind_n, seed=a_seed, usage=extra_usage, truncated=False,
                                              verification=None, error=f"LLM call failed: {e}", plan_index=p_idx,
                                              diagnosis=diagnosis))
                failure_status = failure_status or (413 if e.status == 413 else 503)
                break
            evaluate = self._evaluate_repository if repo else self._evaluate
            rec = await evaluate(task, n, kind_n, a_seed, comp, usage, target, target_smells,
                                 behaviour, cur_plan, patch_review, exhaustive, (task_text, graph_text),
                                 explain_smells=explain_smells, review_mode=review_mode, system=system)
            rec.plan_index, rec.diagnosis = p_idx, diagnosis
            rec.usage = extra_usage + rec.usage
            attempts.append(rec)
            last = rec
            if done(rec):
                break
            if stop_on_unusable and rec.module is None:
                break

        chosen = self._choose(attempts)
        if options and chosen is not None and chosen.plan_index is not None:
            the_plan = plan_of.get(chosen.plan_index)
        status = self._status(attempts, chosen)
        if status == "failed" and failure_status is None:
            failure_status = 422
        total_usage = planning_usage + [u for a in attempts for u in a.usage]
        cached = [u.cached_prompt_tokens for u in total_usage]
        ctx = ContextMetrics(scope=scope.mode, target=target, graph_context=graph_context,
                             repo_level_tokens=task.summary.repo_tokens if graph_context else 0,
                             file_level_tokens=task.summary.file_tokens,
                             entity_level_tokens=task.summary.entity_tokens if graph_context else 0,
                             entity_level_nodes=task.summary.entity_nodes if graph_context else 0,
                             raw_target_tokens=estimate_tokens(scope.target))
        resp = RefactoringResponse(
            request_id=rid, pipeline=pipeline if pipeline in ("single", "agents", "custom") else "custom",
            status=status, plan=the_plan, debate=debate,
            final_code=chosen.module if chosen is not None else None,
            final_files=dict(chosen.files) if chosen is not None else {}, mode="repository" if repo else "entity",
            chosen_attempt=chosen.number if chosen is not None else None, attempts=attempts, context=ctx,
            target_smells=target_smells, planning_usage=planning_usage,
            total_prompt_tokens=sum(u.prompt_tokens for u in total_usage),
            total_cached_prompt_tokens=None if (not cached or any(c is None for c in cached)) else sum(cached),
            total_completion_tokens=sum(u.completion_tokens for u in total_usage),
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 1),
            model=self.model, prompt_version=prompts.PROMPT_VERSION, warnings=warnings,
            failure_status=failure_status, plans=options, plans_rejected=rejected)
        return resp

    # ---------------------------------------------------------------- steps
    @staticmethod
    def _kind(code: str, scope: RefactorScope) -> str:
        if scope.mode != "entity":
            return "module"
        try:
            for n in ast.parse(code).body:
                if getattr(n, "name", None) == scope.name:
                    return "class" if isinstance(n, ast.ClassDef) else "function"
        except SyntaxError:
            pass
        return "function"

    async def _plan(self, m, step: str, seed: int, target_smells: Sequence[str], findings: Sequence[str],
                    usage: List[LLMUsage], warnings: List[str]) -> Optional[RefactoringPlan]:
        try:
            c, u = await self._call(m, role="architect", step=step, temperature=0.2, max_tokens=PLAN_TOKENS,
                                    seed=seed, schema=RefactoringPlan)
        except LLMError as e:
            warnings.append(f"Architect {step} failed: {e}")
            return None
        usage.append(u)
        p: RefactoringPlan = c.parsed
        allowed = {_smell_type(s) for s in target_smells}
        text = " ".join(findings).lower()
        kept = [s for s in p.target_smells if _smell_type(s) in allowed or _smell_type(s) in text]
        if len(kept) != len(p.target_smells):
            dropped = [s for s in p.target_smells if s not in kept]
            warnings.append(f"plan smells not in the findings dropped: {', '.join(dropped)}")
        return p.model_copy(update={"target_smells": kept})

    async def _plan_options(self, m, seed: int, target_smells: Sequence[str], findings: Sequence[str],
                            usage: List[LLMUsage], warnings: List[str]) -> List[PlanOption]:
        """The Architect's alternative plans (v2), with target smells filtered like _plan."""
        try:
            c, u = await self._call(m, role="architect", step="plan", temperature=0.2,
                                    max_tokens=PLAN_TOKENS * 3, seed=seed, schema=PlanOptions)
        except LLMError as e:
            warnings.append(f"Architect plan options failed: {e}")
            return []
        usage.append(u)
        allowed = {_smell_type(s) for s in target_smells}
        text = " ".join(findings).lower()
        out = []
        for p in c.parsed.plans:
            kept = [s for s in p.target_smells if _smell_type(s) in allowed or _smell_type(s) in text]
            out.append(p.model_copy(update={"target_smells": kept}))
        return out

    @staticmethod
    def _precheck(options: Sequence[PlanOption]) -> Tuple[List[Tuple[int, PlanOption]], List[str]]:
        """Deterministic plan pre-check (v2): drop a plan whose planned helpers would trip the Long
        Parameter List rule, a plan that repeats an earlier plan's strategy, and a plan that names no
        smell it removes."""
        survivors: List[Tuple[int, PlanOption]] = []
        rejected: List[str] = []
        seen = set()
        for i, p in enumerate(options):
            why = ver.helper_signature_problems(p.helper_signatures)
            strat = " ".join(p.strategy.lower().split())
            if strat in seen:
                why.append(f"repeats the strategy '{p.strategy}'")
            if not p.target_smells:
                why.append("names no measured smell it removes")
            if why:
                rejected.append(f"plan {i + 1} ({p.strategy}): " + "; ".join(why))
            else:
                survivors.append((i, p))
                seen.add(strat)
        return survivors, rejected

    @staticmethod
    def _repair_problems(base: AttemptRecord, stop_at: str, review_mode: str, explain: bool,
                         target_smells: Sequence[str]) -> Tuple[List[str], str]:
        """(problems, failing output tail) the repair prompt shows for ``base``."""
        v = base.verification
        tail = (v.behaviour.output_tail if v and v.behaviour else "") or ""
        probs = list((v.problems if v else []) or ([base.error] if base.error else []))
        if v is not None and v.verified and not v.improved and stop_at == "improved" and target_smells:
            still = list(v.smells_remaining) or list(target_smells)
            if explain and base.module:
                still = ver.explain_smells(base.module, still)
            probs.append(prompts.NOT_IMPROVED + " " + "; ".join(still))
        if review_mode == "advise" and v is not None and v.patch_review is not None and not v.patch_review.approve:
            probs.append("patch review concerns: " + "; ".join(v.patch_review.concerns[:5] or ["(none given)"]))
        return probs, tail

    async def _diagnose(self, task: TaskInput, base: AttemptRecord, plan: Optional[RefactoringPlan],
                        probs: Sequence[str], tail: str, msgs, seed: int,
                        warnings: List[str]) -> Tuple[Optional[Diagnosis], List[LLMUsage]]:
        scope = task.scope
        if task.mode == "repository":
            diff = self._repo_diff(task, base.module, base.files)
        else:
            before = scope.target if scope.mode == "entity" else task.source
            after = base.code if scope.mode == "entity" else (base.module or base.code or "")
            diff = prompts.target_diff(before, after or "", scope.name)
        try:
            c, u = await self._call(msgs(prompts.role_diagnosis(plan, diff, probs, tail)), role="evaluator",
                                    step="diagnose", temperature=0.0, max_tokens=DIAGNOSIS_TOKENS, seed=seed,
                                    schema=Diagnosis)
        except LLMError as e:
            warnings.append(f"diagnosis failed: {e}")
            return None, []
        return c.parsed, [u]

    async def _evaluate(self, task: TaskInput, n: int, kind: str, seed: int, comp: Completion, usage: LLMUsage,
                        target: Optional[str], target_smells: Sequence[str], behaviour: Behaviour,
                        plan: Optional[RefactoringPlan], patch_review: bool, exhaustive: bool,
                        prefix: Tuple[str, str], explain_smells: bool = False,
                        review_mode: str = "veto", system: str = prompts.SYSTEM) -> AttemptRecord:
        rec = AttemptRecord(number=n, kind=kind, seed=seed, usage=[usage], truncated=comp.truncated,
                            verification=None, raw_answer=comp.text)
        if comp.truncated:
            rec.error = ERR_TRUNCATED
            return rec
        code, explanation = extract_code(comp.text)
        rec.explanation = explanation or None
        if not code:
            rec.error = ERR_NO_CODE
            return rec
        rec.code = code
        scope, original = task.scope, task.source
        problems: List[str] = []
        snippet_err = ver.syntax_error(code)
        module = code
        if snippet_err is None:
            try:
                module, notes = splice(original, scope, code)
                rec.notes = notes
            except (SyntaxError, ValueError) as e:
                snippet_err = str(e)
        module_err = snippet_err or ver.syntax_error(module)
        rec.module = module if module_err is None else None
        v = dict(syntax_ok=module_err is None, changed=False, interface_preserved=False, removed=[], incompatible=[],
                 target_missing=False, external_callers=0, external_resolved=0, external_breaks=[],
                 smells_resolved=[], smells_remaining=[], smells_introduced=[], target_smells_resolved=[],
                 loc_before=len(scope.target.splitlines()), loc_after=len(code.splitlines()), helpers_added=0,
                 behaviour=None, behaviour_status="not_checked", patch_review=None, problems=problems,
                 safe=False, verified=False, improved=False)
        if module_err is not None:
            problems.append(f"{ERR_INVALID} ({module_err})")
            rec.error = problems[-1]
            rec.verification = Verification(**v)
            return rec

        def finish() -> AttemptRecord:
            v["safe"] = bool(v["syntax_ok"] and v["changed"] and v["interface_preserved"] and not v["target_missing"]
                             and not v["external_breaks"]
                             and v["behaviour_status"] in ("tests_pass", "characterized_pass"))
            # advise (v2): the review never decides verified; a rejection sends the patch back instead
            review_ok = review_mode == "advise" or v["patch_review"] is None or v["patch_review"].approve
            v["verified"] = bool(v["safe"] and not v["smells_introduced"] and review_ok
                                 and not any(p.startswith("patch review") for p in problems))
            v["improved"] = bool(v["verified"] and v["target_smells_resolved"])
            rec.verification = Verification(**v)
            return rec

        stop = not exhaustive
        # 1. no change / interface
        v["changed"] = not ver.ast_unchanged(original, module)
        if not v["changed"]:
            problems.append("the code is unchanged (AST-identical)")
            if stop:
                return finish()
        iface = ver.interface_changes(original, module)
        v["removed"], v["incompatible"] = iface["removed"], iface["changed"]
        v["interface_preserved"] = not (iface["removed"] or iface["changed"])
        v["target_missing"] = target is not None and target not in _top_names(module)
        v["helpers_added"] = len(_top_names(module) - _top_names(original))
        if v["target_missing"]:
            problems.append(f"target '{target}' was renamed or removed")
        if iface["removed"]:
            problems.append("public names removed: " + ", ".join(iface["removed"]))
        if iface["changed"]:
            problems.append("incompatible signatures: " + ", ".join(iface["changed"]))
        if stop and (v["target_missing"] or not v["interface_preserved"]):
            return finish()
        # 2. external callers
        if task.sources and len(task.sources) > 1:
            ext = await asyncio.to_thread(ver.external_breaks, task.sources, task.rel, original, module)
            v["external_callers"], v["external_resolved"], v["external_breaks"] = \
                ext["external_callers"], ext["resolved"], ext["breaks"]
            if ext["breaks"]:
                problems.append("callers in other files break: " + "; ".join(ext["breaks"][:5]))
                if stop:
                    return finish()
        # 3. smell delta
        sd = ver.smell_delta(original, module, target)
        v["smells_resolved"], v["smells_remaining"], v["smells_introduced"] = \
            sd["resolved"], sd["remaining"], sd["introduced"]
        v["target_smells_resolved"] = [s for s in sd["resolved"] if s in set(target_smells)]
        if sd["introduced"]:
            problems.append("new smells: " + ("; ".join(ver.explain_smells(module, sd["introduced"])) if explain_smells
                                              else ", ".join(sd["introduced"])))
            if stop:
                return finish()
        # 4. behaviour
        run = await behaviour.check(original, module, n)
        v["behaviour"] = run
        v["behaviour_status"] = behaviour_status(run)
        if v["behaviour_status"] == "regression":
            problems.append("tests regressed" if run.kind == "project_tests" else
                            "characterization regression (behaviour differs from the original)")
        elif run is not None and v["behaviour_status"] == "inconclusive":
            problems.append(f"behaviour inconclusive ({run.verdict})")
        if stop and v["behaviour_status"] in ("regression",):
            return finish()
        # 5. patch review (only after every deterministic check passed)
        deterministic_ok = (v["changed"] and v["interface_preserved"] and not v["target_missing"]
                            and not v["external_breaks"] and not v["smells_introduced"]
                            and v["behaviour_status"] in ("tests_pass", "characterized_pass"))
        if patch_review and deterministic_ok:
            before_t = scope.target if scope.mode == "entity" else original
            diff = prompts.target_diff(before_t, code if scope.mode == "entity" else module, scope.name)
            behaviour_text = (f"{run.kind} {run.verdict} ({run.command})" if run is not None else "not checked")
            try:
                c, u = await self._call(
                    prompts.messages(prompts.SYSTEM, *prefix, prompts.role_patch_review(plan, diff, behaviour_text)),
                    role="evaluator", step="patch_review", temperature=0.0, max_tokens=REVIEW_TOKENS, seed=seed,
                    schema=PatchVerdict)
                rec.usage.append(u)
                v["patch_review"] = c.parsed
                if not c.parsed.approve and review_mode == "veto":
                    problems.append("patch review rejected: " + "; ".join(c.parsed.concerns[:5]))
            except LLMError as e:
                if review_mode == "veto":
                    problems.append(f"patch review failed ({e})")
                else:
                    rec.notes.append(f"patch review failed ({e})")
        return finish()

    # ---------------------------------------------------------------- repository mode (R1)
    @staticmethod
    def _repo_sources(task: TaskInput) -> Dict[str, str]:
        return {**(task.sources or {}), task.rel: task.source}

    def _repo_diff(self, task: TaskInput, module: Optional[str], files: Dict[str, str]) -> str:
        after = {**files, task.rel: module or task.source}
        return rp.multi_diff(self._repo_sources(task), after)

    @staticmethod
    def _blocks_text(blocks: Sequence[rp.Block]) -> str:
        """The answer's blocks in canonical labelled form (what a repair prompt shows)."""
        return "\n\n".join(f"```python\n# file: {b.file}\n# entity: {b.entity}\n{b.code.strip(chr(10))}\n```"
                            for b in blocks)

    async def _evaluate_repository(self, task: TaskInput, n: int, kind: str, seed: int, comp: Completion,
                                   usage: LLMUsage, target: Optional[str], target_smells: Sequence[str],
                                   behaviour: Behaviour, plan: Optional[RefactoringPlan], patch_review: bool,
                                   exhaustive: bool, prefix: Tuple[str, str], explain_smells: bool = False,
                                   review_mode: str = "veto", system: str = prompts.SYSTEM) -> AttemptRecord:
        """Repository mode: the answer is labelled blocks for the target and its call sites. Checks,
        cheapest first: the blocks apply and parse, the AST changed, repository_check (public
        interface, call-site signatures, every caller in the patched repository binds, smells in every
        changed module), behaviour on the patched repository (project tests / boundary
        characterization), then the patch review."""
        rec = AttemptRecord(number=n, kind=kind, seed=seed, usage=[usage], truncated=comp.truncated,
                            verification=None, raw_answer=comp.text)
        if comp.truncated:
            rec.error = ERR_TRUNCATED
            return rec
        scope, original = task.scope, task.source
        parsed = rp.parse_blocks(comp.text, default=(task.rel, scope.name))
        rec.explanation = parsed.explanation or None
        if not parsed.blocks:
            rec.error = ERR_NO_CODE + (" " + "; ".join(parsed.errors) if parsed.errors else "")
            return rec
        rec.code = self._blocks_text(parsed.blocks)
        sources = self._repo_sources(task)
        editable = {(task.rel, scope.name)} | {(cs.file, cs.entity) for cs in task.call_sites}
        applied = await asyncio.to_thread(rp.apply_blocks, sources, parsed.blocks, editable)
        rec.notes = applied.notes
        problems: List[str] = list(parsed.errors) + list(applied.errors)
        module = applied.files.get(task.rel, original)
        rec.module = module
        rec.files = {f: c for f, c in applied.files.items() if f != task.rel}
        new_target = rp.entity_source(module, scope.name)
        v = dict(syntax_ok=not any("invalid Python" in e for e in applied.errors), changed=False,
                 interface_preserved=False, removed=[], incompatible=[], target_missing=False, external_callers=0,
                 external_resolved=0, external_breaks=[], smells_resolved=[], smells_remaining=[],
                 smells_introduced=[], target_smells_resolved=[], loc_before=len(scope.target.splitlines()),
                 loc_after=len(new_target[2].splitlines()) if new_target else 0, helpers_added=0, behaviour=None,
                 behaviour_status="not_checked", patch_review=None, problems=problems,
                 files_changed=sorted(applied.files), signature_changes=[], safe=False, verified=False, improved=False)
        patch_ok = not parsed.errors and not applied.errors

        def finish() -> AttemptRecord:
            v["safe"] = bool(patch_ok and v["syntax_ok"] and v["changed"] and v["interface_preserved"]
                             and not v["target_missing"] and not v["external_breaks"]
                             and v["behaviour_status"] in ("tests_pass", "characterized_pass"))
            review_ok = review_mode == "advise" or v["patch_review"] is None or v["patch_review"].approve
            v["verified"] = bool(v["safe"] and not v["smells_introduced"] and review_ok
                                 and not any(p.startswith("patch review") for p in problems))
            v["improved"] = bool(v["verified"] and v["target_smells_resolved"])
            rec.verification = Verification(**v)
            return rec

        stop = not exhaustive
        if not patch_ok and (stop or not applied.files):
            rec.error = problems[0] if problems else None
            return finish()
        # 1. no change
        v["changed"] = any(not ver.ast_unchanged(sources[f], c) for f, c in applied.files.items())
        if not v["changed"]:
            problems.append("the code is unchanged (AST-identical)")
            if stop:
                return finish()
        # 2. interface, call-site signatures, callers, smells
        chk = await asyncio.to_thread(ver.repository_check, sources, applied.files, task.rel, scope.name,
                                      applied.edited)
        v["removed"], v["incompatible"] = chk["removed"], chk["incompatible"]
        v["signature_changes"] = chk["signature_changes"]
        v["interface_preserved"] = not (chk["removed"] or chk["incompatible"] or chk["signature_changes"])
        v["target_missing"] = chk["target_missing"]
        v["helpers_added"] = len(_top_names(module) - _top_names(original))
        v["external_callers"], v["external_resolved"] = chk["external_callers"], chk["external_resolved"]
        v["external_breaks"] = chk["breaks"]
        if v["target_missing"]:
            problems.append(f"target '{scope.name}' was renamed or removed")
        if chk["removed"]:
            problems.append("public names removed: " + ", ".join(chk["removed"]))
        if chk["incompatible"]:
            problems.append("incompatible public signatures: " + ", ".join(chk["incompatible"]))
        if chk["signature_changes"]:
            problems.append("call-site entities changed their signatures: " + "; ".join(chk["signature_changes"]))
        if chk["breaks"]:
            problems.append("call sites that no longer fit: " + "; ".join(chk["breaks"][:5]))
        if stop and (v["target_missing"] or not v["interface_preserved"] or chk["breaks"]):
            return finish()
        sd = chk["smells"]
        v["smells_resolved"], v["smells_remaining"], v["smells_introduced"] = \
            sd["resolved"], sd["remaining"], sd["introduced"]
        v["target_smells_resolved"] = [s for s in sd["resolved"] if s in set(target_smells)]
        if sd["introduced"]:
            in_target = [s for s in sd["introduced"] if "::" not in s]
            elsewhere = [s for s in sd["introduced"] if "::" in s]
            shown = (ver.explain_smells(module, in_target) if explain_smells else in_target) + elsewhere
            problems.append("new smells: " + ("; " if explain_smells else ", ").join(shown))
            if stop:
                return finish()
        # 3. behaviour on the patched repository
        run = await behaviour.check(original, module, n, files=rec.files)
        v["behaviour"] = run
        v["behaviour_status"] = behaviour_status(run)
        if v["behaviour_status"] == "regression":
            problems.append("tests regressed" if run.kind == "project_tests" else
                            "characterization regression (behaviour differs from the original)")
        elif run is not None and v["behaviour_status"] == "inconclusive":
            problems.append(f"behaviour inconclusive ({run.verdict})")
        if stop and v["behaviour_status"] == "regression":
            return finish()
        # 4. patch review
        deterministic_ok = (patch_ok and v["changed"] and v["interface_preserved"] and not v["target_missing"]
                            and not v["external_breaks"] and not v["smells_introduced"]
                            and v["behaviour_status"] in ("tests_pass", "characterized_pass"))
        if patch_review and deterministic_ok:
            diff = rp.multi_diff(sources, applied.files)
            behaviour_text = f"{run.kind} {run.verdict} ({run.command})" if run is not None else "not checked"
            try:
                c, u = await self._call(
                    prompts.messages(system, *prefix, prompts.role_patch_review(plan, diff, behaviour_text)),
                    role="evaluator", step="patch_review", temperature=0.0, max_tokens=REVIEW_TOKENS, seed=seed,
                    schema=PatchVerdict)
                rec.usage.append(u)
                v["patch_review"] = c.parsed
                if not c.parsed.approve and review_mode == "veto":
                    problems.append("patch review rejected: " + "; ".join(c.parsed.concerns[:5]))
            except LLMError as e:
                if review_mode == "veto":
                    problems.append(f"patch review failed ({e})")
                else:
                    rec.notes.append(f"patch review failed ({e})")
        return finish()

    @staticmethod
    def _choose(attempts: List[AttemptRecord]) -> Optional[AttemptRecord]:
        with_code = [a for a in attempts if a.module is not None and a.verification is not None]
        if not with_code:
            return None
        improved = [a for a in with_code if a.verification.improved]
        if improved:
            # several improved attempts only happen with v2 options (plans, advisory review): prefer one
            # the review approved, then the most target smells removed, then the earliest
            def ikey(a: AttemptRecord):
                pr = a.verification.patch_review
                return (pr is None or pr.approve, len(a.verification.target_smells_resolved), -a.number)
            return max(improved, key=ikey)

        def key(a: AttemptRecord):
            v = a.verification
            return (_level(v), -len(v.smells_introduced), len(v.target_smells_resolved), -a.number)
        return max(with_code, key=key)

    @staticmethod
    def _status(attempts: List[AttemptRecord], chosen: Optional[AttemptRecord]) -> str:
        if chosen is not None:
            v = chosen.verification
            if v.improved:
                return "improved"
            if v.verified:
                return "verified"
            if v.safe:
                return "safe"
            if not v.changed and v.syntax_ok:
                return "no_change"
            if not any(_level(a.verification) >= 1 for a in attempts):
                return "rejected"
            return "unverified"
        if attempts and attempts[-1].truncated:
            return "truncated"
        if any(a.truncated for a in attempts):
            return "truncated"
        return "failed"
