"""
Nodus - typed records of the multi-agent pipeline (src/agents/schemas.py).

Two kinds of model live here:

* what the LLM fills in (plan, critique, verdict, characterization cases) - strict
  (``extra="forbid"``), small, validated with ``model_validate_json``; code is never requested
  inside JSON;
* what the pipeline reports (usage, behaviour runs, verification, attempts, the response).

Outcome levels (instructions_iteration_2.md §4.2), each including the one above:
  safe      syntax ok, AST changed, interface + external callers kept, behaviour checked and passing
  verified  safe, no smells introduced, patch review (if it ran) approved
  improved  verified and at least one of the task's target smells resolved   <- primary outcome
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["architect", "programmer", "evaluator", "characterizer"]
Step = Literal["plan", "critique", "revise", "write", "repair", "patch_review", "characterize", "diagnose"]
BehaviourVerdict = Literal["pass", "regression", "inconclusive", "error"]
BehaviourStatus = Literal["tests_pass", "characterized_pass", "not_checked", "regression", "inconclusive"]
Status = Literal["improved", "verified", "safe", "unverified", "rejected", "no_change", "truncated", "failed"]


class _LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------------------------------
# LLM outputs (JSON)
# ------------------------------------------------------------------------------------------
class RefactoringPlan(_LLMModel):
    """Architect output."""
    target: str = Field(..., description='the entity to refactor, e.g. "Session.request" or "super_len"')
    root_cause: str
    target_smells: List[str] = Field(..., description="smell types from the findings this plan removes")
    steps: List[str] = Field(..., min_length=1, max_length=8, description="1-8 concrete edits")
    invariants: List[str] = Field(..., description="behaviour and interface that must not change")
    new_helpers: List[str] = Field(default_factory=list)


class PlanOption(RefactoringPlan):
    """One of the Architect's alternative plans (agents v2): a distinct strategy, and the planned helpers'
    signatures so that a plan whose helpers would trip a smell rule is caught before any code exists."""
    strategy: str = Field(..., description='e.g. "extract method", "introduce parameter object", "move method"')
    helper_signatures: List[str] = Field(default_factory=list,
                                         description='e.g. "_build_header(self, realm)"; one per new helper')


class PlanOptions(_LLMModel):
    plans: List[PlanOption] = Field(..., min_length=1, max_length=4)


class Diagnosis(_LLMModel):
    """Evaluator output on a failed attempt (agents v2)."""
    cause: str = Field(..., description="why the attempt failed, in terms of the code")
    change: str = Field(..., description="the concrete change the next attempt must make")


class PlanCritique(_LLMModel):
    """Evaluator output on a plan."""
    approve: bool
    objections: List[str] = Field(default_factory=list,
                                  description="concrete: missed caller, invariant at risk, smell not addressed")


class PatchVerdict(_LLMModel):
    """Evaluator output on a patch."""
    approve: bool
    concerns: List[str] = Field(default_factory=list,
                                description="behaviour changes not covered by tests, plan steps skipped")


class CharacterizationCase(_LLMModel):
    """One call case proposed by the Characterizer. The model never writes expected values."""
    setup: str = Field(..., description="imports and object construction (for a method: the instance)")
    call: str = Field(..., description="one Python expression that calls the target")
    observe: List[str] = Field(default_factory=list,
                               description="names from setup whose state is snapshot after the call")


class CharacterizationCases(_LLMModel):
    cases: List[CharacterizationCase] = Field(..., max_length=12)


# ------------------------------------------------------------------------------------------
# pipeline records
# ------------------------------------------------------------------------------------------
class DebateRound(BaseModel):
    round: int                              # 1-based
    plan: RefactoringPlan
    critique: PlanCritique


class LLMUsage(BaseModel):
    role: Role
    step: Step
    model: str
    prompt_tokens: int
    cached_prompt_tokens: Optional[int]
    completion_tokens: int
    estimated: bool
    latency_ms: float
    finish_reason: str


class BehaviourRun(BaseModel):
    kind: Literal["project_tests", "characterization"]
    sandbox: Literal["docker", "none"]
    command: str
    returncode_before: Optional[int]
    returncode_after: Optional[int]
    timed_out: bool
    duration_ms: float
    verdict: BehaviourVerdict
    cases: Optional[int] = None             # characterization: cases kept
    target_line_coverage: Optional[float] = None
    output_tail: str = ""                   # failing output only, <= 1500 chars


class Verification(BaseModel):
    syntax_ok: bool
    changed: bool                           # AST differs from the original
    interface_preserved: bool
    removed: List[str]
    incompatible: List[str]
    target_missing: bool
    external_callers: int                   # call/import sites of this module's names in other files
    external_resolved: int = 0              # of those, the ones whose binding was checked
    external_breaks: List[str]
    smells_resolved: List[str]              # "Type @ entity"
    smells_remaining: List[str]
    smells_introduced: List[str]
    target_smells_resolved: List[str]       # resolved ∩ the task's target smells
    loc_before: int
    loc_after: int
    helpers_added: int
    behaviour: Optional[BehaviourRun]
    behaviour_status: BehaviourStatus
    patch_review: Optional[PatchVerdict] = None
    problems: List[str]
    files_changed: List[str] = Field(default_factory=list)       # repository mode: every file the patch changed
    signature_changes: List[str] = Field(default_factory=list)   # repository mode: call-site entities re-signed
    safe: bool
    verified: bool
    improved: bool


class AttemptRecord(BaseModel):
    number: int                             # 1-based
    kind: Literal["initial", "repair"]
    seed: int
    usage: List[LLMUsage]
    truncated: bool
    verification: Optional[Verification]    # None when no code could be extracted
    error: Optional[str] = None
    code: Optional[str] = None              # the replacement the model wrote (target only)
    module: Optional[str] = None            # the full module after splice
    explanation: Optional[str] = None
    raw_answer: Optional[str] = None
    notes: List[str] = Field(default_factory=list)
    files: Dict[str, str] = Field(default_factory=dict)   # repository mode: other changed files (rel -> content)
    plan_index: Optional[int] = None        # agents v2: which of the Architect's plans (0-based)
    diagnosis: Optional[Diagnosis] = None   # agents v2: the Evaluator's diagnosis this repair received


class ContextMetrics(BaseModel):
    scope: Literal["entity", "file"]
    target: Optional[str]
    graph_context: bool
    repo_level_tokens: int                  # 0 without graph context
    file_level_tokens: int                  # outline (task block, all conditions)
    entity_level_tokens: int                # 0 without graph context
    entity_level_nodes: int
    raw_target_tokens: int


class RefactoringResponse(BaseModel):
    request_id: str
    pipeline: Literal["single", "agents", "custom"]
    status: Status
    plan: Optional[RefactoringPlan]
    debate: List[DebateRound]
    final_code: Optional[str]               # full module after splice
    final_files: Dict[str, str] = Field(default_factory=dict)  # repository mode: the other changed files
    mode: Literal["entity", "repository"] = "entity"
    chosen_attempt: Optional[int] = None
    attempts: List[AttemptRecord]
    context: ContextMetrics
    target_smells: List[str] = Field(default_factory=list)
    total_prompt_tokens: int
    total_cached_prompt_tokens: Optional[int]
    total_completion_tokens: int
    total_latency_ms: float
    model: str
    prompt_version: str
    warnings: List[str] = Field(default_factory=list)
    planning_usage: List[LLMUsage] = Field(default_factory=list)   # characterize, plan, critique, revise
    plans: List[PlanOption] = Field(default_factory=list)           # agents v2: every plan proposed
    plans_rejected: List[str] = Field(default_factory=list)         # agents v2: deterministic plan pre-check
    failure_status: Optional[int] = None    # HTTP status when no attempt produced code (413 / 422 / 503)
