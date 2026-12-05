"""
Nodus - versioned prompt templates (src/agents/prompts.py).

Layout of every agent prompt (instructions_iteration_2.md §4.3), built for vLLM prefix caching -
the stable parts come first and are byte-identical across roles and attempts of one case:

  1. SYSTEM            one constant for all roles (no role wording)
  2. task block        target, findings, measured smells, target source, module outline, code rules
                       -> identical in every benchmark condition
  3. graph block       repository level + entity level (only with graph context)
  4. role part         Architect / PlanCritique / Revise / Programmer / Repair / PatchReview, and
                       (agents v2) ArchitectOptions / Diagnosis

The Characterizer has its own prefix (it runs once per target, before any condition).

Changing any template bumps PROMPT_VERSION; it is stored in every response and benchmark row.

The legacy single-agent prompts of Iteration 1 (used by OllamaClient.build_prompt and the
/analyze-and-refactor ``invoke_llm`` path) live here too, unchanged.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from src.agents.schemas import RefactoringPlan
    from src.api.scoping import RefactorScope

# agents-v2.1 (2026-12-05, dev): the diagnosis asks for at most three sentences per field (the
# Mistral Evaluator looped to max_tokens on 3 of 36 diagnoses; instructions_agents_v2.md D3)
PROMPT_VERSION = "agents-v2.1"
FENCE = "```"

SYSTEM = (
    "You are part of Nodus, a repository-level refactoring system for Python code. Several roles work on "
    "one refactoring task: an Architect plans the change, a Programmer writes the code and an Evaluator "
    "reviews plans and patches. The TASK section is the same for every role; the ROLE section at the end "
    "says what you must produce.\n"
    "Conventions: the refactoring must preserve behaviour and every public name and signature, because "
    "other files of the repository depend on them. Answers that ask for JSON must be exactly one JSON "
    "object matching the requested fields, with no code inside. Answers that ask for code must contain "
    f"exactly one {FENCE}python block."
)

CODE_RULES_ENTITY = (
    "Rules for the code:\n"
    "1. Output the complete replacement for the TARGET only: the refactored definition plus any new helper "
    "functions, classes or imports it needs, all at top level. The rest of the module stays exactly as in "
    "the outline; do not repeat it.\n"
    "2. Keep every public name and signature of the target (and of its methods). Names other files use, "
    "including private ones, must keep working.\n"
    "3. Make the smallest change that removes the measured smells. Prefer extracting functions or "
    "methods inside the existing structure; add a new class only if the smell cannot be removed otherwise.\n"
    "4. Add no imports of packages the module does not already use.\n"
    "5. Never write \"...\" or \"rest unchanged\"."
)

# repository mode (instructions_agents_v2.md §4, R1): its own system prompt and rules, so that the entity-
# and file-mode prompts stay byte-identical to the ones the Iteration 2 benchmark ran with
SYSTEM_REPOSITORY = (
    "You are part of Nodus, a repository-level refactoring system for Python code. Several roles work on "
    "one refactoring task: an Architect plans the change, a Programmer writes the code and an Evaluator "
    "reviews plans and patches. The TASK section is the same for every role; the ROLE section at the end "
    "says what you must produce.\n"
    "Conventions: this is a repository-mode task. The refactoring must preserve behaviour and the public "
    "interface (names without a leading underscore), because code outside the repository may depend on it; "
    "internal names may change if every call site in the repository changes with them. Answers that ask "
    "for JSON must be exactly one JSON object matching the requested fields, with no code inside. Answers "
    f"that ask for code must contain one labelled {FENCE}python block per changed entity, as the task's "
    "rules describe."
)

CODE_RULES_REPOSITORY = (
    "Rules for the code:\n"
    f"1. Output one {FENCE}python block per entity you change. The first two lines of each block are the "
    "labels \"# file: <path>\" and \"# entity: <name>\", where the entity is the target or one of the call "
    "sites listed above (a method as Class.method). The block holds the complete new definition of that "
    "entity (for a method, only the method), plus any new helper functions, classes or imports it needs. "
    "Entities you do not change get no block.\n"
    "2. Internal names (a leading underscore on the name or its class) may change their parameters, and new "
    "helpers or parameter objects may be added next to the target, if every listed call site is updated in "
    "the same answer. Public names and signatures (no leading underscore) must not change, and the call-site "
    "entities keep their own names and parameters.\n"
    "3. Make the smallest change that removes the measured smells. A new helper or parameter object must not "
    "have more than 5 parameters itself.\n"
    "4. Add no imports of packages the repository does not already use.\n"
    "5. Never write \"...\" or \"rest unchanged\"."
)

CODE_RULES_FILE = (
    "Rules for the code:\n"
    "1. Output the complete refactored module: every import, class and function.\n"
    "2. Keep every public name and signature. Names other files use, including private ones, must keep "
    "working.\n"
    "3. Make the smallest change that removes the measured smells. Prefer extracting functions or "
    "methods inside the existing structure; add a new class only if the smell cannot be removed otherwise.\n"
    "4. Add no imports of packages the module does not already use.\n"
    "5. Never write \"...\" or \"rest unchanged\"."
)


@dataclass(frozen=True)
class Task:
    """Everything the task block shows. Built once per case; identical in every condition."""
    module: str                       # repository-relative path
    scope_mode: str                   # "entity" | "file"
    target: str                       # entity name, or "<module>"
    kind: str                         # "function" | "class" | "module"
    start: int
    end: int
    target_source: str
    outline: str                      # file level (module outline); "" in file scope
    findings: Sequence[str]           # GNN findings for the target, one line each
    measured_smells: Sequence[str]    # "Type @ entity" (oracle rules) - the improvement criterion
    mode: str = "entity"              # "entity" | "repository" (R1)
    call_sites: Sequence[Any] = ()    # repository mode: repo_patch.CallSite (file, entity, lines, texts, source)


def task_block(t: Task) -> str:
    where = (f"{t.kind} {t.target}, lines {t.start}-{t.end}" if t.scope_mode == "entity"
             else f"the whole module ({t.end} lines)")
    parts = [f"=== TASK ===\nModule: {t.module}\nTarget: {where}"]
    parts.append("Findings of the smell detector (GNN) for the target:\n"
                 + ("\n".join(f"- {f}" for f in t.findings) if t.findings else "- none above the threshold"))
    parts.append("Measured smells (deterministic metric and design rules; the refactoring must remove at least "
                 "one and introduce none):\n"
                 + ("\n".join(f"- {s}" for s in t.measured_smells) if t.measured_smells else "- none"))
    parts.append(f"Target source:\n{FENCE}python\n{t.target_source.strip(chr(10))}\n{FENCE}")
    if t.scope_mode == "entity":
        parts.append("Rest of the module (outline only; unchanged):\n"
                     f"{FENCE}python\n{t.outline.strip() or '# (nothing else)'}\n{FENCE}")
    if t.mode == "repository":
        parts.append(call_sites_block(t.call_sites))
        parts.append(CODE_RULES_REPOSITORY)
    else:
        parts.append(CODE_RULES_ENTITY if t.scope_mode == "entity" else CODE_RULES_FILE)
    return "\n\n".join(parts)


def call_sites_block(sites: Sequence[Any]) -> str:
    if not sites:
        return "Call sites of the target's names in the repository: none outside the target."
    out = [f"Call sites of the target's names in the repository ({len(sites)} entities; update every one whose "
           "call you change):"]
    for cs in sites:
        uses = "; ".join(f"line {ln}: {tx}" for ln, tx in zip(cs.lines, cs.texts))
        out.append(f"--- {cs.file} :: {cs.entity} ({uses})\n{FENCE}python\n{cs.source.strip(chr(10))}\n{FENCE}")
    return "\n".join(out)


def system_for(t: Task) -> str:
    return SYSTEM_REPOSITORY if t.mode == "repository" else SYSTEM


def graph_block(repository: str, entity: str, single_file: bool) -> str:
    repo = repository.strip() or ("Single file: no repository, so no cross-file information." if single_file
                                  else "No other file of the repository imports or calls this module.")
    ent = entity.strip() or "(no graph context)"
    return ("=== GRAPH CONTEXT ===\n"
            f"Repository level (imports, importers and external call sites; nearest first):\n{repo}\n\n"
            "Entity level (code property graph around the flagged nodes; P = GNN smell probability):\n"
            f"{ent}")


def _plan_json(plan: "RefactoringPlan") -> str:
    return json.dumps(plan.model_dump(), indent=1, ensure_ascii=False)


def role_architect() -> str:
    return ("=== ROLE: ARCHITECT ===\n"
            "Plan the refactoring of the target. Return one JSON object with the fields: target (the entity "
            "name), root_cause, target_smells (smell types from the measured smells or the findings that the "
            "plan removes), steps (1-8 concrete edits, each naming the code it changes), invariants (the "
            "behaviour and interface that must not change, including the external call sites) and new_helpers "
            "(names of new functions or classes; prefer none). No code.")


def role_critique(plan: "RefactoringPlan") -> str:
    return ("=== ROLE: EVALUATOR (plan review) ===\n"
            f"Plan to review:\n{_plan_json(plan)}\n\n"
            "Check the plan against the findings, the measured smells, the invariants and the external call "
            "sites. Approve only if it removes at least one measured smell, keeps every public name and "
            "signature and every external call site working, and makes no change the smells do not require. "
            "Otherwise list concrete objections (a missed caller, an invariant at risk, a smell not addressed, "
            "an unnecessary new class). Return one JSON object with the fields: approve, objections.")


def role_revise(plan: "RefactoringPlan", objections: Sequence[str]) -> str:
    obj = "\n".join(f"- {o}" for o in objections) or "- (none given)"
    return ("=== ROLE: ARCHITECT (revision) ===\n"
            f"Your current plan:\n{_plan_json(plan)}\n\n"
            f"The Evaluator's objections:\n{obj}\n\n"
            "Revise the plan so that it answers every objection. Return one JSON object with the same fields: "
            "target, root_cause, target_smells, steps, invariants, new_helpers. No code.")


def _plan_section(plan: Optional["RefactoringPlan"]) -> str:
    return f"Plan to implement:\n{_plan_json(plan)}\n\n" if plan is not None else ""


def role_programmer(plan: Optional["RefactoringPlan"], repository: bool = False) -> str:
    if repository:
        return ("=== ROLE: PROGRAMMER ===\n" + _plan_section(plan)
                + f"Write the code following the rules of the task: one labelled {FENCE}python block per changed "
                  "entity, then at most 3 short bullet points describing the change.")
    return ("=== ROLE: PROGRAMMER ===\n" + _plan_section(plan)
            + f"Write the code following the rules of the task. Output one {FENCE}python block, then at most 3 "
              "short bullet points describing the change.")


def role_repair(plan: Optional["RefactoringPlan"], last_code: str, problems: Sequence[str], failing_tail: str,
                diagnosis: Optional[str] = None, repository: bool = False) -> str:
    """``diagnosis`` (agents v2): the Evaluator's cause / change; without it the text is the v1 text.
    ``repository``: ``last_code`` is the previous answer's labelled blocks."""
    if repository:
        probs = "\n".join(f"- {p}" for p in problems) or "- (no details)"
        tail = (f"\n\nFailing output (tail):\n{FENCE}text\n{failing_tail.strip()[-1200:]}\n{FENCE}"
                if failing_tail.strip() else "")
        diag = f"\n\nThe Evaluator's diagnosis:\n{diagnosis.strip()}" if diagnosis and diagnosis.strip() else ""
        return ("=== ROLE: PROGRAMMER (repair) ===\n" + _plan_section(plan)
                + f"Your previous answer:\n{last_code.strip(chr(10))}\n\n"
                  f"It was rejected by the automatic checks:\n{probs}{tail}{diag}\n\n"
                  "Fix these problems and follow the rules of the task. Output every changed entity again as one "
                  f"labelled {FENCE}python block each (also the ones that were correct), then at most 3 short "
                  "bullet points.")
    probs = "\n".join(f"- {p}" for p in problems) or "- (no details)"
    tail = f"\n\nFailing output (tail):\n{FENCE}text\n{failing_tail.strip()[-1200:]}\n{FENCE}" if failing_tail.strip() else ""
    diag = f"\n\nThe Evaluator's diagnosis:\n{diagnosis.strip()}" if diagnosis and diagnosis.strip() else ""
    return ("=== ROLE: PROGRAMMER (repair) ===\n" + _plan_section(plan)
            + f"Your previous code:\n{FENCE}python\n{last_code.strip(chr(10))}\n{FENCE}\n\n"
              f"It was rejected by the automatic checks:\n{probs}{tail}{diag}\n\n"
              f"Fix these problems and follow the rules of the task. Output the complete code again as one "
              f"{FENCE}python block, then at most 3 short bullet points.")


# ------------------------------------------------------------------------------------------
# agents v2 (instructions_agents_v2.md §3)
# ------------------------------------------------------------------------------------------
NOT_IMPROVED = ("Behaviour, interface and callers were kept, but no measured smell of the target was removed. "
                "Still measured:")


def role_architect_options(k: int) -> str:
    return ("=== ROLE: ARCHITECT (alternatives) ===\n"
            f"Propose {k} alternative plans for the refactoring of the target. Each plan must use a DIFFERENT "
            "strategy (for example: extract method, introduce parameter object, replace conditional with a "
            "table or polymorphism, move method, split class), and each must remove at least one measured smell "
            "without introducing another. A new helper with more than 5 parameters is itself a Long Parameter "
            "List, and a helper taking a recurring parameter group again is another Data Clump: plan helpers "
            "that take self or one object instead. Return one JSON object with the field plans: a list of "
            f"{k} objects, each with the fields strategy, target, root_cause, target_smells (smell types from "
            "the measured smells or the findings that the plan removes), steps (1-8 concrete edits), invariants "
            "(behaviour and interface that must not change, including the external call sites), new_helpers "
            "(names) and helper_signatures (one signature per new helper, e.g. \"_build_header(self, realm)\"). "
            "No code.")


def role_diagnosis(plan: Optional["RefactoringPlan"], diff: str, problems: Sequence[str], failing_tail: str) -> str:
    probs = "\n".join(f"- {p}" for p in problems) or "- (no details)"
    tail = f"\n\nFailing output (tail):\n{FENCE}text\n{failing_tail.strip()[-1200:]}\n{FENCE}" if failing_tail.strip() else ""
    return ("=== ROLE: EVALUATOR (diagnosis) ===\n" + _plan_section(plan)
            + f"Unified diff of the Programmer's attempt:\n{FENCE}diff\n{diff.strip() or '(no change)'}\n{FENCE}\n\n"
              f"The automatic checks reported:\n{probs}{tail}\n\n"
              "Explain why the attempt failed, in terms of this code, and state the one concrete change the next "
              "attempt must make so that every check passes and at least one measured smell is removed. Do not "
              "write the code. Be brief: each field is at most three sentences and names the code it means. "
              "Return one JSON object with the fields: cause, change.")


def role_patch_review(plan: Optional["RefactoringPlan"], diff: str, behaviour: str) -> str:
    return ("=== ROLE: EVALUATOR (patch review) ===\n" + _plan_section(plan)
            + f"Unified diff of the target:\n{FENCE}diff\n{diff.strip()}\n{FENCE}\n\n"
              f"Behaviour check: {behaviour}\n\n"
              "The deterministic checks (syntax, interface, external callers, smells, behaviour) passed. Decide "
              "whether the patch is a sound refactoring: it implements the plan (if any), changes no behaviour "
              "that the checks may have missed (edge cases, exceptions, mutation, ordering), and adds nothing the "
              "smells do not require. Return one JSON object with the fields: approve, concerns.")


def messages(system: str, *parts: str) -> List[Dict[str, str]]:
    """[system, user]: the user message is the parts joined in order (shared prefix first)."""
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def target_diff(before: str, after: str, name: str = "target") -> str:
    return "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile=f"a/{name}", tofile=f"b/{name}", n=3))


# ------------------------------------------------------------------------------------------
# Characterizer (own prefix)
# ------------------------------------------------------------------------------------------
CHARACTERIZER_SYSTEM = (
    "You are the test designer of Nodus. You write call cases that exercise one Python function or class so "
    "that its current behaviour can be recorded and compared after a refactoring. You never write expected "
    "values or assertions: the system records what the code does. Answer with exactly one JSON object."
)


def characterizer_prompt(import_name: str, target: str, kind: str, target_source: str, outline: str,
                         max_cases: int = 12) -> str:
    what = (f"the class {target} (construct instances and call its methods)" if kind == "class"
            else f"the function {target}")
    return (f"Module import path: {import_name}\n"
            f"Target: {what}\n\n"
            f"Target source:\n{FENCE}python\n{target_source.strip(chr(10))}\n{FENCE}\n\n"
            f"Rest of the module (outline):\n{FENCE}python\n{outline.strip() or '# (nothing else)'}\n{FENCE}\n\n"
            f"Propose up to {max_cases} call cases that together execute as much of the target as possible: "
            "different branches, edge cases, invalid inputs that raise. Each case has:\n"
            f"- setup: Python statements that import what they need (from {import_name} import ...) and build "
            "the arguments; for a method also the instance;\n"
            "- call: one Python expression that calls the target (for a class: one of its methods, or the "
            "constructor);\n"
            "- observe: names defined in setup whose state the call may change (mutated arguments, the "
            "instance).\n"
            "Use only the standard library and the module itself. No network, files, subprocesses, threads, "
            "sleeping, randomness or current time. No assert statements and no expected values.\n"
            'Return {"cases": [{"setup": "...", "call": "...", "observe": ["..."]}, ...]}.')


def boundary_characterizer_prompt(target: str, target_import: str, target_source: str, callers: Sequence[Dict[str, str]],
                                  max_cases: int = 12) -> str:
    """Repository mode: cases reach the target only through its callers (whose signatures stay fixed)."""
    listing = "\n\n".join(f"Caller {i + 1}: {c['entity']} (import path {c['import']})\n"
                           f"{FENCE}python\n{c['source'].strip(chr(10))}\n{FENCE}" for i, c in enumerate(callers))
    return (f"Target (module {target_import}): {target}. Its signature may change in the refactoring, so the "
            "cases must NOT call it directly; they call its callers instead, which keep their signatures.\n\n"
            f"Target source:\n{FENCE}python\n{target_source.strip(chr(10))}\n{FENCE}\n\n"
            f"Callers of the target:\n{listing}\n\n"
            f"Propose up to {max_cases} call cases that together execute as much of the TARGET as possible "
            "through these callers: different branches, edge cases, invalid inputs that raise. Each case has:\n"
            "- setup: Python statements that import what they need from the callers' modules and build the "
            "arguments; for a method also the instance;\n"
            "- call: one Python expression that calls one of the callers (never the target itself);\n"
            "- observe: names defined in setup whose state the call may change (mutated arguments, the "
            "instance).\n"
            "Use only the standard library and the repository itself. No network, files, subprocesses, threads, "
            "sleeping, randomness or current time. No assert statements and no expected values.\n"
            'Return {"cases": [{"setup": "...", "call": "...", "observe": ["..."]}, ...]}.')


# ------------------------------------------------------------------------------------------
# Iteration 1 single-agent prompts (OllamaClient / RefactorClient, /analyze-and-refactor)
# ------------------------------------------------------------------------------------------
LEGACY_SYSTEM_PROMPT = """You are Nodus Code Refactoring Agent, an expert Principal Software Architect specializing in architectural code smell elimination and structural refactoring.
You will be provided with:
1. TARGET SOURCE CODE: The exact Python source code to refactor.
2. COMPRESSED CPG CONTEXT: A mathematically pruned Code Property Graph (CPG) highlighting structural dependencies and smell hotspots.
3. ARCHITECTURAL SMELL FINDINGS: High-level diagnosis of identified flaws.

STRICT REFACTORING MANDATES:
1. REAL CODE ONLY: You MUST refactor the EXACT classes, methods, and logic from the TARGET SOURCE CODE. NEVER output generic placeholder names such as `MyClass`, `method1`, `example`, `foo`, or template stubs.
2. CONCRETE ARCHITECTURAL DECOMPOSITION:
   - For Large Class / God Class smells (e.g. classes managing database, email, sms, caching, and logging simultaneously): Decompose into cohesive Single Responsibility Principle (SRP) classes (e.g. dedicated Repository for persistence, Service for notifications/external calls) and keep the coordinator clean with dependency injection.
   - For Long Parameter List smells: Encapsulate related parameters into a dataclass, configuration object, or typed dictionary.
   - For Complex Comprehensions / Deep Nesting: Flatten structure using guard clauses, helper methods, or generators.
3. FUNCTIONAL INTEGRITY: Preserve exact business logic, method outcomes, and caller semantics. Keep every public name and signature that other modules may import or call; when you decompose a class, keep the original class as a thin facade delegating to the new collaborators.
4. OUTPUT FORMAT: Output exactly ONE ```python ``` code block containing the COMPLETE refactored module (all imports, all classes and functions - never "..." or "rest unchanged"). Follow it with 3 concise bullet points describing the architectural changes.
"""

# entity scope (src/api/scoping.py): only the flagged definition is rewritten and spliced back
LEGACY_ENTITY_OUTPUT_MANDATE = """4. OUTPUT FORMAT: Output exactly ONE ```python ``` code block containing the COMPLETE replacement for the TARGET CODE only: the refactored definition plus any new helper classes, functions or imports it needs, all at top level. Do NOT repeat the rest of the module (it is shown only as an outline and stays unchanged). Never write "..." or "rest unchanged" inside the replacement. Follow the block with 3 concise bullet points describing the architectural changes.
"""
_FILE_MANDATE_START = "4. OUTPUT FORMAT:"
LEGACY_ENTITY_SYSTEM_PROMPT = LEGACY_SYSTEM_PROMPT[:LEGACY_SYSTEM_PROMPT.index(_FILE_MANDATE_START)].replace(
    "1. TARGET SOURCE CODE: The exact Python source code to refactor.",
    "1. TARGET CODE: The one top-level function or class to refactor, plus an outline of the rest of its module.",
) + LEGACY_ENTITY_OUTPUT_MANDATE


def legacy_system_prompt(scope: Optional["RefactorScope"]) -> str:
    return LEGACY_ENTITY_SYSTEM_PROMPT if scope is not None and scope.mode == "entity" else LEGACY_SYSTEM_PROMPT


def legacy_prompt(source_code: str, compressed_graph_str: str, smell_details: Optional[str] = None,
                  scope: Optional["RefactorScope"] = None) -> str:
    """The Iteration 1 prompt: the code to refactor (whole module, or in entity scope only the
    flagged definition + an outline of the rest), the pruned CPG subgraph and the findings."""
    entity = scope is not None and scope.mode == "entity"
    if entity:
        prompt = (
            f"=== TARGET CODE: {scope.name} (lines {scope.start}-{scope.end} of the module) ===\n"
            f"```python\n{scope.target.strip(chr(10))}\n```\n\n"
            f"=== REST OF THE MODULE (outline only - unchanged, do not reproduce) ===\n"
            f"```python\n{scope.outline.strip()}\n```\n\n"
        )
    else:
        prompt = (
            f"=== TARGET SOURCE CODE ===\n"
            f"```python\n{source_code.strip()}\n```\n\n"
        )
    if compressed_graph_str.strip():
        prompt += (f"=== COMPRESSED CODE PROPERTY GRAPH (CPG) CONTEXT ===\n"
                   f"```yaml\n{compressed_graph_str.strip()}\n```\n\n")
    if smell_details:
        prompt += f"=== ARCHITECTURAL SMELL FINDINGS ===\n{smell_details.strip()}\n\n"

    if entity:
        prompt += (
            f"TASK: Refactor ONLY the TARGET CODE ({scope.name}) to resolve the architectural flaws and CPG "
            "dependencies identified. Keep its public name and signature so the rest of the module and its "
            "importers keep working; new helpers go next to it. Output the complete replacement inside "
            "```python ``` followed by architectural notes."
        )
    else:
        prompt += (
            "TASK: Refactor the TARGET SOURCE CODE above to resolve the architectural flaws and CPG dependencies identified. "
            "Use the exact names and domain logic from the target code. If decomposing a God Class, create focused SRP classes. "
            "Output the production-ready Python refactored code inside ```python ``` followed by architectural notes."
        )
    return prompt
