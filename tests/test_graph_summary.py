"""Hierarchical code graph summary (src/agents/graph_summary.py)."""

import asyncio

from src.agents import graph_summary as hcgs
from src.agents.orchestrator import RefactoringOrchestrator, TaskInput
from src.api.compression import estimate_tokens
from src.api.scoping import choose_scope

from test_orchestrator import FakeLLM, FakeRunner, block

CORE = '''import os


def run(task, retries=1):
    return helper(task) * retries


def helper(x):
    return len(os.fspath(x))


class Engine:
    def start(self, speed):
        return run(speed)
'''
NEW_RUN = "def run(task, retries=1):\n    return len(task) * retries\n"

PROJECT = {
    "pkg/__init__.py": "",
    "pkg/core.py": CORE,
    "pkg/app.py": "from pkg.core import run\n\n\ndef main():\n    return run('a', retries=2)\n",
    "pkg/sub/__init__.py": "",
    "pkg/sub/deep.py": "import pkg.core as core\n\n\ndef go():\n    return core.run('b')\n",
    "other/__init__.py": "",
    "other/far.py": "from pkg.core import run, helper\n\n\ndef far():\n    return run('c') + helper('d')\n",
    "unrelated.py": "def nothing():\n    return 0\n",
}


def target_src(code, name):
    s = choose_scope(code, [], "entity", [code.splitlines().index(next(ln for ln in code.splitlines()
                                                                        if ln.startswith(f"def {name}("))) + 1])
    return s


def test_repository_level_lists_importers_and_call_sites_nearest_first():
    s = target_src(CORE, "run")
    text = hcgs.repository_level(PROJECT, "pkg/core.py", CORE, "run", s.target)
    importers = next(ln for ln in text.splitlines() if ln.startswith("imported by:"))
    assert importers.index("pkg/app.py") < importers.index("pkg/sub/deep.py") < importers.index("other/far.py")
    assert "unrelated.py" not in text
    calls = text.split("External call sites of run:", 1)[1]
    assert calls.index("pkg/app.py:5") < calls.index("pkg/sub/deep.py:5") < calls.index("other/far.py:5")
    assert "run('a', retries=2)" in calls and "core.run('b')" in calls
    # helper is a module name the target uses: its external call site is listed separately
    assert "External call sites of module names the target uses:" in text and "helper('d')" in text
    assert estimate_tokens(text) <= hcgs.REPO_LEVEL_TOKENS


def test_repository_level_stays_within_its_cap():
    big = dict(PROJECT)
    for i in range(300):
        big[f"pkg/gen/m{i:03d}.py"] = f"from pkg.core import run\n\n\ndef f{i}():\n    return run('x{i}', retries={i})\n"
    big["pkg/gen/__init__.py"] = ""
    s = target_src(CORE, "run")
    text = hcgs.repository_level(big, "pkg/core.py", CORE, "run", s.target)
    assert estimate_tokens(text) <= hcgs.REPO_LEVEL_TOKENS
    assert "more" in text and "pkg/app.py:5" in text          # truncated from the far end


def test_repository_level_empty_for_a_single_file():
    s = target_src(CORE, "run")
    assert hcgs.repository_level(None, "pkg/core.py", CORE, "run", s.target) == ""
    assert hcgs.repository_level({"pkg/core.py": CORE}, "pkg/core.py", CORE, "run", s.target) == ""
    g = hcgs.build(None, "pkg/core.py", CORE, target="run", target_src=s.target, outline=s.outline,
                   entity_text="", entity_nodes=0)
    assert g.single_file and g.repo_tokens == 0 and "Single file" in g.graph_block()


def _prompt(graph_context):
    s = target_src(CORE, "run")
    summary = hcgs.build(PROJECT, "pkg/core.py", CORE, target="run", target_src=s.target, outline=s.outline,
                         entity_text="CPG: 4 nodes\n  #3 METHOD L4 run | def run(task, retries=1) P=0.88",
                         entity_nodes=1)
    task = TaskInput(source=CORE, rel="pkg/core.py", scope=s, findings=["function run: P(smelly) 0.88"],
                     summary=summary, sources=PROJECT)
    llm = FakeLLM(programmer=[block(NEW_RUN)])
    r = asyncio.run(RefactoringOrchestrator(llm).run(task, behaviour=FakeRunner(), graph_context=graph_context))
    return llm.of("programmer")[0]["messages"][1]["content"], summary, r


def test_without_graph_context_neither_repository_nor_entity_level_appears():
    with_g, summary, r_with = _prompt(True)
    without, _, r_without = _prompt(False)
    assert "=== GRAPH CONTEXT ===" in with_g and summary.repository in with_g and "#3 METHOD L4 run" in with_g
    assert "=== GRAPH CONTEXT ===" not in without and "imported by:" not in without and "#3 METHOD" not in without
    assert r_with.context.repo_level_tokens > 0 and r_with.context.entity_level_nodes == 1
    assert r_without.context.repo_level_tokens == 0 and r_without.context.entity_level_tokens == 0


def test_file_level_identical_with_and_without_graph_context():
    with_g, summary, r_with = _prompt(True)
    without, _, r_without = _prompt(False)
    assert summary.file and summary.file in with_g and summary.file in without
    task_with = with_g.split("\n\n=== GRAPH CONTEXT ===", 1)[0]
    task_without = without.split("\n\n=== ROLE:", 1)[0]
    assert task_with == task_without
    assert r_with.context.file_level_tokens == r_without.context.file_level_tokens > 0
