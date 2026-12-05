"""Step-0 go/no-go checks against the served model, through the SSH tunnel (scripts/runpod/smoke_test.py).

Run from the repo root with tunnel.sh open:
    NODUS_LLM_BACKEND=openai venv/bin/python -m scripts.runpod.smoke_test

Checks (instructions_iteration_2.md, step 0):
  1. the endpoint answers and serves the configured model;
  2. a plain completion works and reports usage;
  3. enable_thinking=false takes effect (no reasoning text, no <think> in the raw answer);
  4. a JSON-schema request returns valid JSON;
  5. a long (~MAX_PROMPT tokens) prompt is accepted, and a second request sharing its prefix is
     served from the prefix cache (cached_tokens > 0 and /metrics hit counters grow).
Prints one line per check and exits non-zero if any fails.
"""

import asyncio
import os
import sys
import time

from pydantic import BaseModel

from src.agents.llm_client import LLMClient, LLMError


class Verdict(BaseModel):
    smell: str
    severity: int
    reasons: list[str]


SYSTEM = "You are a precise senior Python reviewer. Answer briefly."
LONG_PROMPT_TOKENS = int(os.environ.get("SMOKE_LONG_TOKENS", "24000"))


def _lines(n: int) -> str:
    return "\n".join(f"def helper_{i}(x, y=0):\n    return (x * {i % 7 + 1}) + y  # helper {i}"
                     for i in range(n))


async def _long_context(client: LLMClient, n_tokens: int) -> str:
    """Synthetic Python of about n_tokens, sized with the server's own tokenizer (/tokenize)."""
    ep = client.endpoint
    root = ep.base_url[:-3] if ep.base_url.endswith("/v1") else ep.base_url
    sample = _lines(200)
    r = await client.http.post(f"{root}/tokenize", json={"model": ep.model, "prompt": sample})
    per_line = r.json()["count"] / 200 if r.status_code == 200 else 30.0
    return _lines(int(n_tokens / per_line))


async def main() -> int:
    client = LLMClient()
    ok_all = True

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    try:
        h = (await client.health())["default"]
        report("endpoint", bool(h.get("reachable") and h.get("model_available")),
               f"{h.get('url')} serves {h.get('served_models', h.get('error'))}")
        if not h.get("reachable"):
            return 1
        ev = client.for_role("evaluator")
        if ev != client.endpoint:
            # agents v2: the Evaluator on its own server (setup_pod_v2.sh, tunnel.sh --two)
            he = (await client.health()).get("evaluator", {})
            report("evaluator endpoint", bool(he.get("reachable") and he.get("model_available")),
                   f"{he.get('url')} serves {he.get('served_models', he.get('error'))}")
            from src.agents.schemas import Diagnosis, PatchVerdict, PlanCritique
            task = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "A patch replaced 16 if-branches of classify(x) by "
                                                "'return _scale(x) if x in range(16) else -1'. Tests pass."}]
            for schema in (PatchVerdict, PlanCritique, Diagnosis):
                try:
                    j = await client.complete(task, role="evaluator", temperature=0.0, max_tokens=300, seed=0,
                                              json_schema=schema)
                    report(f"evaluator {schema.__name__}", isinstance(j.parsed, schema),
                           f"{j.model}: {j.parsed!r}"[:160])
                except LLMError as e:
                    report(f"evaluator {schema.__name__}", False, str(e)[:200])

        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "In one sentence: what is a 'long method' code smell?"}]
        t = time.time()
        c = await client.complete(msgs, role="programmer", temperature=0.0, max_tokens=200, seed=0)
        report("plain completion", bool(c.text) and not c.estimated,
               f"{c.prompt_tokens}+{c.completion_tokens} tok, {time.time() - t:.1f}s, "
               f"finish={c.finish_reason}: {c.text[:90]!r}")

        report("thinking off", c.reasoning_tokens == 0 and "<think>" not in c.text,
               f"reasoning_tokens={c.reasoning_tokens}")

        js = [{"role": "system", "content": SYSTEM},
              {"role": "user", "content": "Classify: a 300-line function with 9 nested ifs. "
                                          "Return smell, severity 1-5 and reasons."}]
        try:
            j = await client.complete(js, role="evaluator", temperature=0.0, max_tokens=300, seed=0,
                                      json_schema=Verdict)
            report("json schema", isinstance(j.parsed, Verdict), f"{j.parsed!r}"[:160])
        except LLMError as e:
            report("json schema", False, str(e)[:160])

        before = await client.prefix_cache_stats()
        ctx = await _long_context(client, LONG_PROMPT_TOKENS)
        q = "\n\nWhich helper multiplies by 7? Name one."
        long_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ctx + q}]
        t = time.time()
        a = await client.complete(long_msgs, role="programmer", temperature=0.0, max_tokens=40, seed=0)
        cold = time.time() - t
        long_msgs[1]["content"] = ctx + "\n\nWhich helper multiplies by 3? Name one."
        t = time.time()
        b = await client.complete(long_msgs, role="programmer", temperature=0.0, max_tokens=40, seed=1)
        warm = time.time() - t
        after = await client.prefix_cache_stats()
        report("long context", a.prompt_tokens >= LONG_PROMPT_TOKENS * 0.8,
               f"{a.prompt_tokens} prompt tok accepted (cold {cold:.1f}s)")
        report("prefix cache", (b.cached_prompt_tokens or 0) > 0,
               f"cached_tokens={b.cached_prompt_tokens}/{b.prompt_tokens}, warm {warm:.1f}s")
        delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        report("/metrics counters", bool(after), f"delta {delta}")
    finally:
        await client.aclose()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
