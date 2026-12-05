"""LLM client (src/agents/llm_client.py) against a mocked HTTP transport - no server needed."""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from src.agents.llm_client import (Endpoint, LLMClient, LLMError, RefactorClient, ResponseCache,
                                   parse_prefix_cache_metrics, strip_thinking)


class Plan(BaseModel):
    target: str
    steps: list[str]


def _openai_reply(content, finish="stop", usage=True, cached=None):
    body = {"model": "nodus-coder", "choices": [{"message": {"role": "assistant", "content": content},
                                                 "finish_reason": finish}]}
    if usage:
        body["usage"] = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
        if cached is not None:
            body["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
    return body


def _client(handler, model="nodus-coder", backend="openai", cache=None, roles=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    base = "http://pod/v1" if backend == "openai" else "http://ollama"
    ep = Endpoint(backend=backend, base_url=base, model=model, max_ctx=32768)
    return LLMClient(ep, http=http, cache=cache, role_endpoints=roles or {})


def run(coro):
    return asyncio.run(coro)


MSG = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_usage_cached_tokens_and_explicit_sampling():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=_openai_reply("hello", cached=96))

    c = _client(handler)
    comp = run(c.complete(MSG, role="programmer", temperature=0.2, max_tokens=256, seed=7))
    assert comp.text == "hello" and comp.prompt_tokens == 120 and comp.completion_tokens == 30
    assert comp.cached_prompt_tokens == 96 and comp.estimated is False and not comp.truncated
    b = seen["body"]
    for k, v in {"temperature": 0.2, "top_p": 1.0, "max_tokens": 256, "seed": 7, "presence_penalty": 0.0,
                 "frequency_penalty": 0.0, "repetition_penalty": 1.0}.items():
        assert b[k] == v, k
    assert b["chat_template_kwargs"] == {"enable_thinking": False}   # sent even under the served alias


def test_missing_usage_is_estimated():
    c = _client(lambda req: httpx.Response(200, json=_openai_reply("x" * 330, usage=False)))
    comp = run(c.complete(MSG, role="programmer", temperature=0, max_tokens=64, seed=0))
    assert comp.estimated is True and comp.completion_tokens == 100 and comp.cached_prompt_tokens is None


def test_qwen3_thinking_off_and_stripped():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=_openai_reply("<think>let me think</think>\n\nanswer"))

    c = _client(handler, model="Qwen/Qwen3.8-27B-FP8")
    comp = run(c.complete(MSG, role="architect", temperature=0.2, max_tokens=64, seed=0))
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert comp.text == "answer" and comp.reasoning_tokens > 0
    assert strip_thinking("plain") == ("plain", "")
    assert strip_thinking("only the end</think>rest")[0] == "rest"


def test_schema_validation_with_one_retry():
    answers = iter(["not json at all", '```json\n{"target": "f", "steps": ["split"]}\n```'])
    seeds = []

    def handler(req):
        body = json.loads(req.content)
        seeds.append(body["seed"])
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["schema"]["title"] == "Plan"
        return httpx.Response(200, json=_openai_reply(next(answers)))

    c = _client(handler)
    comp = run(c.complete(MSG, role="architect", temperature=0.2, max_tokens=128, seed=10, json_schema=Plan))
    assert comp.parsed == Plan(target="f", steps=["split"])
    assert seeds == [10, 11]                          # the retry is a different sample


def test_a_temperature_0_retry_is_a_new_sample():
    answers = iter(["loop loop loop", '{"target": "f", "steps": ["split"]}'])
    temps = []

    def handler(req):
        temps.append(json.loads(req.content)["temperature"])
        return httpx.Response(200, json=_openai_reply(next(answers)))

    c = _client(handler)
    comp = run(c.complete(MSG, role="evaluator", temperature=0.0, max_tokens=64, seed=0, json_schema=Plan))
    assert comp.parsed == Plan(target="f", steps=["split"])
    assert temps == [0.0, 0.2]                        # greedy decoding would repeat the same answer


def test_schema_failure_after_retry_is_422():
    c = _client(lambda req: httpx.Response(200, json=_openai_reply('{"target": 3}')))
    with pytest.raises(LLMError) as e:
        run(c.complete(MSG, role="architect", temperature=0, max_tokens=64, seed=0, json_schema=Plan))
    assert e.value.status == 422


def test_finish_reason_length_is_truncated():
    c = _client(lambda req: httpx.Response(200, json=_openai_reply("def f(", finish="length")))
    comp = run(c.complete(MSG, role="programmer", temperature=0, max_tokens=8, seed=0))
    assert comp.truncated


def test_connection_error_is_503_after_one_retry():
    calls = []

    def handler(req):
        calls.append(1)
        raise httpx.ConnectError("refused", request=req)

    c = _client(handler)
    with pytest.raises(LLMError) as e:
        run(c.complete(MSG, role="programmer", temperature=0, max_tokens=8, seed=0))
    assert e.value.status == 503 and "unreachable" in str(e.value) and len(calls) == 2


def test_context_overflow_is_413():
    c = _client(lambda req: httpx.Response(400, text="This model's maximum context length is 32768 tokens"))
    with pytest.raises(LLMError) as e:
        run(c.complete(MSG, role="programmer", temperature=0, max_tokens=8, seed=0))
    assert e.value.status == 413


def test_per_role_override(monkeypatch):
    monkeypatch.setenv("NODUS_LLM_BACKEND", "openai")
    monkeypatch.setenv("NODUS_LLM_BASE_URL", "http://pod/v1")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_MODEL", "judge-model")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_BASE_URL", "http://other/v1")
    c = LLMClient()
    assert c.for_role("programmer").model == "nodus-coder"
    ev = c.for_role("evaluator")
    assert ev.model == "judge-model" and ev.base_url == "http://other/v1"
    assert ev.max_ctx == 32768 and ev.api_key is None


def test_per_role_context_and_key(monkeypatch):
    monkeypatch.setenv("NODUS_LLM_BACKEND", "openai")
    monkeypatch.setenv("NODUS_LLM_API_KEY", "shared")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_BASE_URL", "http://127.0.0.1:8002/v1")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_MAX_CTX", "16384")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_API_KEY", "second")
    c = LLMClient()
    ev, pr = c.for_role("evaluator"), c.for_role("programmer")
    assert (ev.max_ctx, ev.api_key) == (16384, "second")
    assert (pr.max_ctx, pr.api_key) == (32768, "shared")
    same = c.routed({"evaluator": "programmer"})          # M-v2-same: the Evaluator on the Programmer's model
    assert same.for_role("evaluator") == pr and same.http is c.http and same.cache is c.cache
    assert c.for_role("evaluator") == ev                  # the original is unchanged
    run(same.aclose())
    assert not c.http.is_closed


def test_ollama_transport_uses_native_chat():
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"message": {"content": "ok"}, "prompt_eval_count": 50,
                                         "eval_count": 5, "done_reason": "stop"})

    c = _client(handler, model="qwen2.5-coder:7b-instruct-q4_K_M", backend="ollama")
    comp = run(c.complete(MSG, role="programmer", temperature=0.2, max_tokens=100, seed=3))
    assert seen["url"].endswith("/api/chat") and seen["body"]["options"]["seed"] == 3
    assert comp.text == "ok" and comp.prompt_tokens == 50


def test_response_cache_returns_identical_completion(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json=_openai_reply(f"answer {len(calls)}"))

    cache = ResponseCache(tmp_path / "c.sqlite")
    c = _client(handler, cache=cache)
    a = run(c.complete(MSG, role="programmer", temperature=0.2, max_tokens=64, seed=1))
    b = run(c.complete(MSG, role="programmer", temperature=0.2, max_tokens=64, seed=1))
    d = run(c.complete(MSG, role="programmer", temperature=0.2, max_tokens=64, seed=2))
    assert len(calls) == 2 and a.text == b.text == "answer 1" and b.cache_hit and d.text == "answer 2"


def test_prefix_cache_metrics_parsing():
    text = ("# HELP vllm:prefix_cache_hits hits\n"
            'vllm:prefix_cache_hits_total{engine="0",model_name="nodus-coder"} 1200.0\n'
            'vllm:prefix_cache_queries_total{engine="0",model_name="nodus-coder"} 2000.0\n'
            'vllm:prefix_cache_hits_created{engine="0",model_name="nodus-coder"} 1.79e+09\n'
            'vllm:num_requests_running{engine="0"} 1.0\n')
    m = parse_prefix_cache_metrics(text)
    assert m == {"vllm:prefix_cache_hits_total": 1200.0, "vllm:prefix_cache_queries_total": 2000.0}


def test_refactor_client_adapter():
    def handler(req):
        body = json.loads(req.content)
        assert body["messages"][0]["role"] == "system" and "TARGET SOURCE CODE" in body["messages"][1]["content"]
        return httpx.Response(200, json=_openai_reply("```python\ndef f():\n    return 1\n```\n- done"))

    rc = RefactorClient(_client(handler))
    res = run(rc.generate_refactoring("def f():\n    return 1\n", "graph", "findings"))
    assert res["success"] and "def f()" in res["refactored_patch"] and res["truncated"] is False


def test_template_kwargs_can_be_switched_off_per_role(monkeypatch):
    """A second server (agents v2 Evaluator) that rejects chat_template_kwargs gets requests without it."""
    monkeypatch.setenv("NODUS_LLM_BACKEND", "openai")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_BASE_URL", "http://127.0.0.1:8002/v1")
    monkeypatch.setenv("NODUS_LLM_EVALUATOR_TEMPLATE_KWARGS", "0")
    bodies = {}

    def handler(req):
        bodies[str(req.url)] = json.loads(req.content)
        return httpx.Response(200, json=_openai_reply("ok"))

    c = LLMClient(http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    run(c.complete(MSG, role="evaluator", temperature=0, max_tokens=8, seed=0))
    run(c.complete(MSG, role="programmer", temperature=0, max_tokens=8, seed=0))
    assert "chat_template_kwargs" not in bodies["http://127.0.0.1:8002/v1/chat/completions"]
    assert bodies["http://127.0.0.1:8001/v1/chat/completions"]["chat_template_kwargs"] == {"enable_thinking": False}
