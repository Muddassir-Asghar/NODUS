#!/usr/bin/env python3
"""
Nodus - LLM client for the agents (src/agents/llm_client.py).

One async client, two transports (``NODUS_LLM_BACKEND``):

* ``openai`` - any OpenAI-compatible server, in practice vLLM on the RunPod A40 reached through
  the SSH tunnel (``NODUS_LLM_BASE_URL``, default ``http://127.0.0.1:8001/v1``).
* ``ollama`` - the local Ollama daemon (development / air-gapped), native ``/api/chat``.

Every request carries every sampling parameter explicitly, so server-side defaults (vLLM applies
a model's ``generation_config.json`` unless told otherwise) never change results silently. Token
counts come from the server's ``usage``; they are estimated only when the server reports none.
Thinking is switched off (``enable_thinking=false`` on every OpenAI-compatible request, ``think=false``
for Qwen3 models on Ollama), and any leftover ``<think>`` block is stripped.

Structured output (``json_schema=``) is for small JSON objects only - plans, critiques, verdicts.
Code is never requested inside JSON.

``RefactorClient`` adapts the client to the interface ``src/api/main_api.py`` already uses for
``OllamaClient`` (``check_health`` / ``generate_refactoring``), so the existing single-agent
endpoints run unchanged on either backend.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

import httpx
from pydantic import BaseModel, ValidationError

from src.api.ollama_client import OllamaClient, estimate_tokens, plan_generation

if TYPE_CHECKING:  # pragma: no cover
    from src.api.scoping import RefactorScope

logger = logging.getLogger("nodus.llm_client")

ROLES = ("architect", "programmer", "evaluator", "characterizer")
DEFAULT_OPENAI_URL = "http://127.0.0.1:8001/v1"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_MODEL = "nodus-coder"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b-instruct-q4_K_M"
HEALTH_TTL = 10.0
RETRY_TEMPERATURE = 0.2         # a schema retry of a temperature-0 call (see LLMClient.complete)
MIN_OPENAI_PREDICT = 4096        # generation cap floor for the single-agent adapter on vLLM

_THINK_RE = re.compile(r"^\s*(?:<think>)?(.*?)</think>\s*", re.S)


class LLMError(Exception):
    """A request that could not be completed. ``status`` is the HTTP status the API should return."""

    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.status = status


@dataclass
class Endpoint:
    backend: str            # openai | ollama
    base_url: str
    model: str
    api_key: Optional[str] = None
    max_ctx: int = 32768
    # send chat_template_kwargs {"enable_thinking": false} (Qwen3 templates read it, others ignore it);
    # NODUS_LLM_<ROLE>_TEMPLATE_KWARGS=0 turns it off for a server that rejects the field
    template_kwargs: bool = True


@dataclass
class Completion:
    text: str
    role: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: Optional[int]
    reasoning_tokens: int
    estimated: bool
    latency_ms: float
    finish_reason: str
    sampling: Dict[str, Any]
    parsed: Optional[Any] = None
    cache_hit: bool = False
    raw_usage: Dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def usage_record(self) -> Dict[str, Any]:
        return {"role": self.role, "model": self.model, "prompt_tokens": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.completion_tokens, "estimated": self.estimated,
                "latency_ms": round(self.latency_ms, 1), "finish_reason": self.finish_reason}


def strip_thinking(text: str) -> tuple[str, str]:
    """Split a leading ``<think>...</think>`` block (or text ending in a bare ``</think>``) off."""
    if "</think>" not in text[:20000]:
        return text, ""
    m = _THINK_RE.match(text)
    if not m:
        return text, ""
    return text[m.end():], m.group(1)


def _env_endpoint(role: Optional[str] = None) -> Endpoint:
    backend = os.environ.get("NODUS_LLM_BACKEND", "ollama").strip().lower()
    if backend not in ("openai", "ollama"):
        raise ValueError(f"NODUS_LLM_BACKEND must be 'openai' or 'ollama', not {backend!r}")
    if backend == "openai":
        base = os.environ.get("NODUS_LLM_BASE_URL", DEFAULT_OPENAI_URL)
        model = os.environ.get("NODUS_LLM_MODEL", DEFAULT_OPENAI_MODEL)
        max_ctx = int(os.environ.get("NODUS_LLM_MAX_CTX", "32768"))
    else:
        base = os.environ.get("NODUS_OLLAMA_URL", DEFAULT_OLLAMA_URL)
        model = os.environ.get("NODUS_LLM_MODEL", DEFAULT_OLLAMA_MODEL)
        max_ctx = int(os.environ.get("NODUS_LLM_MAX_CTX", "16384"))
    api_key = os.environ.get("NODUS_LLM_API_KEY") or None
    if role:
        # a role can have its own server (agents v2: the Evaluator on a second model / port), with its
        # own context length and key; anything not set falls back to the shared value
        r = role.upper()
        base = os.environ.get(f"NODUS_LLM_{r}_BASE_URL", base)
        model = os.environ.get(f"NODUS_LLM_{r}_MODEL", model)
        max_ctx = int(os.environ.get(f"NODUS_LLM_{r}_MAX_CTX", str(max_ctx)))
        api_key = os.environ.get(f"NODUS_LLM_{r}_API_KEY") or api_key
        tk = os.environ.get(f"NODUS_LLM_{r}_TEMPLATE_KWARGS", os.environ.get("NODUS_LLM_TEMPLATE_KWARGS", "1"))
    else:
        tk = os.environ.get("NODUS_LLM_TEMPLATE_KWARGS", "1")
    return Endpoint(backend=backend, base_url=base.rstrip("/"), model=model, api_key=api_key, max_ctx=max_ctx,
                    template_kwargs=tk.strip() not in ("0", "false", "no"))


# ------------------------------------------------------------------------------------------
# response cache (benchmark): bit-identical reruns, crash-safe resume
# ------------------------------------------------------------------------------------------
class ResponseCache:
    """SQLite cache keyed by SHA-256 of (model, messages, sampling, schema)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, payload TEXT NOT NULL, "
                      "created REAL NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    @staticmethod
    def key(model: str, messages: List[Dict[str, str]], sampling: Dict[str, Any],
            schema: Optional[Dict[str, Any]]) -> str:
        blob = json.dumps({"model": model, "messages": messages, "sampling": sampling, "schema": schema},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT payload FROM completions WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO completions VALUES (?, ?, ?)",
                      (key, json.dumps(payload, ensure_ascii=False), time.time()))


# ------------------------------------------------------------------------------------------
class LLMClient:
    """Async client. ``complete`` is the only call the agents need."""

    def __init__(self, endpoint: Optional[Endpoint] = None, *, cache: Optional[ResponseCache] = None,
                 timeout: float = 600.0, http: Optional[httpx.AsyncClient] = None,
                 role_endpoints: Optional[Dict[str, Endpoint]] = None):
        self.endpoint = endpoint or _env_endpoint()
        self.role_endpoints = role_endpoints if role_endpoints is not None else (
            {r: _env_endpoint(r) for r in ROLES} if endpoint is None else {})
        self.cache = cache
        self.timeout = timeout
        self._http = http
        self._own_http = http is None
        self._health: Dict[str, Any] = {}
        self._health_at = 0.0

    # -- lifecycle -----------------------------------------------------------------------
    @property
    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=10.0),
                                           limits=httpx.Limits(max_connections=32, max_keepalive_connections=16))
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and self._own_http:
            await self._http.aclose()
        self._http = None

    def for_role(self, role: Optional[str]) -> Endpoint:
        if role and role in self.role_endpoints:
            return self.role_endpoints[role]
        return self.endpoint

    def routed(self, routes: Dict[str, str]) -> "LLMClient":
        """A view of this client in which role ``r`` uses the endpoint of role ``routes[r]``
        (e.g. {"evaluator": "programmer"}: the Evaluator on the Programmer's model). It shares the
        HTTP pool and the cache and must not be closed separately."""
        _ = self.http                    # create the pool first, so the view shares it
        view = copy.copy(self)
        view.role_endpoints = {**self.role_endpoints, **{r: self.for_role(t) for r, t in routes.items()}}
        view._own_http = False
        return view

    # -- requests ---------------------------------------------------------------------------
    @staticmethod
    def _headers(ep: Endpoint) -> Dict[str, str]:
        return {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}

    @staticmethod
    def _thinking_off(model: str) -> bool:
        return "qwen3" in model.lower()

    async def complete(self, messages: List[Dict[str, str]], *, role: str, temperature: float,
                       max_tokens: int, seed: int, top_p: float = 1.0,
                       json_schema: Optional[Type[BaseModel]] = None) -> Completion:
        """One chat completion. With ``json_schema`` the answer is validated into that model
        (one retry on a validation error, then ``LLMError(422)``)."""
        ep = self.for_role(role)
        sampling = {"temperature": temperature, "top_p": top_p, "max_tokens": int(max_tokens), "seed": int(seed),
                    "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
        schema = json_schema.model_json_schema() if json_schema is not None else None
        tries = 2 if json_schema is not None else 1
        last_err = ""
        for i in range(tries):
            # a retry must not repeat the same sample. At temperature 0 a new seed changes nothing (vLLM
            # decodes greedily), so the retry samples at 0.2, the temperature of the Programmer and Architect
            # (2026-12-05: the Mistral Evaluator returned the identical looping answer on its retries)
            s = dict(sampling, seed=sampling["seed"] + i)
            if i and s["temperature"] == 0.0:
                s["temperature"] = RETRY_TEMPERATURE
            comp = await self._complete_once(ep, messages, role, s, schema, json_schema.__name__ if json_schema else None)
            if json_schema is None:
                return comp
            try:
                comp.parsed = json_schema.model_validate_json(_json_body(comp.text))
                return comp
            except (ValidationError, ValueError) as e:
                last_err = str(e).splitlines()[0][:300]
                logger.warning(f"{role}: answer did not match {json_schema.__name__} ({last_err}); "
                               f"{'retrying' if i + 1 < tries else 'giving up'}")
        raise LLMError(f"{role} answer did not match {json_schema.__name__}: {last_err}", status=422)

    async def _complete_once(self, ep: Endpoint, messages: List[Dict[str, str]], role: str,
                             sampling: Dict[str, Any], schema: Optional[Dict[str, Any]],
                             schema_name: Optional[str]) -> Completion:
        key = None
        if self.cache is not None:
            key = ResponseCache.key(ep.model, messages, sampling, schema)
            hit = self.cache.get(key)
            if hit is not None:
                hit["cache_hit"] = True
                return Completion(**hit)
        t0 = time.perf_counter()
        if ep.backend == "openai":
            comp = await self._openai(ep, messages, role, sampling, schema, schema_name)
        else:
            comp = await self._ollama(ep, messages, role, sampling, schema)
        comp.latency_ms = (time.perf_counter() - t0) * 1000.0
        if self.cache is not None and key is not None and comp.finish_reason != "error":
            payload = asdict(comp)
            payload.pop("parsed", None)
            payload["cache_hit"] = False
            self.cache.put(key, payload)
        return comp

    async def _post(self, url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        for attempt in range(2):
            try:
                r = await self.http.post(url, json=body, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise LLMError(f"LLM server unreachable at {url}: {e}", status=503) from e
            except httpx.TimeoutException as e:
                raise LLMError(f"LLM request to {url} timed out after {self.timeout:.0f}s", status=503) from e
            if r.status_code == 400 and "maximum context length" in r.text.lower():
                raise LLMError(f"prompt does not fit the model context: {r.text[:300]}", status=413)
            if r.status_code >= 400:
                raise LLMError(f"LLM server returned HTTP {r.status_code}: {r.text[:500]}", status=503)
            return r.json()
        raise LLMError(f"LLM server unreachable at {url}", status=503)      # pragma: no cover

    async def _openai(self, ep: Endpoint, messages, role, sampling, schema, schema_name) -> Completion:
        body: Dict[str, Any] = {"model": ep.model, "messages": messages, "stream": False, **sampling}
        if ep.template_kwargs:
            # sent by default: vLLM serves the model under an alias (nodus-coder), so the name says
            # nothing; templates without the variable ignore it
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name or "answer", "schema": schema,
                                                       "strict": True}}
        data = await self._post(f"{ep.base_url}/chat/completions", body, self._headers(ep))
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text, think = strip_thinking(msg.get("content") or "")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or think
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        estimated = not usage
        prompt_tokens = int(usage.get("prompt_tokens") or sum(estimate_tokens(m["content"]) for m in messages))
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(msg.get("content") or ""))
        return Completion(text=text, role=role, model=data.get("model") or ep.model, prompt_tokens=prompt_tokens,
                          completion_tokens=completion_tokens,
                          cached_prompt_tokens=details.get("cached_tokens") if details else None,
                          reasoning_tokens=estimate_tokens(reasoning) if reasoning else 0,
                          estimated=estimated, latency_ms=0.0, finish_reason=choice.get("finish_reason") or "stop",
                          sampling=sampling, raw_usage=usage)

    async def _ollama(self, ep: Endpoint, messages, role, sampling, schema) -> Completion:
        prompt_est = sum(estimate_tokens(m["content"]) for m in messages) + 32
        num_ctx = 4096
        while num_ctx < prompt_est + sampling["max_tokens"] and num_ctx < ep.max_ctx:
            num_ctx *= 2
        if prompt_est + sampling["max_tokens"] > ep.max_ctx:
            raise LLMError(f"prompt (~{prompt_est} tokens) + output ({sampling['max_tokens']}) exceed the "
                           f"local context ({ep.max_ctx})", status=413)
        body: Dict[str, Any] = {
            "model": ep.model, "messages": messages, "stream": False,
            "options": {"temperature": sampling["temperature"], "top_p": sampling["top_p"],
                        "num_predict": sampling["max_tokens"], "seed": sampling["seed"], "num_ctx": num_ctx,
                        "repeat_penalty": sampling["repetition_penalty"],
                        "presence_penalty": sampling["presence_penalty"],
                        "frequency_penalty": sampling["frequency_penalty"]},
        }
        if schema is not None:
            body["format"] = schema
        if self._thinking_off(ep.model):
            body["think"] = False
        data = await self._post(f"{ep.base_url}/api/chat", body, {})
        text, think = strip_thinking((data.get("message") or {}).get("content") or "")
        estimated = data.get("prompt_eval_count") is None
        return Completion(text=text, role=role, model=ep.model,
                          prompt_tokens=int(data.get("prompt_eval_count") or prompt_est),
                          completion_tokens=int(data.get("eval_count") or estimate_tokens(text)),
                          cached_prompt_tokens=None, reasoning_tokens=estimate_tokens(think) if think else 0,
                          estimated=estimated, latency_ms=0.0,
                          finish_reason="length" if data.get("done_reason") == "length" else "stop",
                          sampling=sampling)

    # -- health / metrics -------------------------------------------------------------------
    async def health(self) -> Dict[str, Any]:
        if self._health and time.time() - self._health_at < HEALTH_TTL:
            return self._health
        out: Dict[str, Any] = {}
        eps = {"default": self.endpoint, **{r: e for r, e in self.role_endpoints.items() if e != self.endpoint}}
        for name, ep in eps.items():
            url = f"{ep.base_url}/models" if ep.backend == "openai" else f"{ep.base_url}/api/tags"
            try:
                r = await self.http.get(url, headers=self._headers(ep), timeout=5.0)
                ok = r.status_code == 200
                models = ([m.get("id") for m in r.json().get("data", [])] if ep.backend == "openai"
                          else [m.get("name") for m in r.json().get("models", [])]) if ok else []
                out[name] = {"backend": ep.backend, "url": ep.base_url, "model": ep.model, "reachable": ok,
                             "model_available": any(ep.model == m or ep.model in (m or "") for m in models),
                             "served_models": models}
            except Exception as e:  # noqa: BLE001
                out[name] = {"backend": ep.backend, "url": ep.base_url, "model": ep.model, "reachable": False,
                             "error": str(e)[:200]}
        self._health, self._health_at = out, time.time()
        return out

    async def prefix_cache_stats(self) -> Dict[str, float]:
        """Raw prefix-cache counters from vLLM's Prometheus endpoint (names depend on the version)."""
        ep = self.endpoint
        if ep.backend != "openai":
            return {}
        root = ep.base_url[:-3] if ep.base_url.endswith("/v1") else ep.base_url
        try:
            r = await self.http.get(f"{root}/metrics", headers=self._headers(ep), timeout=5.0)
        except Exception:  # noqa: BLE001
            return {}
        return parse_prefix_cache_metrics(r.text) if r.status_code == 200 else {}


def parse_prefix_cache_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or "prefix_cache" not in line:
            continue
        name_labels, _, value = line.rpartition(" ")
        name = name_labels.split("{", 1)[0]
        if name.endswith("_created"):          # Prometheus creation timestamps, not counts
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def _json_body(text: str) -> str:
    """The JSON object in an answer (tolerates a ```json fence around it)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the answer")
    return t[start:end + 1]


# ------------------------------------------------------------------------------------------
# adapter for the existing single-agent endpoints (OllamaClient interface)
# ------------------------------------------------------------------------------------------
class RefactorClient:
    """``generate_refactoring`` / ``check_health`` on top of ``LLMClient`` (any backend)."""

    def __init__(self, client: Optional[LLMClient] = None, temperature: float = 0.2, seed: int = 0):
        self.client = client or LLMClient()
        self.model = self.client.endpoint.model
        self.max_ctx = self.client.endpoint.max_ctx
        self.temperature = temperature
        self.seed = seed
        self._prompts = OllamaClient()            # prompt construction only (no network)

    def build_prompt(self, *a, **kw) -> str:
        return self._prompts.build_prompt(*a, **kw)

    @staticmethod
    def system_prompt_for(scope: Optional["RefactorScope"]) -> str:
        return OllamaClient.system_prompt_for(scope)

    async def check_health(self) -> Dict[str, Any]:
        h = (await self.client.health()).get("default", {})
        status = "online" if h.get("reachable") else "offline"
        return {"status": status, "backend": h.get("backend"), "url": h.get("url"), "target_model": self.model,
                "target_model_installed": bool(h.get("model_available")), **({"error": h["error"]} if "error" in h else {})}

    async def generate_refactoring(self, source_code: str, compressed_graph_str: str,
                                   smell_details: Optional[str] = None, system_prompt: Optional[str] = None,
                                   fallback_graph_str: Optional[str] = None,
                                   scope: Optional["RefactorScope"] = None) -> Dict[str, Any]:
        sys_prompt = system_prompt or self.system_prompt_for(scope)
        out_basis = scope.target if scope is not None and scope.mode == "entity" else source_code
        prompt = self.build_prompt(source_code, compressed_graph_str, smell_details, scope)
        _, num_predict, est = plan_generation(prompt, sys_prompt, out_basis, self.max_ctx)
        if est + num_predict > self.max_ctx and fallback_graph_str is not None:
            prompt = self.build_prompt(source_code, fallback_graph_str, smell_details, scope)
            _, num_predict, est = plan_generation(prompt, sys_prompt, out_basis, self.max_ctx)
        if est + num_predict > self.max_ctx:
            return {"success": False, "too_long": True,
                    "error": (f"Input too large for the model context ({est} prompt + {num_predict} output "
                              f"tokens > {self.max_ctx}). Refactor a smaller module or class.")}
        if self.client.endpoint.backend == "openai":
            # vLLM reserves nothing for max_tokens up front, so give larger models room to finish
            # (Qwen3.8-27B wrote 1307 tokens for a 25-line function; plan_generation allowed 1024)
            num_predict = max(num_predict, min(MIN_OPENAI_PREDICT, self.max_ctx - est - 64))
        try:
            comp = await self.client.complete([{"role": "system", "content": sys_prompt},
                                               {"role": "user", "content": prompt}],
                                              role="programmer", temperature=self.temperature,
                                              max_tokens=num_predict, seed=self.seed)
        except LLMError as e:
            return {"success": False, "too_long": e.status == 413, "error": str(e)}
        return {"success": True, "model": comp.model, "refactored_patch": comp.text, "truncated": comp.truncated,
                "done_reason": comp.finish_reason, "prompt_tokens": comp.prompt_tokens,
                "eval_tokens": comp.completion_tokens, "cached_prompt_tokens": comp.cached_prompt_tokens,
                "num_ctx": self.max_ctx, "num_predict": num_predict,
                "duration_seconds": round(comp.latency_ms / 1000.0, 3)}


def make_refactor_client() -> Any:
    """The client ``main_api`` serves with: the legacy ``OllamaClient`` unless
    ``NODUS_LLM_BACKEND=openai`` is set (keeps today's behaviour as the default)."""
    if os.environ.get("NODUS_LLM_BACKEND", "ollama").strip().lower() == "openai":
        return RefactorClient()
    return OllamaClient()
