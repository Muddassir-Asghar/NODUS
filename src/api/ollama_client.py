#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 3: Asynchronous Local LLM Integration (src/api/ollama_client.py)

Asynchronous client for local Ollama serving Qwen-2.5-Coder (4-bit quantized:
qwen2.5-coder:7b-instruct-q4_K_M). Engineered for low-latency non-blocking streaming
and payload isolation under strict RTX 5060 8GB VRAM constraints (~4.5GB VRAM budget).
"""

import json
import logging
import math
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, Optional, Tuple

import aiohttp

if TYPE_CHECKING:  # pragma: no cover
    from src.api.scoping import RefactorScope

logger = logging.getLogger("nodus.ollama_client")

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5-coder:7b-instruct-q4_K_M"

# The prompt text lives in src/agents/prompts.py (versioned with the agent prompts); this module
# is the Ollama transport. The old names stay importable.
from src.agents.prompts import (LEGACY_ENTITY_OUTPUT_MANDATE as ENTITY_OUTPUT_MANDATE,  # noqa: E402,F401
                                LEGACY_ENTITY_SYSTEM_PROMPT as ENTITY_SYSTEM_PROMPT,
                                LEGACY_SYSTEM_PROMPT as SYSTEM_PROMPT, legacy_prompt, legacy_system_prompt)

MIN_CTX = 4096
MAX_CTX = 16384          # Qwen2.5-Coder-7B q4_K_M: KV cache at 16k tokens ~0.9 GB -> fits 8 GB with the GNN
CHARS_PER_TOKEN = 3.3    # conservative for Python/YAML (over-estimates tokens -> never under-sizes num_ctx)


def estimate_tokens(text: str) -> int:
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def plan_generation(prompt: str, system: str, source_code: str,
                    max_ctx: int = MAX_CTX) -> Tuple[int, int, int]:
    """
    Returns (num_ctx, num_predict, estimated_prompt_tokens).
    The output must hold the whole refactored module (~1.6x the source) plus notes.
    """
    prompt_tokens = estimate_tokens(prompt) + estimate_tokens(system) + 32
    num_predict = int(min(6144, max(1024, 1.6 * estimate_tokens(source_code) + 512)))
    needed = prompt_tokens + num_predict
    num_ctx = MIN_CTX
    while num_ctx < needed and num_ctx < max_ctx:
        num_ctx *= 2
    return min(num_ctx, max_ctx), num_predict, prompt_tokens


class OllamaClient:
    """
    Asynchronous client interfacing with the local Ollama daemon.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: int = 300,
        temperature: float = 0.2,
        max_ctx: int = MAX_CTX
    ):
        self.base_url = base_url.rstrip("/")
        self.endpoint = self.base_url if self.base_url.endswith("/api/generate") else f"{self.base_url}/api/generate"
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.temperature = temperature
        self.max_ctx = max_ctx

    async def check_health(self) -> Dict[str, Any]:
        """
        Verifies connectivity with the local Ollama instance and checks if the model is available.
        """
        tags_url = self.endpoint.replace("/api/generate", "/api/tags")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
                async with session.get(tags_url) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        available_models = [m.get("name", "") for m in data.get("models", [])]
                        model_installed = any(self.model in m for m in available_models)
                        return {
                            "status": "online",
                            "available_models": available_models,
                            "target_model_installed": model_installed,
                            "target_model": self.model
                        }
                    return {"status": "error", "code": resp.status, "message": await resp.text()}
        except Exception as e:
            return {"status": "offline", "error": str(e), "target_model": self.model}

    def build_prompt(
        self,
        source_code: str,
        compressed_graph_str: str,
        smell_details: Optional[str] = None,
        scope: Optional["RefactorScope"] = None,
    ) -> str:
        """The Iteration 1 prompt (src/agents/prompts.py ``legacy_prompt``)."""
        return legacy_prompt(source_code, compressed_graph_str, smell_details, scope)

    @staticmethod
    def system_prompt_for(scope: Optional["RefactorScope"]) -> str:
        return legacy_system_prompt(scope)

    async def generate_refactoring(
        self,
        source_code: str,
        compressed_graph_str: str,
        smell_details: Optional[str] = None,
        system_prompt: Optional[str] = None,
        fallback_graph_str: Optional[str] = None,
        scope: Optional["RefactorScope"] = None,
    ) -> Dict[str, Any]:
        """
        Sends one non-streaming generation request and returns
        {success, refactored_patch, truncated, prompt_tokens, eval_tokens, num_ctx, ...}.

        * num_ctx / num_predict are sized from the prompt (Ollama silently drops the start of
          prompts longer than num_ctx).
        * If the prompt does not fit MAX_CTX, ``fallback_graph_str`` (a smaller CPG context)
          is tried; if it still does not fit, the call fails instead of truncating.
        * ``truncated`` is True when generation stopped at num_predict (done_reason == "length");
          such output is incomplete and must not be applied.
        """
        sys_prompt = system_prompt or self.system_prompt_for(scope)
        # the answer has to hold the rewritten target only (entity scope) or the whole module
        out_basis = scope.target if scope is not None and scope.mode == "entity" else source_code
        prompt = self.build_prompt(source_code, compressed_graph_str, smell_details, scope)
        num_ctx, num_predict, est = plan_generation(prompt, sys_prompt, out_basis, self.max_ctx)
        if est + num_predict > self.max_ctx and fallback_graph_str is not None:
            prompt = self.build_prompt(source_code, fallback_graph_str, smell_details, scope)
            num_ctx, num_predict, est = plan_generation(prompt, sys_prompt, out_basis, self.max_ctx)
        if est + num_predict > self.max_ctx:
            return {"success": False, "too_long": True,
                    "error": (f"Input too large for the local model context ({est} prompt + {num_predict} "
                              f"output tokens > {self.max_ctx}). Refactor a smaller module or class.")}

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": sys_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "top_p": 0.9,
            },
        }
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                logger.info(f"Ollama request ({self.model}, num_ctx={num_ctx}, num_predict={num_predict}, "
                            f"~{est} prompt tokens)")
                async with session.post(self.endpoint, json=payload) as resp:
                    if resp.status != 200:
                        err_text = await resp.text()
                        logger.error(f"Ollama server returned HTTP {resp.status}: {err_text}")
                        return {"success": False, "status_code": resp.status,
                                "error": f"Ollama error {resp.status}: {err_text}"}
                    data = await resp.json()
        except aiohttp.ClientConnectorError as e:
            logger.error(f"Cannot connect to Ollama daemon at {self.endpoint}: {e}")
            return {"success": False,
                    "error": f"Ollama daemon connection failed at {self.endpoint}. Make sure 'ollama serve' is running.",
                    "details": str(e)}
        except Exception as e:  # noqa: BLE001
            logger.error(f"Exception during Ollama generation: {e}", exc_info=True)
            return {"success": False, "error": f"Ollama client error: {e}"}

        truncated = data.get("done_reason") == "length"
        duration = data.get("total_duration", 0) / 1e9
        logger.info(f"Ollama generation finished in {duration:.2f}s ({data.get('eval_count', 0)} tokens, "
                    f"done_reason={data.get('done_reason')})")
        return {
            "success": True,
            "model": self.model,
            "refactored_patch": data.get("response", ""),
            "truncated": truncated,
            "done_reason": data.get("done_reason"),
            "prompt_tokens": data.get("prompt_eval_count"),
            "eval_tokens": data.get("eval_count", 0),
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "duration_seconds": duration,
        }

    async def stream_refactoring(
        self,
        source_code: str,
        compressed_graph_str: str,
        smell_details: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """
        Streams token chunks asynchronously from Ollama for real-time frontend feedback.
        """
        prompt = self.build_prompt(source_code, compressed_graph_str, smell_details)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_ctx": plan_generation(prompt, SYSTEM_PROMPT, source_code, self.max_ctx)[0],
                "num_predict": plan_generation(prompt, SYSTEM_PROMPT, source_code, self.max_ctx)[1],
            }
        }

        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(self.endpoint, json=payload) as resp:
                if resp.status != 200:
                    err_msg = f"HTTP {resp.status}: {await resp.text()}"
                    yield f"[ERROR] {err_msg}"
                    return

                async for line in resp.content:
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done", False):
                            break
                    except Exception as e:
                        logger.warning(f"Failed to decode chunk line: {e}")
