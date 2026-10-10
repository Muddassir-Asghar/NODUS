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
from typing import Any, AsyncGenerator, Dict, Optional

import aiohttp

logger = logging.getLogger("nodus.ollama_client")

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5-coder:7b-instruct-q4_K_M"

# System instruction strictly commanding concrete code patch generation from compressed structural CPG
SYSTEM_PROMPT = """You are Nodus Code Refactoring Agent, an expert Principal Software Architect specializing in architectural code smell elimination and structural refactoring.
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
3. FUNCTIONAL INTEGRITY: Preserve exact business logic, method outcomes, and caller semantics.
4. OUTPUT FORMAT: Output the complete, production-ready Python code inside a standard markdown ```python ``` code block. Follow immediately with 3 concise bullet points detailing the architectural enhancements made.
"""


class OllamaClient:
    """
    Asynchronous client interfacing with the local Ollama daemon.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: int = 180,
        temperature: float = 0.2,
        num_ctx: int = 8192
    ):
        self.base_url = base_url.rstrip("/")
        self.endpoint = self.base_url if self.base_url.endswith("/api/generate") else f"{self.base_url}/api/generate"
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.temperature = temperature
        self.num_ctx = num_ctx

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
        smell_details: Optional[str] = None
    ) -> str:
        """
        Assembles a token-efficient prompt containing the original code and the pruned CPG subgraph.
        """
        prompt = (
            f"=== TARGET SOURCE CODE ===\n"
            f"```python\n{source_code.strip()}\n```\n\n"
            f"=== COMPRESSED CODE PROPERTY GRAPH (CPG) CONTEXT ===\n"
            f"```yaml\n{compressed_graph_str.strip()}\n```\n\n"
        )
        if smell_details:
            prompt += f"=== ARCHITECTURAL SMELL FINDINGS ===\n{smell_details.strip()}\n\n"

        prompt += (
            "TASK: Refactor the TARGET SOURCE CODE above to resolve the architectural flaws and CPG dependencies identified. "
            "Use the exact names and domain logic from the target code. If decomposing a God Class, create focused SRP classes. "
            "Output the production-ready Python refactored code inside ```python ``` followed by architectural notes."
        )
        return prompt

    async def generate_refactoring(
        self,
        source_code: str,
        compressed_graph_str: str,
        smell_details: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Sends an asynchronous generation request to Ollama and returns the complete refactoring response.
        """
        prompt = self.build_prompt(source_code, compressed_graph_str, smell_details)
        sys_prompt = system_prompt or SYSTEM_PROMPT

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": sys_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 2048,
                "top_p": 0.9,
            }
        }

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                logger.info(f"Submitting refactoring request to Ollama ({self.model})...")
                async with session.post(self.endpoint, json=payload) as resp:
                    if resp.status != 200:
                        err_text = await resp.text()
                        logger.error(f"Ollama server returned HTTP {resp.status}: {err_text}")
                        return {
                            "success": False,
                            "status_code": resp.status,
                            "error": f"Ollama error {resp.status}: {err_text}",
                            "raw_response": ""
                        }

                    data = await resp.json()
                    full_response = data.get("response", "")
                    tokens_eval = data.get("eval_count", 0)
                    total_duration_sec = (data.get("total_duration", 0) / 1e9) if "total_duration" in data else 0

                    logger.info(f"Ollama generation completed in {total_duration_sec:.2f}s ({tokens_eval} tokens).")
                    return {
                        "success": True,
                        "model": self.model,
                        "refactored_patch": full_response,
                        "eval_tokens": tokens_eval,
                        "duration_seconds": total_duration_sec
                    }

        except aiohttp.ClientConnectorError as e:
            logger.error(f"Cannot connect to Ollama daemon at {self.endpoint}: {e}")
            return {
                "success": False,
                "error": f"Ollama daemon connection failed at {self.endpoint}. Make sure 'ollama serve' is running.",
                "details": str(e)
            }
        except Exception as e:
            logger.error(f"Exception during Ollama generation: {e}", exc_info=True)
            return {
                "success": False,
                "error": f"Ollama client error: {str(e)}"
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
                "num_ctx": self.num_ctx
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
