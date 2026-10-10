# Phase 3: Context Compression Engine & API Layer v1

## Context

You are an expert Backend Engineer and AI Architect. We have a trained GNN that flags problematic nodes in our Code Property Graph (CPG).
We need to serve this pipeline via a FastAPI backend. Because the user has an 8GB VRAM limit, we will run a 4-bit quantized local LLM (Qwen-2.5-Coder) via Ollama which takes ~4.5GB VRAM. This leaves no room to send massive raw code files to the LLM. You must build a mathematical "Context Compression Engine" to prune the graph before sending it to the LLM.

## Tasks to Implement (All files go in `src/api/`)

1. **Context Compression Engine (`compression.py`)**
* Write a function that accepts a PyG/NetworkX graph and a list of GNN-flagged node IDs.
* **Subgraph Extraction:** Keep the flagged nodes, their direct neighbors (k-hop = 2 radius), and critical structural nodes (Class boundaries, Method signatures).
* **Pruning:** Mathematically prune (remove) useless leaf nodes (like basic variable declarations: `IDENTIFIER`, `LITERAL`) that are not within the k-hop radius of the code smell.
* Convert this compressed subgraph back into a formatted YAML or JSON text string that an LLM can easily read as structural context.


2. **FastAPI Backend (`main_api.py`)**
* Create a FastAPI application with a `/analyze-and-refactor` POST endpoint.
* The endpoint should:
1. Accept a raw Python code string.
2. Pass it through the Phase 1 parser (Joern).
3. Run the Phase 2 GNN inference to find code smells.
4. Pass the graph through `compression.py` to prune it.
5. Return the compressed structural context.




3. **Local LLM Integration (`ollama_client.py`)**
* Write an asynchronous Python client using `aiohttp`.
* Send the *compressed graph string* from the FastAPI backend to the local Ollama instance (`http://localhost:11434/api/generate`).
* Use the model `qwen2.5-coder:7b-instruct-q4_K_M`.
* Prompt the LLM to write a refactored Python patch based *only* on the compressed structural graph data. Return the LLM's patch through the FastAPI endpoint.



## Output Requirements

Provide the complete code for `compression.py`, `main_api.py`, and `ollama_client.py`.
Include a `README_RUN.md` file detailing exactly how to start the FastAPI server and the Ollama service simultaneously on a Windows/Linux machine, ensuring the user downloads the correct Qwen model.