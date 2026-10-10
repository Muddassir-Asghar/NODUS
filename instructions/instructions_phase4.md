
---

### Copy and Paste this Prompt to your Coding Agent:

**Prompt:**

> "You are an elite, expert-level AI Developer and Machine Learning Engineer. I am building my Data Science Final Year Project named **Nodus**, an Architecture-Aware Multi-Agent System for Repository-Level Refactoring.
> We have successfully completed Phases 1 through 3 on a small proof-of-concept dataset. We are now executing **Phase 4: Large-Scale Custom Corpus Generation**. Because my machine is an RTX 5060 laptop with 8GB of VRAM and limited SSD storage, strict memory and storage management are absolute priorities.
> I have attached a file called `instructions_phase4.md`. This file contains the precise architectural design and functional requirements to transition our pipeline from pre-packaged datasets to mining massive real-world repositories (like Django and NumPy) using automated static analysis oracles.
> **Your execution rules are as follows:**
> 1. Read the attached markdown file thoroughly.
> 2. Write complete, production-ready Python/Bash code. **DO NOT** use lazy placeholders like `# TODO: implement logic here`. Write the actual logic for subprocess execution, CSV aggregation, and file deletion.
> 3. Ensure all code includes proper error handling, especially for the static analysis tools (Radon, Pylint, Smellcheck) and file streaming (deleting JSONs to save SSD space).
> 4. Output the code block by block, clearly stating the file path and name above each block (e.g., `src/data_prep/auto_oracle.py`).
> 
> 
> Please acknowledge that you understand the context and storage constraints, and then provide the code for Phase 4."

---

# Phase 4: Large-Scale Custom Corpus Generation & Pipeline Streaming

## Context

You are an expert Data Engineer and Python Developer. We have successfully verified our GNN and LLM pipeline on a 36-file POC dataset. To make this a production-grade Data Science model, we must scale our training data to 10,000+ files without manual labeling.
Your task is to update our ingestion pipeline to clone massive open-source repositories, run a suite of static analysis tools ("Auto-Oracle") to generate our own code smell labels, and modify our PyG conversion script to stream data (deleting Joern JSONs dynamically) to prevent running out of SSD storage.

## Tasks to Implement

### 1. Large-Scale Repo Fetcher (Update `src/data_prep/fetch_repo.py`)

* Update the fetcher script to clone the following massive, industry-standard Python repositories into `data/raw/`:
* `django/django`

* `numpy/numpy`

* `scipy/scipy`

* `psf/requests`

* `wention/BeautifulSoup4`



* Ensure the script handles Git cloning efficiently (e.g., using `--depth 1` to save space and time).

### 2. The "Auto-Oracle" Label Generator (`src/data_prep/auto_oracle.py`)

* Write a Python script that runs the following static analysis tools over the downloaded repositories in `data/raw/` to automatically detect code smells:
* **Radon:** Use `subprocess` to run Radon and calculate Cyclomatic Complexity (CC) and Maintainability Index (MI). Flag any method with a CC > 15 as `LongMethod` or `ComplexMethod`.


* **Pylint & Flake8:** Run these to parse class/module metrics to flag `LargeClass` or `GodClass` based on standard violation outputs.


* **Smellcheck:** Run this modern Python tool, which uses 55 AST checks to flag 82 architectural patterns (e.g., excessive coupling, duplicate logic).




* Aggregate the outputs from all these tools into a single, clean CSV file at `data/labels/nodus_unified_smells.csv`. The CSV must contain `file_path`, `line_number`, and `smell_type`.

### 3. Storage-Optimized Graph Converter (Update `src/data_prep/graph_converter.py`)

* Parsing 10,000+ files with Joern will generate over 20GB of massive JSON files.
* Update the `graph_converter.py` script to use a **"Streaming/Cleanup" pattern**.
* Immediately after a Joern JSON file is successfully converted into a PyTorch Geometric `.pt` binary tensor and saved to `data/processed/`, the script MUST run `os.remove(json_path)` to delete the raw JSON file from `data/cpg_json/`. This guarantees the SSD storage footprint remains incredibly low during massive batch processing.

### 4. Master Pipeline Runner (`run_phase4_pipeline.sh`)

* Write a single bash script that executes the entire automated flow sequentially:
1. `python src/data_prep/fetch_repo.py`
2. `python src/data_prep/auto_oracle.py`
3. `python src/data_prep/cpg_extractor.py` (Runs Joern)
4. `python src/data_prep/graph_converter.py` (Converts to PyG and deletes JSONs)
5. `python src/gnn/label_mapper.py` (Maps the Auto-Oracle CSV labels to the PyG nodes)



## Output Requirements

Provide the complete Python code for the updated `fetch_repo.py`, the new `auto_oracle.py`, the updated `graph_converter.py`, and the `run_phase4_pipeline.sh` script. Ensure `requirements.txt` is updated to include `radon`, `pylint`, `flake8`, and `smellcheck`.