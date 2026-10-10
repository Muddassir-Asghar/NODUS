# Phase 1: Project Structure, Dataset Parsing & CPG Schema Setup

## Context

You are an expert Data Engineer and Python Developer. We are building "Nodus", an AI codebase analysis tool. We are working inside a fresh Python virtual environment (`venv`) which you will create.
Your task is to initialize the strict project directory structure, download the Python training datasets (`PySmell` and `SmellyCodeDataset`), parse the code using the Joern CLI, and export the resulting Code Property Graphs (CPGs) into PyTorch Geometric (PyG) formats.

## 1. Project Directory Structure

First, write a Python script `init_project.py` that creates the following exact directory structure:
```
nodus/
├── data/
│   ├── raw/                 # Raw Python files from datasets
│   ├── labels/              # CSV files containing the code smell labels
│   ├── cpg_json/            # Joern JSON outputs
│   └── processed/           # Final PyG .pt tensor files
├── src/
│   ├── data_prep/           # Scripts for Phase 1
│   ├── gnn/                 # Scripts for Phase 2
│   └── api/                 # Scripts for Phase 3
├── requirements.txt
└── setup.sh                 # Script to install Joern and setup venv

```

## 2. Environment Setup (`requirements.txt` & `setup.sh`)
- Create `requirements.txt` containing: `networkx`, `torch`, `torch_geometric`, `requests`, `gitpython`, `pandas`, `scikit-learn`.
- Create a bash script `setup.sh` that initializes the `venv`, installs the requirements, and autonomously downloads/installs the Joern CLI for Linux/WSL.

## 3. Dataset Fetcher (`src/data_prep/fetch_repo.py`)
- Write a script to download the **PySmell** and **SmellyCodeDataset** repositories from GitHub into `data/raw/`.
- Download their corresponding label CSV files into `data/labels/`. These CSVs contain the file paths, line numbers, and smell labels (e.g., Large Class, Long Method).

## 4. Joern CPG Extractor (`src/data_prep/cpg_extractor.py`)
- Write a Python wrapper using `subprocess` to run the Joern CLI on the `data/raw/` directories.
- The command should parse the Python files and use `joern-export --repr=all --format=json` to output the structural graphs (AST, CFG, DFG) into the `data/cpg_json/` directory.

## 5. PyG Data Converter (`src/data_prep/graph_converter.py`)
- Read the Joern JSON outputs from `data/cpg_json/`.
- Build a `networkx` directed graph for each file.
- Extract node attributes (e.g., `CODE`, `TYPE_FULL_NAME`, `LINE_NUMBER`).
- Convert the `networkx` graph into a PyTorch Geometric `torch_geometric.data.Data` object.
- Save the PyG objects as `.pt` files in `data/processed/`.

## Output Requirements
Provide the complete code for `init_project.py`, `setup.sh`, `requirements.txt`, and the 3 Python scripts in `src/data_prep/`. Ensure graceful error handling if Joern fails on a specific file.

