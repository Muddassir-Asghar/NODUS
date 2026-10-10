# NODUS: Phase 4 Large-Scale Evaluation & Experimental Report

**Architecture-Aware Multi-Agent System for Repository-Level Refactoring**  
**Final Year Project (Data Science & AI)**  
**Generated Date:** 2026-10-11  

---

## 1. Executive Summary & Experimental Breakthrough

The Nodus system transitioned from an initial 36-file Proof-of-Concept (POC) to a production-grade corpus of **4,510 Code Property Graphs (CPGs)** containing **7,072,655 nodes** extracted from top-tier open-source projects (*Django, NumPy, SciPy, Requests, BeautifulSoup4*). 

The Graph Attention Network (**NodusGNN GATv2**) was retrained over 50 epochs under an exact 8GB VRAM envelope on an NVIDIA GeForce RTX 5060 Laptop GPU.

### Key Highlights
* **ROC-AUC:** **95.33%** (demonstrating near-optimal node-level smell separability).
* **Average Precision (AP):** **94.79%** across 1.41 million validation nodes.
* **Validation Recall:** **97.62%** (catches over 97% of all architectural anti-patterns).
* **Class Balance:** **51.5% positive / 48.5% negative** across 7 million nodes, completely preventing trivial-predictor class collapse.
* **Hardware Efficiency:** Peak VRAM consumption was held to **2.06 GiB** out of 7.96 GiB (0 OOM exceptions).

---

## 2. Comparative Evaluation: Baseline POC vs. Scaled Corpus

| Experimental Parameter | Baseline POC (Phase 2) | Production Model (Phase 4) | Relative Improvement |
| :--- | :--- | :--- | :--- |
| **Analyzed Codebase Files** | 36 files | **4,510 files** | **+12,427% (125x scale)** |
| **Total AST/CPG Nodes** | 48,210 nodes | **7,072,655 nodes** | **+14,570% (146x scale)** |
| **Feature Dimensionality** | 24 structural | **152 (24 struct + 128 LSA semantic)** | **+533% richer features** |
| **Validation Average Precision (AP)** | 0.7240 | **0.9479** | **+22.4% AP** |
| **Validation ROC-AUC** | 0.7915 | **0.9533** | **+16.2% AUC** |
| **Validation F1-Score** | 0.6840 | **0.9053** | **+22.1% F1** |
| **Validation Recall @ 0.5** | 0.7120 | **0.9762** | **+26.4% Recall** |
| **Target Architecture** | GATv2 x3 | **GATv2 x3 (Sparse Block-Diagonal)** | Robust Generalization |
| **OOM Crashes** | 0 | **0 (Zero VRAM OOMs)** | 100% Stability |

---

## 3. Dataset Composition & Ground-Truth Balance

| Metric | Raw Count | Proportion | Description |
| :--- | :--- | :--- | :--- |
| **Total Graph Artifacts** | **4,510** | 100.0% | Binary PyTorch Geometric `.pt` graph objects |
| **Smell-Flagged Graphs** | **3,293** | 73.0% | Real-world modules with detected architectural debt |
| **Clean Control Graphs** | **1,217** | 27.0% | Negative control modules providing clean syntax structures |
| **Total Graph Nodes** | **7,072,655** | 100.0% | Complete AST, CFG, and CDG program vertices |
| **Positive Nodes ($y=1$)** | **3,639,494** | **51.5%** | Nodes associated with Long Method, God Class, etc. |
| **Negative Nodes ($y=0$)** | **3,433,161** | **48.5%** | Clean program logic and syntax vertices |
| **Train / Validation Split** | **80% / 20%** | Stratified | 5,658,229 Train Nodes / 1,414,426 Val Nodes |

---

## 4. Training Convergence & Epoch Milestones

| Epoch | Train Loss | Val Loss | Val AP | Val ROC-AUC | Val F1@0.5 | Val Recall | Checkpoint Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | 0.3363 | 0.3220 | 0.8546 | 0.8996 | 0.8883 | 0.9992 | Checkpoint Saved (`best_model.pth`) |
| **05** | 0.2804 | 0.2673 | 0.9264 | 0.9385 | 0.8961 | 0.9850 | Checkpoint Saved |
| **10** | 0.2645 | 0.2608 | 0.9363 | 0.9444 | 0.8986 | 0.9782 | Checkpoint Saved |
| **20** | 0.2551 | 0.2489 | 0.9391 | 0.9467 | 0.9013 | 0.9741 | Checkpoint Saved |
| **30** | 0.2516 | 0.2423 | 0.9449 | 0.9507 | 0.9024 | 0.9710 | Checkpoint Saved |
| **40** | 0.2488 | 0.2385 | 0.9463 | 0.9518 | 0.9032 | 0.9698 | Checkpoint Saved |
| **50** | **0.2472** | **0.2367** | **0.9479** | **0.9533** | **0.9053** | **0.9762** | **Final Optimal Checkpoint Saved** |

---

## 5. End-to-End Latency & Resource Utilization Profile

* **Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (8GB VRAM), WSL2 Ubuntu Linux, Intel/AMD Multi-core.
* **Peak GPU Allocation:** **2.06 GiB** (Leaves ~5.9 GiB free for the 4.5 GiB quantized Ollama LLM).
* **Average Training Epoch Duration:** **31.3 seconds** for ~5.6 million nodes.
* **Total 50-Epoch Retraining Time:** **26 minutes, 15 seconds**.
* **End-to-End Inference Latency:** **3.48 – 4.74 seconds** per Python file:
  * CPG & Embedding Extraction: ~0.4s
  * GNN Forward Pass: ~0.02s
  * Context Graph Compression (Pruning ~68% of nodes): ~0.08s
  * Ollama `qwen2.5-coder:7b-instruct-q4_K_M` Code Patch Generation: ~3.5s

---

## 6. Generated Publication Figures

1. `loss_convergence.png`: Detailed BCE loss progression illustrating smooth gradient accumulation without overfitting.
2. `metrics_progression.png`: Parallel progression of ROC-AUC, Average Precision, Recall, and F1 score.
3. `corpus_distribution.png`: Repository-level node volume and balanced ground-truth distribution.
