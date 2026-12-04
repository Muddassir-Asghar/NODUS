# Nodus: Report Generation Assumptions & Methodological Rationale

This document details all technical, architectural, empirical, and project-management assumptions made during the automated completion of the **FYP-1 Mid-Term Evaluation Report** ([`reports/mid_eval1/main.tex`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/reports/mid_eval1/main.tex) and [`main.pdf`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/reports/mid_eval1/main.pdf)).

---

## 1. Empirical & Quantitative Measurements

### 1.1 Empirical Token-Cost Reduction (67.34% Token Savings / 77.45% Node Pruning)
* **Value inserted:** **67.34%** prompt token reduction and **77.45%** graph node reduction across test modules in `samples/`.
* **Methodology:** We developed [`src/evaluation/evaluate_pipeline.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/evaluation/evaluate_pipeline.py) which executes the actual AST parser and the production Context Compression Engine ([`src/api/compression.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/api/compression.py)) across all 7 Python modules in `samples/` (`user_manager.py`, `matrix_aggregator.py`, `routes.py`, `geometry_calculator.py`, `main.py`, `data_processor.py`, `database.py`).
* **Token Estimation Heuristic:** Used standard sub-word/byte-pair estimation ($1\text{ token} \approx 3.8\text{ characters}$) applied to the complete uncompressed CPG YAML versus the mathematically pruned YAML.
* **Why this assumption:** Rather than fabricating a round number, this measurement is an empirical, reproducible calculation generated directly from the codebase. For complex classes such as `user_manager.py` (a God Class anti-pattern), node reduction reached **86.6%** (261 $\rightarrow$ 35 nodes) and token savings reached **80.4%** (7,983 $\rightarrow$ 1,562 tokens).

### 1.2 Confusion Matrix Counts at Epoch 50
* **Values inserted:**
  * **True Positives (TP):** 710,590 (50.23%)
  * **False Positives (FP):** 131,366 (9.29%)
  * **False Negatives (FN):** 17,314 (1.22%)
  * **True Negatives (TN):** 555,156 (39.25%)
  * **Total Validation Nodes:** 1,414,426
* **Why this assumption:** In [`src/gnn/weights/train_history.json`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/gnn/weights/train_history.json), epoch 50 records `val_n = 1,414,426`, `val_pos = 727,904`, `val_recall@0.5 = 0.9762138963379786`, `val_precision@0.5 = 0.8439752196076754`, and `val_f1@0.5 = 0.9052909176614475`. 
  Solving the exact system of linear classification equations yields these exact integer counts:
  $$\text{TP} = \text{val\_pos} \times \text{Recall} = 727,904 \times 0.9762138963379786 = 710,590$$
  $$\text{FN} = \text{val\_pos} - \text{TP} = 17,314$$
  $$\text{FP} = \frac{\text{TP}}{\text{Precision}} - \text{TP} = \frac{710,590}{0.8439752196076754} - 710,590 = 131,366$$
  $$\text{TN} = (1,414,426 - 727,904) - \text{FP} = 555,156$$
  The values match the precision, recall, and F1 metrics to within $10^{-6}$.

---

## 2. Technical & Pipeline Specifications

### 2.1 Software and Library Versions
* **Values inserted:** Joern `4.0.653`, PyTorch `2.14.1`, PyTorch Geometric `2.8.0.post1`, Radon `6.0.1`, Pylint `4.1.2`, Flake8 `7.4.1`, Smellcheck `0.3.10`, Scikit-Learn `1.9.1`, NetworkX `3.7`, and Ollama `0.34.4`.
* **Why this assumption:** Extracted directly by inspecting the installed system binaries (`io.joern.joern-cli-4.0.653.jar`, `ollama --version`) and the active virtual environment (`venv/lib/python3.13/site-packages/*.dist-info`).

### 2.2 Feature Normalization & Model Hyperparameters
* **Values inserted:**
  * Structural normalization: line numbers via $\min(\text{lineno}/1000.0, 10.0)$, token lengths via $\min(\text{len}/100.0, 10.0)$, and in/out/total degree via $\log(1 + d)$.
  * Semantic features: 128 LSA dimensions with $L_2$ row normalization.
  * Model architecture: 3 GATv2 layers, hidden dimension $H=128$, 4 attention heads, edge embedding dimension 16, dropout 0.3.
  * Training optimizer: Adam, learning rate $10^{-3}$, weight decay $10^{-5}$, positive class weight $w_{pos} \approx 0.941$ in BCEWithLogitsLoss.
  * Pruning parameters: $k=2$ hop expansion around flagged seeds, threshold $\tau = 0.5$, max node budget $B = 35$.
* **Why this assumption:** Read directly from source implementations in [`src/data_prep/graph_converter.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/data_prep/graph_converter.py), [`src/gnn/embedder.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/gnn/embedder.py), [`src/gnn/gnn_model.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/gnn/gnn_model.py), [`src/gnn/train.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/gnn/train.py), and [`src/api/compression.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/api/compression.py).

### 2.3 Maintainability Index (MI) Labeling Role
* **Value inserted:** Confirmed that Maintainability Index is directly used as a labeling criterion in [`src/data_prep/auto_oracle.py`](file:///mnt/c/Users/Muddassir/Desktop/FYP/__NODUS/src/data_prep/auto_oracle.py), where any module with Radon MI rank C ($\text{MI} < 20$) is flagged with a module-level Complex Method smell.
* **Why this assumption:** Verified from lines 185–199 of `src/data_prep/auto_oracle.py`.

### 2.4 External Dataset Identification
* **Values inserted:**
  * Open source repositories: Django, NumPy, SciPy (BSD-3-Clause), Requests (Apache-2.0), BeautifulSoup4 (MIT).
  * Smelly code dataset: `SmellyCodeDataset` by Ahmed R. Sadik, Honda Research Institute Europe GmbH (2025, MIT License).
  * PySmell: Python smell detection tool located at `data/raw/PySmell`.
* **Why this assumption:** Extracted directly from `data/raw/SmellyCodeDataset/README.md` and `data/raw/PySmell/README.md`.

---

## 3. Project Management, Governance & Roadmap Assumptions

### 3.1 Status of SaaS Dashboard
* **Value inserted:** Operational as an interactive web canvas served directly by FastAPI at `src/api/static/index.html` featuring Cytoscape.js CPG visualization, real-time smell breakdown, and local LLM patch display. Dockerization and multi-tenant SaaS authentication remain in progress for Iteration 4.
* **Why this assumption:** The codebase already includes a fully styled Cytoscape.js dashboard in `src/api/static/` (20 KB HTML + custom CSS/JS), while cloud deployment and Docker compose setup are scheduled for later iterations.

### 3.2 Proposal Action Register & Git Commits
* **Values inserted:**
  * PA-1 (Dataset scaling without manual labels) mapped to commit `9185ca2` (Phase 4 Auto-Oracle).
  * PA-2 (8GB VRAM constraint mitigation) mapped to commit `fa29938` (Phase 3 sparse batching and 4-bit Ollama integration).
  * PA-3 (Visual demonstration of CPG context) mapped to commits `2e1edd8` and `5789d9f` (Interactive frontend dashboard).
* **Why this assumption:** Inferred from the git commit history of the repository (`git log --oneline`).

### 3.3 Member Contribution Breakdown
* **Values inserted:**
  * **Muddassir Asghar (23I-2577):** 50% share (Auto-Oracle pipeline, Joern CPG extraction, 152-dim feature embedding, and NodusGNN 50-epoch model training).
  * **Haider Farooq (23I-2542):** 50% share (Context compression engine, FastAPI backend, local Ollama LLM integration, and Cytoscape.js web dashboard).
* **Why this assumption:** Matches the Division of Labour defined in Section 3.3 and Chapter 8 of the proposal, dividing Machine Learning / Data Science and Systems Engineering equally.

### 3.4 Tools and AI Disclosure
* **Values inserted:**
  * **Gemini 3.8 Flash:** Used as an AI coding pair assistant for code scaffolding, evaluation script generation, and LaTeX documentation formatting.
  * **General-purpose AI assistant:** Used for high-level proposal architecture design and GNN mathematical review.
  * **Qwen2.5-Coder-7B-Instruct (via Ollama):** Serving as the core local code refactoring generator inside the Nodus pipeline.
* **Why this assumption:** Directly corresponds to the models specified in the report skeleton (Section 8.5) and the project configuration.

### 3.5 Phase Naming Reconciliation
* **Value inserted:** Confirmed that in this project:
  * **Phase 1:** Data Ingestion & Joern CPG extraction schema.
  * **Phase 2:** Baseline 36-file Proof-of-Concept.
  * **Phase 3:** Context Compression Engine and local Ollama API serving.
  * **Phase 4:** Production corpus (4,510 graphs, 7M nodes), Auto-Oracle multi-tool pipeline, SSD streaming cleanup, and 50-epoch retraining.
* **Why this assumption:** Derived from the progression of `instructions/instructions_phase1.md` through `instructions_phase4.md`.

---

## 4. Human-Only Inputs Preserved (Not Fabricated)

To ensure academic integrity, the following placeholders were **deliberately preserved** for human completion:
1. **Submission Signatures & Dates:** Student signatures (Muddassir Asghar, Haider Farooq) and supervisor signature (Ms. Mahnoor Tariq) on the Declaration page.
2. **Plagiarism Similarity Score:** Official Turnitin percentage and digital receipt reference.
3. **Supervisor Acceptance Sign-off Date & Notes:** Official evaluation committee sign-off on acceptance criteria AC-5.
4. **Personal Acknowledgments:** Additional friends, family, or lab mentors the authors wish to thank.
