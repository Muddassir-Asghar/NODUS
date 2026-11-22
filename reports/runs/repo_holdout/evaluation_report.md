# Nodus - Experimental Report

_Generated 2026-11-22 from on-disk artifacts by `src/evaluation/generate_report_artifacts.py`._

## 1. Corpus

* Graphs: **5,288**, nodes: **3,805,932**, design-smell nodes: **245,641 (6.5%)**
* Split mode: **repo** - no file contributes nodes to more than one split

| Split | Graphs | Nodes | Positive rate |
|---|---|---|---|
| train | 3,812 | 2,375,357 | 7.94% |
| expert | 14 | 4,382 | 5.48% |
| val | 542 | 293,963 | 5.60% |
| test | 920 | 1,132,230 | 3.56% |

| Smell type | Positive nodes |
|---|---|
| Global State | 90,025 |
| Complex Conditional | 61,680 |
| Switch Statements | 34,085 |
| Complex Container Comprehension | 14,947 |
| Long Method | 11,927 |
| Message Chains | 11,618 |
| Long Lambda Function | 5,488 |
| Duplicate Code | 5,483 |
| Long Parameter List | 5,327 |
| Multiply Nested Container | 4,607 |
| Long Message Chain | 2,966 |
| Complex Method | 2,921 |
| Long Ternary Conditional Expression | 2,894 |
| Lazy Class | 1,957 |
| Large Class | 1,443 |

## 2. Held-out results (NodusGNN)

Thresholds (node level and function/class level) calibrated on validation and applied unchanged; 3 seed(s). Function/class level: an entity is positive if any of its nodes is, scored by its max node probability. *Learnable types* drops entities whose only labels are smell types with too little training support (e.g. Shotgun Surgery).

| Split | Level | Entities / nodes | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| test | node | 1,132,230 | 0.9426 ± 0.0026 | 0.5006 ± 0.0278 | 0.4898 ± 0.0419 | 0.5838 ± 0.0203 | 0.5321 ± 0.0315 |
| test | function/class | 16,390 | 0.9475 ± 0.0082 | 0.9177 ± 0.0127 | 0.7395 ± 0.0230 | 0.8928 ± 0.0082 | 0.8088 ± 0.0166 |
| test | function/class, learnable types | 16,367 | 0.9484 ± 0.0083 | 0.9187 ± 0.0128 | 0.7392 ± 0.0230 | 0.8948 ± 0.0082 | 0.8095 ± 0.0167 |
| expert | node | 4,382 | 0.9180 ± 0.0232 | 0.3389 ± 0.0668 | 0.6774 ± 0.1095 | 0.0917 ± 0.0325 | 0.1607 ± 0.0541 |
| expert | function/class | 310 | 0.5827 ± 0.0097 | 0.8202 ± 0.0120 | 0.9043 ± 0.0411 | 0.0931 ± 0.0334 | 0.1673 ± 0.0568 |
| expert | function/class, learnable types | 142 | 0.7767 ± 0.0223 | 0.7596 ± 0.0275 | 0.8821 ± 0.0254 | 0.2176 ± 0.0458 | 0.3471 ± 0.0625 |
| val | node | 293,963 | 0.9480 ± 0.0018 | 0.6531 ± 0.0374 | 0.6851 ± 0.0295 | 0.6169 ± 0.0071 | 0.6490 ± 0.0168 |
| val | function/class | 6,304 | 0.9382 ± 0.0084 | 0.8540 ± 0.0247 | 0.7469 ± 0.0299 | 0.8484 ± 0.0083 | 0.7942 ± 0.0200 |
| val | function/class, learnable types | 6,290 | 0.9396 ± 0.0084 | 0.8552 ± 0.0249 | 0.7461 ± 0.0301 | 0.8517 ± 0.0084 | 0.7952 ± 0.0203 |

## 3. Baselines (same splits, no message passing)

| Model | Split | Level | ROC-AUC | AP | F1 |
|---|---|---|---|---|---|
| prior | test | node | 0.5000 | 0.0356 | 0.0688 |
| prior | expert | node | 0.5000 | 0.0548 | 0.1039 |
| type_prior | test | node | 0.6530 | 0.0906 | 0.1392 |
| type_prior | expert | node | 0.9894 | 0.7337 | 0.4396 |
| size_rule | test | node | 0.5596 | 0.1484 | 0.1825 |
| size_rule | expert | node | 0.9943 | 0.8517 | 0.8727 |
| logreg | test | node | 0.6646 | 0.1063 | 0.1124 |
| logreg | expert | node | 0.8147 | 0.2190 | 0.1738 |
| mlp | test | node | 0.7942 | 0.2591 | 0.2811 |
| mlp | expert | node | 0.3114 | 0.1503 | 0.2027 |
| prior | test | function/class | 0.5000 | 0.3326 | 0.4992 |
| prior | expert | function/class | 0.5000 | 0.7742 | 0.8727 |
| type_prior | test | function/class | 0.5091 | 0.3372 | 0.1675 |
| type_prior | expert | function/class | 0.4679 | 0.7655 | 0.0923 |
| size_rule | test | function/class | 0.9147 | 0.9092 | 0.8638 |
| size_rule | expert | function/class | 0.6654 | 0.8517 | 0.0488 |
| logreg | test | function/class | 0.8065 | 0.6270 | 0.6488 |
| logreg | expert | function/class | 0.4197 | 0.7640 | 0.1685 |
| mlp | test | function/class | 0.9349 | 0.9166 | 0.7862 |
| mlp | expert | function/class | 0.5213 | 0.7972 | 0.1765 |
| prior | test | function/class, learnable types | 0.5000 | 0.3317 | 0.4982 |
| prior | expert | function/class, learnable types | 0.5000 | 0.5070 | 0.6729 |
| type_prior | test | function/class, learnable types | 0.5086 | 0.3360 | 0.1660 |
| type_prior | expert | function/class, learnable types | 0.5262 | 0.5225 | 0.2609 |
| size_rule | test | function/class, learnable types | 0.9155 | 0.9103 | 0.8657 |
| size_rule | expert | function/class, learnable types | 0.9165 | 0.8905 | 0.1538 |
| logreg | test | function/class, learnable types | 0.8072 | 0.6269 | 0.6489 |
| logreg | expert | function/class, learnable types | 0.6992 | 0.7300 | 0.3600 |
| mlp | test | function/class, learnable types | 0.9358 | 0.9176 | 0.7867 |
| mlp | expert | function/class, learnable types | 0.7313 | 0.7573 | 0.4000 |

## 4. Training

| Epoch | Train loss | Val loss | Val AP | Val AUC | Val F1@0.5 | Val recall@0.5 |
|---|---|---|---|---|---|---|
| 1 | 1.2118 | 0.6816 | 0.3482 | 0.8799 | 0.3352 | 0.7396 |
| 5 | 0.7380 | 0.5983 | 0.4991 | 0.9281 | 0.4953 | 0.7183 |
| 10 | 0.6321 | 0.4826 | 0.6011 | 0.9436 | 0.5216 | 0.8017 |
| 15 | 0.5910 | 0.4992 | 0.6194 | 0.9445 | 0.5266 | 0.8008 |
| 20 | 0.5409 | 0.5432 | 0.6129 | 0.9427 | 0.5795 | 0.7350 |
| 25 | 0.5375 | 0.4634 | 0.6284 | 0.9496 | 0.4736 | 0.8699 |
| 30 | 0.4824 | 0.4750 | 0.6966 | 0.9518 | 0.5260 | 0.8423 |
| 35 | 0.4887 | 0.4999 | 0.5866 | 0.9432 | 0.5163 | 0.8291 |
| 40 | 0.4604 | 0.5052 | 0.6306 | 0.9462 | 0.5511 | 0.7994 |
| 43 | 0.4484 | 0.4834 | 0.7003 | 0.9506 | 0.5572 | 0.8036 |
| 45 | 0.4513 | 0.4963 | 0.6859 | 0.9503 | 0.5586 | 0.8001 |
| 50 | 0.4436 | 0.4921 | 0.6773 | 0.9494 | 0.5565 | 0.8028 |
| 55 | 0.4406 | 0.5024 | 0.6642 | 0.9485 | 0.5574 | 0.8000 |
| 60 | 0.4351 | 0.4972 | 0.6734 | 0.9488 | 0.5556 | 0.8024 |
| 63 | 0.4393 | 0.5027 | 0.6732 | 0.9487 | 0.5588 | 0.7992 |

Mean epoch time 20.8 s, total 21.9 min.

## 5. Prompt-token accounting

Tokenizer: **qwen2.5 tokenizer.json (qwen2.5-coder-tokenizer.json)**; detector: gnn; graph pipeline: python. Contexts are measured in the compact format the API sends; the full-CPG baseline uses the same format, so the context reduction is due to pruning alone.

### samples/ (7 small modules)

* Structural context vs. full CPG: **-81.25%** (CPG nodes pruned: 82.1%)
* Whole prompt vs. source + full CPG: **-58.36%**
* Whole prompt vs. source-only (flat-text) prompt: **+88.86%** (the cost of adding structure to a small module)

### Held-out corpus files (40 test-split files spread over the size range)

*Whole-file*: the model rewrites the module. *Scoped* (`/refactor-smell`, `scope=auto`): only the flagged top-level definition plus a module outline is sent and the answer is spliced back (modules under 120 lines stay whole-file). *Output basis*: what the model has to write back.

* Totals: whole-file prompt **+44.49%** vs raw, scoped prompt **+12.39%** vs raw, output basis **-34.35%** vs the whole module (14 of 40 files entity-scoped).

| Lines | Files | Entity-scoped | Prompt / raw (whole-file) | Prompt / raw (scoped) | Output scoped / whole module |
|---|---|---|---|---|---|
| 0-120 | 18 | 0 | 1.93 | 1.93 | 1.00 |
| 120-300 | 10 | 5 | 2.13 | 1.69 | 0.82 |
| 300-800 | 7 | 5 | 1.74 | 1.07 | 0.39 |
| 800-inf | 5 | 4 | 1.37 | 0.69 | 0.31 |

