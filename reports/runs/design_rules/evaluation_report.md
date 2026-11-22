# Nodus - Experimental Report

_Generated 2026-11-22 from on-disk artifacts by `src/evaluation/generate_report_artifacts.py`._

## 1. Corpus

* Graphs: **5,288**, nodes: **3,805,932**, design-smell nodes: **248,230 (6.5%)**
* Split mode: **graph** - no file contributes nodes to more than one split

| Split | Graphs | Nodes | Positive rate |
|---|---|---|---|
| val | 753 | 500,339 | 7.14% |
| train | 3,697 | 2,730,355 | 6.79% |
| test | 824 | 570,856 | 4.71% |
| expert | 14 | 4,382 | 5.48% |

| Smell type | Positive nodes |
|---|---|
| Global State | 90,025 |
| Complex Conditional | 61,680 |
| Switch Statements | 33,731 |
| Complex Container Comprehension | 14,947 |
| Long Method | 11,927 |
| Message Chains | 11,522 |
| Data Clumps | 5,761 |
| Long Lambda Function | 5,488 |
| Duplicate Code | 5,383 |
| Long Parameter List | 5,327 |
| Multiply Nested Container | 4,607 |
| Long Message Chain | 2,966 |
| Complex Method | 2,921 |
| Long Ternary Conditional Expression | 2,894 |
| Lazy Class | 1,957 |

## 2. Held-out results (NodusGNN)

Thresholds (node level and function/class level) calibrated on validation and applied unchanged; 3 seed(s). Function/class level: an entity is positive if any of its nodes is, scored by its max node probability. *Learnable types* drops entities whose only labels are smell types with too little training support (e.g. Shotgun Surgery).

| Split | Level | Entities / nodes | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| test | node | 570,856 | 0.9474 ± 0.0005 | 0.6211 ± 0.0081 | 0.5766 ± 0.0206 | 0.6648 ± 0.0183 | 0.6170 ± 0.0052 |
| test | function/class | 10,640 | 0.9455 ± 0.0005 | 0.9183 ± 0.0005 | 0.8022 ± 0.0050 | 0.8710 ± 0.0116 | 0.8352 ± 0.0063 |
| test | function/class, learnable types | 10,597 | 0.9470 ± 0.0005 | 0.9195 ± 0.0005 | 0.8010 ± 0.0051 | 0.8745 ± 0.0117 | 0.8361 ± 0.0064 |
| expert | node | 4,382 | 0.9636 ± 0.0023 | 0.4989 ± 0.0137 | 0.6546 ± 0.0035 | 0.1264 ± 0.0020 | 0.2119 ± 0.0029 |
| expert | function/class | 310 | 0.5623 ± 0.0259 | 0.8227 ± 0.0072 | 0.8374 ± 0.0678 | 0.1222 ± 0.0039 | 0.2130 ± 0.0040 |
| expert | function/class, learnable types | 206 | 0.6878 ± 0.0224 | 0.8153 ± 0.0082 | 0.8374 ± 0.0678 | 0.2157 ± 0.0069 | 0.3423 ± 0.0035 |
| val | node | 500,339 | 0.9592 ± 0.0002 | 0.7566 ± 0.0026 | 0.6875 ± 0.0218 | 0.6974 ± 0.0210 | 0.6918 ± 0.0040 |
| val | function/class | 9,259 | 0.9405 ± 0.0016 | 0.9102 ± 0.0029 | 0.7734 ± 0.0031 | 0.8856 ± 0.0034 | 0.8257 ± 0.0014 |
| val | function/class, learnable types | 9,231 | 0.9412 ± 0.0016 | 0.9104 ± 0.0029 | 0.7721 ± 0.0031 | 0.8864 ± 0.0034 | 0.8253 ± 0.0014 |

## 3. Baselines (same splits, no message passing)

| Model | Split | Level | ROC-AUC | AP | F1 |
|---|---|---|---|---|---|
| prior | test | node | 0.5000 | 0.0471 | 0.0899 |
| prior | expert | node | 0.5000 | 0.0548 | 0.1039 |
| type_prior | test | node | 0.6142 | 0.1005 | 0.1439 |
| type_prior | expert | node | 0.9894 | 0.7337 | 0.3069 |
| size_rule | test | node | 0.5580 | 0.1445 | 0.0899 |
| size_rule | expert | node | 0.9943 | 0.8517 | 0.1039 |
| logreg | test | node | 0.6867 | 0.1504 | 0.1657 |
| logreg | expert | node | 0.8951 | 0.3125 | 0.2787 |
| mlp | test | node | 0.7888 | 0.2966 | 0.3123 |
| mlp | expert | node | 0.5207 | 0.1342 | 0.2027 |
| prior | test | function/class | 0.5000 | 0.3511 | 0.5198 |
| prior | expert | function/class | 0.5000 | 0.7742 | 0.8727 |
| type_prior | test | function/class | 0.5515 | 0.3868 | 0.5198 |
| type_prior | expert | function/class | 0.4679 | 0.7655 | 0.8727 |
| size_rule | test | function/class | 0.8222 | 0.8108 | 0.7067 |
| size_rule | expert | function/class | 0.6654 | 0.8517 | 0.0876 |
| logreg | test | function/class | 0.8155 | 0.6701 | 0.6804 |
| logreg | expert | function/class | 0.4096 | 0.7636 | 0.3333 |
| mlp | test | function/class | 0.9092 | 0.8808 | 0.7712 |
| mlp | expert | function/class | 0.5436 | 0.8238 | 0.2639 |
| prior | test | function/class, learnable types | 0.5000 | 0.3485 | 0.5169 |
| prior | expert | function/class, learnable types | 0.5000 | 0.6602 | 0.7953 |
| type_prior | test | function/class, learnable types | 0.5492 | 0.3822 | 0.5169 |
| type_prior | expert | function/class, learnable types | 0.4870 | 0.6549 | 0.7953 |
| size_rule | test | function/class, learnable types | 0.8249 | 0.8129 | 0.7109 |
| size_rule | expert | function/class, learnable types | 0.7956 | 0.8529 | 0.1497 |
| logreg | test | function/class, learnable types | 0.8163 | 0.6680 | 0.6794 |
| logreg | expert | function/class, learnable types | 0.6232 | 0.7644 | 0.5102 |
| mlp | test | function/class, learnable types | 0.9107 | 0.8821 | 0.7720 |
| mlp | expert | function/class, learnable types | 0.6976 | 0.8285 | 0.4130 |

## 4. Training

| Epoch | Train loss | Val loss | Val AP | Val AUC | Val F1@0.5 | Val recall@0.5 |
|---|---|---|---|---|---|---|
| 1 | 1.1998 | 0.8681 | 0.4061 | 0.8692 | 0.3369 | 0.8107 |
| 5 | 0.7242 | 0.6339 | 0.5774 | 0.9330 | 0.4811 | 0.8504 |
| 10 | 0.6520 | 0.5752 | 0.6423 | 0.9459 | 0.4799 | 0.9035 |
| 15 | 0.5795 | 0.5914 | 0.6791 | 0.9507 | 0.5809 | 0.8290 |
| 20 | 0.5424 | 0.5656 | 0.6537 | 0.9492 | 0.5107 | 0.8960 |
| 25 | 0.5182 | 0.5628 | 0.6809 | 0.9513 | 0.5485 | 0.8781 |
| 30 | 0.5021 | 0.5150 | 0.7217 | 0.9567 | 0.5624 | 0.8782 |
| 35 | 0.4873 | 0.5190 | 0.7495 | 0.9589 | 0.6067 | 0.8579 |
| 40 | 0.4673 | 0.5502 | 0.7424 | 0.9581 | 0.6060 | 0.8463 |
| 45 | 0.4423 | 0.5453 | 0.7427 | 0.9573 | 0.5830 | 0.8633 |
| 50 | 0.4318 | 0.5447 | 0.7473 | 0.9581 | 0.5861 | 0.8664 |
| 55 | 0.4245 | 0.5316 | 0.7486 | 0.9585 | 0.6053 | 0.8562 |
| 60 | 0.4259 | 0.5476 | 0.7602 | 0.9594 | 0.6270 | 0.8349 |
| 65 | 0.4074 | 0.5634 | 0.7557 | 0.9584 | 0.6162 | 0.8523 |
| 70 | 0.3910 | 0.5400 | 0.7583 | 0.9589 | 0.5832 | 0.8723 |
| 75 | 0.3886 | 0.5705 | 0.7540 | 0.9587 | 0.6147 | 0.8476 |
| 80 | 0.3849 | 0.5756 | 0.7556 | 0.9579 | 0.6121 | 0.8477 |

Mean epoch time 24.7 s, total 32.9 min.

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

