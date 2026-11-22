# Nodus - Experimental Report

_Generated 2026-11-22 from on-disk artifacts by `src/evaluation/generate_report_artifacts.py`._

## 1. Corpus

* Graphs: **5,287**, nodes: **6,560,259**, design-smell nodes: **417,214 (6.4%)**
* Split mode: **graph** - no file contributes nodes to more than one split

| Split | Graphs | Nodes | Positive rate |
|---|---|---|---|
| val | 753 | 882,723 | 7.63% |
| train | 3,696 | 4,692,210 | 6.46% |
| test | 824 | 976,906 | 4.74% |
| expert | 14 | 8,420 | 2.85% |

| Smell type | Positive nodes |
|---|---|
| Global State | 144,825 |
| Complex Conditional | 106,767 |
| Switch Statements | 53,171 |
| Complex Container Comprehension | 44,314 |
| Message Chains | 18,374 |
| Duplicate Code | 15,452 |
| Long Method | 11,918 |
| Long Lambda Function | 10,770 |
| Multiply Nested Container | 9,325 |
| Long Parameter List | 5,329 |
| Long Ternary Conditional Expression | 4,999 |
| Long Message Chain | 4,715 |
| Complex Method | 2,917 |
| Lazy Class | 1,957 |
| Large Class | 1,443 |

## 2. Held-out results (NodusGNN)

Thresholds (node level and function/class level) calibrated on validation and applied unchanged; 3 seed(s). Function/class level: an entity is positive if any of its nodes is, scored by its max node probability. *Learnable types* drops entities whose only labels are smell types with too little training support (e.g. Shotgun Surgery).

| Split | Level | Entities / nodes | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| test | node | 976,906 | 0.9357 ± 0.0023 | 0.5593 ± 0.0162 | 0.5256 ± 0.0081 | 0.6226 ± 0.0111 | 0.5698 ± 0.0016 |
| test | function/class | 10,649 | 0.9402 ± 0.0015 | 0.9068 ± 0.0013 | 0.7897 ± 0.0132 | 0.8416 ± 0.0123 | 0.8146 ± 0.0015 |
| test | function/class, learnable types | 10,613 | 0.9425 ± 0.0014 | 0.9090 ± 0.0013 | 0.7889 ± 0.0133 | 0.8463 ± 0.0123 | 0.8164 ± 0.0017 |
| expert | node | 8,420 | 0.9005 ± 0.0017 | 0.1878 ± 0.0240 | 0.3968 ± 0.0419 | 0.1167 ± 0.0000 | 0.1800 ± 0.0043 |
| expert | function/class | 310 | 0.5809 ± 0.0077 | 0.8107 ± 0.0076 | 0.7412 ± 0.0062 | 0.1194 ± 0.0039 | 0.2057 ± 0.0061 |
| expert | function/class, learnable types | 162 | 0.6861 ± 0.0305 | 0.7126 ± 0.0227 | 0.6508 ± 0.0112 | 0.2029 ± 0.0102 | 0.3093 ± 0.0131 |
| val | node | 882,723 | 0.9415 ± 0.0027 | 0.7345 ± 0.0050 | 0.6704 ± 0.0072 | 0.6691 ± 0.0053 | 0.6697 ± 0.0021 |
| val | function/class | 9,290 | 0.9362 ± 0.0013 | 0.8955 ± 0.0014 | 0.7727 ± 0.0113 | 0.8480 ± 0.0120 | 0.8084 ± 0.0020 |
| val | function/class, learnable types | 9,267 | 0.9369 ± 0.0013 | 0.8960 ± 0.0014 | 0.7717 ± 0.0115 | 0.8492 ± 0.0115 | 0.8084 ± 0.0022 |

## 3. Baselines (same splits, no message passing)

| Model | Split | Level | ROC-AUC | AP | F1 |
|---|---|---|---|---|---|
| prior | test | node | 0.5000 | 0.0474 | 0.0905 |
| prior | expert | node | 0.5000 | 0.0285 | 0.0554 |
| type_prior | test | node | 0.5442 | 0.0685 | 0.0962 |
| type_prior | expert | node | 0.9930 | 0.6922 | 0.1089 |
| size_rule | test | node | 0.5300 | 0.1002 | 0.0905 |
| size_rule | expert | node | 0.9971 | 0.8517 | 0.0554 |
| logreg | test | node | 0.6629 | 0.1190 | 0.1600 |
| logreg | expert | node | 0.6033 | 0.1280 | 0.1831 |
| mlp | test | node | 0.7424 | 0.1954 | 0.2354 |
| mlp | expert | node | 0.7368 | 0.1055 | 0.1247 |
| prior | test | function/class | 0.5000 | 0.3268 | 0.4926 |
| prior | expert | function/class | 0.5000 | 0.7742 | 0.8727 |
| type_prior | test | function/class | 0.5569 | 0.3668 | 0.4926 |
| type_prior | expert | function/class | 0.4679 | 0.7655 | 0.8727 |
| size_rule | test | function/class | 0.8333 | 0.8181 | 0.7353 |
| size_rule | expert | function/class | 0.6654 | 0.8517 | 0.0800 |
| logreg | test | function/class | 0.8735 | 0.7751 | 0.7672 |
| logreg | expert | function/class | 0.4753 | 0.7898 | 0.0945 |
| mlp | test | function/class | 0.8940 | 0.8589 | 0.7493 |
| mlp | expert | function/class | 0.4690 | 0.7857 | 0.1654 |
| prior | test | function/class, learnable types | 0.5000 | 0.3245 | 0.4900 |
| prior | expert | function/class, learnable types | 0.5000 | 0.5679 | 0.7244 |
| type_prior | test | function/class, learnable types | 0.5558 | 0.3635 | 0.4900 |
| type_prior | expert | function/class, learnable types | 0.5081 | 0.5721 | 0.7244 |
| size_rule | test | function/class, learnable types | 0.8366 | 0.8207 | 0.7399 |
| size_rule | expert | function/class, learnable types | 0.7887 | 0.8251 | 0.1961 |
| logreg | test | function/class, learnable types | 0.8748 | 0.7755 | 0.7686 |
| logreg | expert | function/class, learnable types | 0.7597 | 0.8089 | 0.2264 |
| mlp | test | function/class, learnable types | 0.8956 | 0.8605 | 0.7508 |
| mlp | expert | function/class, learnable types | 0.6637 | 0.7645 | 0.3729 |

## 4. Training

| Epoch | Train loss | Val loss | Val AP | Val AUC | Val F1@0.5 | Val recall@0.5 |
|---|---|---|---|---|---|---|
| 1 | 1.2366 | 1.0647 | 0.3013 | 0.8269 | 0.2603 | 0.8550 |
| 5 | 0.7418 | 0.8345 | 0.5207 | 0.9147 | 0.4982 | 0.7390 |
| 10 | 0.6589 | 0.6692 | 0.6168 | 0.9332 | 0.4581 | 0.8821 |
| 15 | 0.5873 | 0.6787 | 0.6273 | 0.9355 | 0.4271 | 0.9058 |
| 20 | 0.5372 | 0.7990 | 0.6576 | 0.9378 | 0.5551 | 0.8136 |
| 25 | 0.5128 | 0.7925 | 0.6856 | 0.9385 | 0.5856 | 0.7944 |
| 30 | 0.4883 | 0.6840 | 0.7196 | 0.9433 | 0.5393 | 0.8468 |
| 35 | 0.4609 | 0.7351 | 0.7291 | 0.9432 | 0.5606 | 0.8308 |
| 40 | 0.4395 | 0.7144 | 0.7182 | 0.9446 | 0.5480 | 0.8483 |
| 45 | 0.4115 | 0.8143 | 0.7309 | 0.9429 | 0.5656 | 0.8329 |
| 50 | 0.3914 | 0.9078 | 0.7308 | 0.9407 | 0.6005 | 0.8056 |
| 55 | 0.3924 | 0.8621 | 0.7306 | 0.9403 | 0.5982 | 0.8025 |
| 58 | 0.3715 | 0.7713 | 0.7393 | 0.9451 | 0.5750 | 0.8358 |
| 60 | 0.3695 | 0.9045 | 0.7356 | 0.9416 | 0.6013 | 0.8010 |
| 65 | 0.3669 | 0.8182 | 0.7330 | 0.9445 | 0.5698 | 0.8420 |
| 70 | 0.3586 | 0.8728 | 0.7353 | 0.9422 | 0.5911 | 0.8124 |
| 75 | 0.3498 | 0.9362 | 0.7360 | 0.9399 | 0.5955 | 0.7967 |
| 78 | 0.3464 | 0.9494 | 0.7366 | 0.9401 | 0.5942 | 0.7984 |

Mean epoch time 31.7 s, total 41.3 min.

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

