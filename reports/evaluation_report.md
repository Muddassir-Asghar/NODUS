# Nodus - Experimental Report

_Generated 2026-11-21 from on-disk artifacts by `src/evaluation/generate_report_artifacts.py`._

## 1. Corpus

* Graphs: **5,288**, nodes: **3,805,932**, design-smell nodes: **246,827 (6.5%)**
* Split mode: **graph** - no file contributes nodes to more than one split

| Split | Graphs | Nodes | Positive rate |
|---|---|---|---|
| val | 753 | 500,339 | 7.09% |
| train | 3,697 | 2,730,355 | 6.72% |
| test | 824 | 570,856 | 4.66% |
| expert | 14 | 4,382 | 32.54% |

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
| test | node | 570,856 | 0.9474 ± 0.0016 | 0.6306 ± 0.0016 | 0.5837 ± 0.0038 | 0.6603 ± 0.0073 | 0.6196 ± 0.0053 |
| test | function/class | 10,640 | 0.9521 ± 0.0010 | 0.9241 ± 0.0008 | 0.8213 ± 0.0104 | 0.8413 ± 0.0058 | 0.8311 ± 0.0026 |
| test | function/class, learnable types | 10,603 | 0.9540 ± 0.0011 | 0.9259 ± 0.0010 | 0.8205 ± 0.0103 | 0.8460 ± 0.0063 | 0.8330 ± 0.0024 |
| expert | node | 4,382 | 0.9415 ± 0.0068 | 0.3749 ± 0.0017 | 0.6669 ± 0.0162 | 0.1222 ± 0.0020 | 0.2066 ± 0.0034 |
| expert | function/class | 310 | 0.6037 ± 0.0034 | 0.8338 ± 0.0020 | 0.8829 ± 0.0743 | 0.1194 ± 0.0039 | 0.2103 ± 0.0075 |
| expert | function/class, learnable types | 142 | 0.8141 ± 0.0057 | 0.7927 ± 0.0023 | 0.8338 ± 0.1001 | 0.2593 ± 0.0131 | 0.3947 ± 0.0239 |
| val | node | 500,339 | 0.9592 ± 0.0006 | 0.7566 ± 0.0032 | 0.6934 ± 0.0017 | 0.6914 ± 0.0069 | 0.6924 ± 0.0034 |
| val | function/class | 9,259 | 0.9488 ± 0.0016 | 0.9164 ± 0.0022 | 0.7945 ± 0.0066 | 0.8620 ± 0.0076 | 0.8268 ± 0.0035 |
| val | function/class, learnable types | 9,233 | 0.9498 ± 0.0016 | 0.9171 ± 0.0022 | 0.7934 ± 0.0066 | 0.8637 ± 0.0076 | 0.8270 ± 0.0035 |

## 3. Baselines (same splits, no message passing)

| Model | Split | Level | ROC-AUC | AP | F1 |
|---|---|---|---|---|---|
| prior | test | node | 0.5000 | 0.0466 | 0.0890 |
| prior | expert | node | 0.5000 | 0.0548 | 0.1039 |
| type_prior | test | node | 0.6099 | 0.0945 | 0.1399 |
| type_prior | expert | node | 0.9894 | 0.7337 | 0.3069 |
| size_rule | test | node | 0.5532 | 0.1386 | 0.0890 |
| size_rule | expert | node | 0.9943 | 0.8517 | 0.1039 |
| logreg | test | node | 0.6830 | 0.1379 | 0.1617 |
| logreg | expert | node | 0.8515 | 0.2451 | 0.1757 |
| mlp | test | node | 0.7971 | 0.2871 | 0.2889 |
| mlp | expert | node | 0.4067 | 0.1804 | 0.2395 |
| prior | test | function/class | 0.5000 | 0.3262 | 0.4920 |
| prior | expert | function/class | 0.5000 | 0.7742 | 0.8727 |
| type_prior | test | function/class | 0.5574 | 0.3667 | 0.4920 |
| type_prior | expert | function/class | 0.4679 | 0.7655 | 0.8727 |
| size_rule | test | function/class | 0.8336 | 0.8185 | 0.7364 |
| size_rule | expert | function/class | 0.6654 | 0.8517 | 0.0800 |
| logreg | test | function/class | 0.8213 | 0.6650 | 0.6676 |
| logreg | expert | function/class | 0.4086 | 0.7607 | 0.2759 |
| mlp | test | function/class | 0.9149 | 0.8775 | 0.7737 |
| mlp | expert | function/class | 0.5961 | 0.8259 | 0.2143 |
| prior | test | function/class, learnable types | 0.5000 | 0.3239 | 0.4893 |
| prior | expert | function/class, learnable types | 0.5000 | 0.5070 | 0.6729 |
| type_prior | test | function/class, learnable types | 0.5563 | 0.3633 | 0.4893 |
| type_prior | expert | function/class, learnable types | 0.5262 | 0.5225 | 0.6729 |
| size_rule | test | function/class, learnable types | 0.8370 | 0.8212 | 0.7412 |
| size_rule | expert | function/class, learnable types | 0.9165 | 0.8905 | 0.2439 |
| logreg | test | function/class, learnable types | 0.8230 | 0.6646 | 0.6674 |
| logreg | expert | function/class, learnable types | 0.6877 | 0.7172 | 0.5357 |
| mlp | test | function/class, learnable types | 0.9174 | 0.8796 | 0.7749 |
| mlp | expert | function/class, learnable types | 0.7278 | 0.7605 | 0.3922 |

## 4. Training

| Epoch | Train loss | Val loss | Val AP | Val AUC | Val F1@0.5 | Val recall@0.5 |
|---|---|---|---|---|---|---|
| 1 | 1.2017 | 1.0543 | 0.3818 | 0.8635 | 0.4226 | 0.5034 |
| 5 | 0.7347 | 0.7411 | 0.5074 | 0.9157 | 0.3722 | 0.9088 |
| 10 | 0.6339 | 0.5711 | 0.6433 | 0.9468 | 0.5072 | 0.8830 |
| 15 | 0.5852 | 0.5664 | 0.6664 | 0.9517 | 0.5797 | 0.8372 |
| 20 | 0.5579 | 0.6555 | 0.6655 | 0.9495 | 0.6060 | 0.7825 |
| 25 | 0.5100 | 0.6213 | 0.7041 | 0.9544 | 0.6195 | 0.8144 |
| 30 | 0.5171 | 0.5711 | 0.7181 | 0.9560 | 0.6052 | 0.8412 |
| 35 | 0.4820 | 0.5414 | 0.7223 | 0.9578 | 0.5788 | 0.8751 |
| 40 | 0.4850 | 0.5444 | 0.7381 | 0.9590 | 0.6117 | 0.8396 |
| 45 | 0.4605 | 0.5705 | 0.7281 | 0.9572 | 0.5923 | 0.8493 |
| 50 | 0.4480 | 0.5246 | 0.7381 | 0.9579 | 0.5749 | 0.8756 |
| 55 | 0.4235 | 0.5441 | 0.7448 | 0.9595 | 0.5998 | 0.8613 |
| 60 | 0.4121 | 0.5798 | 0.7487 | 0.9593 | 0.6238 | 0.8375 |
| 65 | 0.3956 | 0.5608 | 0.7497 | 0.9596 | 0.6106 | 0.8537 |
| 70 | 0.3902 | 0.5328 | 0.7493 | 0.9596 | 0.5943 | 0.8745 |
| 75 | 0.3921 | 0.5738 | 0.7500 | 0.9598 | 0.6162 | 0.8550 |
| 79 | 0.3872 | 0.5558 | 0.7600 | 0.9600 | 0.6126 | 0.8620 |
| 80 | 0.3922 | 0.5506 | 0.7533 | 0.9598 | 0.6068 | 0.8638 |
| 85 | 0.3793 | 0.5935 | 0.7522 | 0.9592 | 0.6258 | 0.8371 |
| 90 | 0.3748 | 0.6380 | 0.7555 | 0.9580 | 0.6403 | 0.8223 |
| 95 | 0.3719 | 0.5932 | 0.7568 | 0.9587 | 0.6214 | 0.8464 |
| 99 | 0.3709 | 0.5892 | 0.7563 | 0.9592 | 0.6198 | 0.8506 |

Mean epoch time 22.7 s, total 37.5 min.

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

