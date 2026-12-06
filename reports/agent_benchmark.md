# Agent ablation benchmark

Generated from `reports/agent_benchmark.json` by `src/evaluation/agent_report.py`. Model `nodus-coder` (vLLM 0.28.0), prompts `agents-v1` (hash 5c80134161df), cases sha256 414f0a309fd2, git a993cf146e. 576 runs over 76 cases; every condition has max_attempts = 3 and its x1 variant is read from attempt 1. SN draws N = 7 independent S1 samples. vLLM batching can make outputs slightly non-deterministic.

Primary outcome: **improved** (safe + no new smells + review approved, and a target smell resolved).

## All sets

| Condition | n | Improved | Verified | Safe | Improved on attempt 1 | Fully resolved | Introduced smells | Median tokens | Prefix-cache hit | Median s: LLM + sandbox (LLM / sandbox) |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 (attempt 1 of B3) | 76 | 18.4% | 35.5% | 35.5% | | | | 3476.0 | | |
| B3 | 76 | 30.3% | 68.4% | 68.4% | 18.4% | 25.0% | 21.1% | 7128.5 | 55.1% | 148.3 (136.9 / 5.2) |
| S1 (attempt 1 of S3) | 76 | 18.4% | 36.8% | 36.8% | | | | 4585.0 | | |
| S3 | 76 | 26.3% | 64.5% | 64.5% | 18.4% | 23.7% | 18.4% | 8709.0 | 71.4% | 176.4 (154.8 / 5.5) |
| A1 (attempt 1 of A3) | 76 | 17.1% | 47.4% | 47.4% | | | | 9222.5 | | |
| A3 | 76 | 31.6% | 72.4% | 72.4% | 17.1% | 26.3% | 19.7% | 12742.0 | 65.4% | 184.9 (162.5 / 7.2) |
| D1 (attempt 1 of D3) | 76 | 15.8% | 40.8% | 40.8% | | | | 17561.5 | | |
| D3 | 76 | 27.6% | 64.5% | 64.5% | 15.8% | 27.6% | 23.7% | 23173.0 | 70.5% | 241.6 (229.5 / 7.1) |
| F1 (attempt 1 of F3) | 76 | 14.5% | 32.9% | 38.2% | | | | 20168.0 | | |
| F3 | 76 | 28.9% | 55.3% | 63.2% | 14.5% | 27.6% | 25.0% | 29949.5 | 63.1% | 280.1 (236.6 / 6.3) |
| SN | 76 | 27.6% | 53.9% | 53.9% | 27.6% | 22.4% | 19.7% | 31868.5 | 35.1% | 762.1 (629.4 / 30.3) |

### Comparisons (paired on cases, improved outcome, seed 0; exact McNemar, Holm over 7)

| # | Question | Comparison | Improved (a / b) | a only / b only | Diff [95% CI] | p (Holm) | TOST ±5 | Detectable diff (80% power) | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | does the graph summary help | S3 vs B3 | 26.3% / 30.3% | 4 / 7 | -3.9 [-11.8, +3.9] | 0.549 (1) | no | 12 pts | difference not detected |
| 2 | does the plan help | A3 vs S3 | 31.6% / 26.3% | 8 / 4 | +5.3 [-3.9, +14.5] | 0.388 (1) | no | 13 pts | difference not detected |
| 3 | does the debate help | D3 vs A3 | 27.6% / 31.6% | 0 / 3 | -3.9 [-9.2, +0.0] | 0.25 (1) | no | 6 pts | difference not detected |
| 4 | does the patch review help | F3 vs D3 | 28.9% / 27.6% | 3 / 2 | +1.3 [-3.9, +6.6] | 1 (1) | no | 8 pts | difference not detected |
| 5 | does the repair loop help | S3 vs S1 | 26.3% / 18.4% | 6 / 0 | +7.9 [+2.6, +14.5] | 0.0312 (0.219) | no | 9 pts | difference not detected |
| 6 | does the full scope pipeline beat the current single agent | F3 vs S3 | 28.9% / 26.3% | 7 / 5 | +2.6 [-6.6, +11.8] | 0.774 (1) | no | 13 pts | difference not detected |
| 7 | do the agents beat the same compute spent on independent samples | F3 vs SN | 28.9% / 27.6% | 6 / 5 | +1.3 [-7.9, +10.5] | 1 (1) | no | 12 pts | difference not detected |

A non-significant result is reported as *not detected*, never as *no effect*; *equivalent* needs the TOST test within ±5 points.

## Decision rule for the `/refactor-smell` default (§5.6)

| Criterion | Holds | Detail |
|---|---|---|
| 1. F3 beats S3 after Holm correction | no | F3 0.289 vs S3 0.263, diff +0.026, Holm p = 1 |
| 2. F3's human design-improvement rating not lower than S3's | yes | F3 +0.05 vs S3 +0.08 design improvement, Wilcoxon p = 0.6724564228400705 (n = 33) |
| 3. Median latency of F3 at most 2.5x S3 | yes | ratio 1.59 (median LLM + sandbox time per run, measured with the run's concurrency; wall time is not used because a cached call returns at once) |

**Verdict: keep single as the default (agents stays available).** Comparison 7: not shown that the agents beat the same compute spent on independent samples.

### Attempts, behaviour, size, callers, agent steps and cost (all sets)

| Condition | Verified on attempt 1 | Mean attempts | Behaviour statuses | Median LOC after/before | Helpers added | External callers (resolved / breaks caught) | Debate rounds | Plan changed by critique | Approved in round 1 | Review rejects passing patch | Mean tokens by role | Median tokens by size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 | 35.5% | 2.01 | characterized_pass 45, not_checked 22, regression 2, tests_pass 7 | 1.1 | 0.71 | 24679 (16855 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 9661 | <60: 5028, 60-200: 7630.0, >200: 16841 |
| S3 | 36.8% | 2.05 | characterized_pass 42, not_checked 20, regression 7, tests_pass 7 | 1.1 | 0.93 | 24265 (16774 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 12688 | <60: 6924, 60-200: 9354.0, >200: 16872 |
| A3 | 47.4% | 1.86 | characterized_pass 48, not_checked 19, regression 2, tests_pass 7 | 1.1 | 0.79 | 25833 (16668 / 0) | 0.0 | 0.0% | 0.0% | - | architect 4551, programmer 13056 | <60: 8245, 60-200: 12227.5, >200: 34184 |
| D3 | 40.8% | 2.0 | characterized_pass 42, not_checked 22, regression 5, tests_pass 7 | 1.1 | 1.08 | 25882 (16557 / 0) | 1.3 | 31.6% | 61.8% | - | architect 7674, evaluator 6266, programmer 14263 | <60: 16648, 60-200: 21993.0, >200: 42404 |
| F3 | 32.9% | 2.18 | characterized_pass 42, not_checked 25, regression 3, tests_pass 6 | 1.1 | 0.84 | 29491 (19838 / 0) | 1.39 | 34.2% | 60.5% | 17.6% | architect 8361, evaluator 10532, programmer 15148 | <60: 21947, 60-200: 26465.0, >200: 50973 |
| SN | 53.9% | 1.0 | characterized_pass 34, not_checked 33, regression 2, tests_pass 7 | 1.0 | 0.86 | 19152 (12610 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 5464 | <60: 19853, 60-200: 31660.0, >200: 56702 |

## Set C

| Condition | n | Improved | Verified | Safe | Improved on attempt 1 | Fully resolved | Introduced smells | Median tokens | Prefix-cache hit | Median s: LLM + sandbox (LLM / sandbox) |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 (attempt 1 of B3) | 60 | 18.3% | 38.3% | 38.3% | | | | 3249.5 | | |
| B3 | 60 | 28.3% | 70.0% | 70.0% | 18.3% | 23.3% | 18.3% | 6295.5 | 56.6% | 140.2 (118.9 / 5.2) |
| S1 (attempt 1 of S3) | 60 | 15.0% | 38.3% | 38.3% | | | | 4283.5 | | |
| S3 | 60 | 23.3% | 68.3% | 68.3% | 15.0% | 21.7% | 18.3% | 7910.0 | 69.3% | 140.6 (118.5 / 5.3) |
| A1 (attempt 1 of A3) | 60 | 16.7% | 53.3% | 53.3% | | | | 8665.5 | | |
| A3 | 60 | 30.0% | 75.0% | 75.0% | 16.7% | 25.0% | 16.7% | 12227.5 | 67.6% | 163.3 (134.7 / 7.2) |
| D1 (attempt 1 of D3) | 60 | 15.0% | 46.7% | 46.7% | | | | 16098.0 | | |
| D3 | 60 | 25.0% | 66.7% | 66.7% | 15.0% | 26.7% | 21.7% | 20956.0 | 70.1% | 210.3 (201.3 / 7.1) |
| F1 (attempt 1 of F3) | 60 | 13.3% | 36.7% | 43.3% | | | | 18981.0 | | |
| F3 | 60 | 28.3% | 61.7% | 68.3% | 13.3% | 26.7% | 21.7% | 27539.5 | 62.3% | 235.5 (228.7 / 8.2) |
| SN | 60 | 23.3% | 55.0% | 55.0% | 23.3% | 21.7% | 18.3% | 29601.0 | 34.6% | 650.3 (493.3 / 22.6) |

| # | Question | Comparison | Improved (a / b) | a only / b only | Diff [95% CI] | p (Holm) | TOST ±5 | Detectable diff (80% power) | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | does the graph summary help | S3 vs B3 | 23.3% / 28.3% | 3 / 6 | -5.0 [-15.0, +5.0] | 0.508 (1) | no | 14 pts | difference not detected |
| 2 | does the plan help | A3 vs S3 | 30.0% / 23.3% | 7 / 3 | +6.7 [-3.3, +16.7] | 0.344 (1) | no | 15 pts | difference not detected |
| 3 | does the debate help | D3 vs A3 | 25.0% / 30.0% | 0 / 3 | -5.0 [-11.7, +0.0] | 0.25 (1) | no | 8 pts | difference not detected |
| 4 | does the patch review help | F3 vs D3 | 28.3% / 25.0% | 3 / 1 | +3.3 [-3.3, +10.0] | 0.625 (1) | no | 9 pts | difference not detected |
| 5 | does the repair loop help | S3 vs S1 | 23.3% / 15.0% | 5 / 0 | +8.3 [+1.7, +16.7] | 0.0625 (0.438) | no | 10 pts | difference not detected |
| 6 | does the full scope pipeline beat the current single agent | F3 vs S3 | 28.3% / 23.3% | 7 / 4 | +5.0 [-5.0, +15.0] | 0.549 (1) | no | 15 pts | difference not detected |
| 7 | do the agents beat the same compute spent on independent samples | F3 vs SN | 28.3% / 23.3% | 6 / 3 | +5.0 [-5.0, +15.0] | 0.508 (1) | no | 14 pts | difference not detected |

| Condition | Verified on attempt 1 | Mean attempts | Behaviour statuses | Median LOC after/before | Helpers added | External callers (resolved / breaks caught) | Debate rounds | Plan changed by critique | Approved in round 1 | Review rejects passing patch | Mean tokens by role | Median tokens by size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 | 38.3% | 1.97 | characterized_pass 42, not_checked 17, regression 1 | 1.1 | 0.75 | 22353 (15399 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 8081 | <60: 5028, 60-200: 7099, >200: 12707.0 |
| S3 | 38.3% | 1.98 | characterized_pass 41, not_checked 16, regression 3 | 1.1 | 0.72 | 21943 (15320 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 10988 | <60: 6924, 60-200: 8566, >200: 15065.0 |
| A3 | 53.3% | 1.77 | characterized_pass 45, not_checked 14, regression 1 | 1.1 | 0.73 | 23507 (15212 / 0) | 0.0 | 0.0% | 0.0% | - | architect 4096, programmer 10295 | <60: 8636, 60-200: 10524, >200: 20884.5 |
| D3 | 46.7% | 1.9 | characterized_pass 40, not_checked 17, regression 3 | 1.1 | 1.15 | 23556 (15101 / 0) | 1.25 | 26.7% | 65.0% | - | architect 6374, evaluator 5357, programmer 11734 | <60: 16648, 60-200: 19924, >200: 35110.0 |
| F3 | 36.7% | 2.08 | characterized_pass 41, not_checked 18, regression 1 | 1.1 | 0.85 | 27169 (18384 / 0) | 1.35 | 28.3% | 65.0% | 15.9% | architect 6886, evaluator 9651, programmer 12207 | <60: 21947, 60-200: 23905, >200: 38572.0 |
| SN | 55.0% | 1.0 | characterized_pass 33, not_checked 27 | 1.0 | 0.58 | 16894 (11185 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 4832 | <60: 18481, 60-200: 30262, >200: 52064.0 |

## Set E

| Condition | n | Improved | Verified | Safe | Improved on attempt 1 | Fully resolved | Introduced smells | Median tokens | Prefix-cache hit | Median s: LLM + sandbox (LLM / sandbox) |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 (attempt 1 of B3) | 4 | 0.0% | 25.0% | 25.0% | | | | 3476.0 | | |
| B3 | 4 | 0.0% | 75.0% | 75.0% | 0.0% | 0.0% | 25.0% | 8430.0 | 32.4% | 219.7 (218.7 / 0.7) |
| S1 (attempt 1 of S3) | 4 | 0.0% | 0.0% | 0.0% | | | | 4824.5 | | |
| S3 | 4 | 0.0% | 25.0% | 25.0% | 0.0% | 0.0% | 0.0% | 17520.0 | 65.7% | 327.1 (326.0 / 1.0) |
| A1 (attempt 1 of A3) | 4 | 0.0% | 0.0% | 0.0% | | | | 9303.0 | | |
| A3 | 4 | 0.0% | 75.0% | 75.0% | 0.0% | 0.0% | 25.0% | 17219.0 | 54.5% | 285.3 (283.3 / 1.4) |
| D1 (attempt 1 of D3) | 4 | 0.0% | 0.0% | 0.0% | | | | 28388.5 | | |
| D3 | 4 | 0.0% | 50.0% | 50.0% | 0.0% | 0.0% | 25.0% | 40514.0 | 72.0% | 488.3 (487.7 / 1.4) |
| F1 (attempt 1 of F3) | 4 | 0.0% | 0.0% | 0.0% | | | | 28061.0 | | |
| F3 | 4 | 0.0% | 0.0% | 25.0% | 0.0% | 0.0% | 25.0% | 42714.0 | 60.4% | 496.3 (495.7 / 0.7) |
| SN | 4 | 0.0% | 25.0% | 25.0% | 0.0% | 0.0% | 25.0% | 33429.5 | 35.8% | 847.4 (847.4 / 9.8) |

| # | Question | Comparison | Improved (a / b) | a only / b only | Diff [95% CI] | p (Holm) | TOST ±5 | Detectable diff (80% power) | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | does the graph summary help | S3 vs B3 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 2 | does the plan help | A3 vs S3 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 3 | does the debate help | D3 vs A3 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 4 | does the patch review help | F3 vs D3 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 5 | does the repair loop help | S3 vs S1 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 6 | does the full scope pipeline beat the current single agent | F3 vs S3 | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 7 | do the agents beat the same compute spent on independent samples | F3 vs SN | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |

| Condition | Verified on attempt 1 | Mean attempts | Behaviour statuses | Median LOC after/before | Helpers added | External callers (resolved / breaks caught) | Debate rounds | Plan changed by critique | Approved in round 1 | Review rejects passing patch | Mean tokens by role | Median tokens by size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 | 25.0% | 2.0 | characterized_pass 3, not_checked 1 | 1.1 | 0.5 | 68 (18 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 8490 | 60-200: 8430.0 |
| S3 | 0.0% | 3.0 | characterized_pass 1, not_checked 1, regression 2 | 1.1 | 0.75 | 64 (16 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 17504 | 60-200: 17520.0 |
| A3 | 0.0% | 2.25 | characterized_pass 3, not_checked 1 | 1.2 | 1.25 | 68 (18 / 0) | 0.0 | 0.0% | 0.0% | - | architect 3909, programmer 14178 | 60-200: 17219.0 |
| D3 | 0.0% | 2.75 | characterized_pass 2, not_checked 1, regression 1 | 1.2 | 1.75 | 68 (18 / 0) | 2.0 | 100.0% | 0.0% | - | architect 13681, evaluator 8696, programmer 17644 | 60-200: 40514.0 |
| F3 | 0.0% | 3.0 | characterized_pass 1, not_checked 2, regression 1 | 1.2 | 1.75 | 64 (16 / 0) | 2.0 | 100.0% | 0.0% | 100.0% | architect 13741, evaluator 9704, programmer 18888 | 60-200: 42714.0 |
| SN | 25.0% | 1.0 | characterized_pass 1, not_checked 2, regression 1 | 1.1 | 0.75 | 64 (16 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 4712 | 60-200: 33429.5 |

## Set R

| Condition | n | Improved | Verified | Safe | Improved on attempt 1 | Fully resolved | Introduced smells | Median tokens | Prefix-cache hit | Median s: LLM + sandbox (LLM / sandbox) |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 (attempt 1 of B3) | 12 | 25.0% | 25.0% | 25.0% | | | | 6167.5 | | |
| B3 | 12 | 50.0% | 58.3% | 58.3% | 25.0% | 41.7% | 33.3% | 16639.5 | 55.2% | 388.0 (326.7 / 100.7) |
| S1 (attempt 1 of S3) | 12 | 41.7% | 41.7% | 41.7% | | | | 8758.5 | | |
| S3 | 12 | 50.0% | 58.3% | 58.3% | 41.7% | 41.7% | 25.0% | 16296.0 | 79.0% | 336.0 (235.0 / 100.9) |
| A1 (attempt 1 of A3) | 12 | 25.0% | 33.3% | 33.3% | | | | 16178.0 | | |
| A3 | 12 | 50.0% | 58.3% | 58.3% | 25.0% | 41.7% | 33.3% | 37587.0 | 62.6% | 486.8 (447.9 / 100.0) |
| D1 (attempt 1 of D3) | 12 | 25.0% | 25.0% | 25.0% | | | | 24486.5 | | |
| D3 | 12 | 50.0% | 58.3% | 58.3% | 25.0% | 41.7% | 33.3% | 45468.0 | 70.9% | 532.7 (442.1 / 100.8) |
| F1 (attempt 1 of F3) | 12 | 25.0% | 25.0% | 25.0% | | | | 24770.5 | | |
| F3 | 12 | 41.7% | 41.7% | 50.0% | 25.0% | 41.7% | 41.7% | 46688.5 | 65.8% | 488.3 (488.3 / 100.9) |
| SN | 12 | 58.3% | 58.3% | 58.3% | 58.3% | 33.3% | 25.0% | 61850.5 | 36.2% | 1322.8 (1302.4 / 445.1) |

| # | Question | Comparison | Improved (a / b) | a only / b only | Diff [95% CI] | p (Holm) | TOST ±5 | Detectable diff (80% power) | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | does the graph summary help | S3 vs B3 | 50.0% / 50.0% | 1 / 1 | +0.0 [-25.0, +25.0] | 1 (1) | no | 33 pts | difference not detected |
| 2 | does the plan help | A3 vs S3 | 50.0% / 50.0% | 1 / 1 | +0.0 [-25.0, +25.0] | 1 (1) | no | 33 pts | difference not detected |
| 3 | does the debate help | D3 vs A3 | 50.0% / 50.0% | 0 / 0 | +0.0 [+0.0, +0.0] | 1 (1) | no | - | difference not detected |
| 4 | does the patch review help | F3 vs D3 | 41.7% / 50.0% | 0 / 1 | -8.3 [-25.0, +0.0] | 1 (1) | no | 23 pts | difference not detected |
| 5 | does the repair loop help | S3 vs S1 | 50.0% / 41.7% | 1 / 0 | +8.3 [+0.0, +25.0] | 1 (1) | no | 23 pts | difference not detected |
| 6 | does the full scope pipeline beat the current single agent | F3 vs S3 | 41.7% / 50.0% | 0 / 1 | -8.3 [-25.0, +0.0] | 1 (1) | no | 23 pts | difference not detected |
| 7 | do the agents beat the same compute spent on independent samples | F3 vs SN | 41.7% / 58.3% | 0 / 2 | -16.7 [-41.7, +0.0] | 0.5 (1) | no | 33 pts | difference not detected |

| Condition | Verified on attempt 1 | Mean attempts | Behaviour statuses | Median LOC after/before | Helpers added | External callers (resolved / breaks caught) | Debate rounds | Plan changed by critique | Approved in round 1 | Review rejects passing patch | Mean tokens by role | Median tokens by size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 | 25.0% | 2.25 | not_checked 4, regression 1, tests_pass 7 | 1.1 | 0.58 | 2258 (1438 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 17948 | <60: 5584.0, 60-200: 11988, >200: 26891 |
| S3 | 41.7% | 2.08 | not_checked 3, regression 2, tests_pass 7 | 1.1 | 2.08 | 2258 (1438 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 19580 | <60: 6654.0, 60-200: 15720, >200: 29590 |
| A3 | 33.3% | 2.17 | not_checked 4, regression 1, tests_pass 7 | 1.1 | 0.92 | 2258 (1438 / 0) | 0.0 | 0.0% | 0.0% | - | architect 7042, programmer 26486 | <60: 7303.0, 60-200: 12048, >200: 44309 |
| D3 | 25.0% | 2.25 | not_checked 4, regression 1, tests_pass 7 | 1.1 | 0.5 | 2258 (1438 / 0) | 1.33 | 33.3% | 66.7% | - | architect 12174, evaluator 10002, programmer 25783 | <60: 22188.0, 60-200: 17406, >200: 64122 |
| F3 | 25.0% | 2.42 | not_checked 5, regression 1, tests_pass 6 | 1.1 | 0.5 | 2258 (1438 / 0) | 1.42 | 41.7% | 58.3% | 16.7% | architect 13944, evaluator 15215, programmer 28601 | <60: 24272.5, 60-200: 24102, >200: 80503 |
| SN | 58.3% | 1.0 | not_checked 4, regression 1, tests_pass 7 | 1.1 | 2.25 | 2194 (1409 / 0) | 0.0 | 0.0% | 0.0% | - | programmer 8873 | <60: 22836.0, 60-200: 31606, >200: 85100 |

## Run-to-run variation (seeds 0, 1, 2)

| Condition | Cases | Improved outcome flipped |
|---|---|---|
| S3 | 30 | 5 (16.7%) |
| F3 | 30 | 5 (16.7%) |

