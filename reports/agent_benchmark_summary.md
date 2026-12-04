# Iteration 2 agent benchmark: what was done, why, and what it showed

Run 2026-12-03 to 2026-12-04. Model: Qwen3.8-27B-FP8 on vLLM 0.28.0, on a RunPod A40.
Every number below comes from [`agent_benchmark.md`](agent_benchmark.md), which is generated from
the run records only. Commands and every deviation from the spec are in `README_RUN.md` §10.

---

## 1. Why this benchmark exists

Iteration 2 built three things:
- a **multi-agent refactoring pipeline**: an Architect plans, an Evaluator critiques the plan and
  reviews the patch, and a Programmer writes the code;
- a **graph summary** of the repository for the prompts;
- a **verification pipeline**: a Docker sandbox, generated characterization tests and a check of
  callers in other files.

Building them proves nothing about whether they help. The benchmark answers that with a
controlled experiment. Every setup gets the same model, the same targets, the same task text, the
same tests and up to 3 attempts, and only one ingredient changes between neighbouring setups.

It also decides one product question. `/refactor-smell` switches its default from the single
agent to the agent pipeline **only if** all three of these hold (spec §5.6):
1. the full pipeline beats the single agent significantly;
2. the human raters don't rate its designs lower;
3. it is at most 2.5 times slower.

## 2. What was measured

### Cases

A case is one smelly function or class from a real project, fixed before any setup runs.

| Set | Source | How behaviour is checked | Cases |
|---|---|---|---|
| R | `requests` | its own test suite, in Docker | 12 |
| C | `django`, `BeautifulSoup4` | characterization tests generated from the original, frozen, run in Docker | 60 |
| E | the expert dataset (smells labelled by humans) | characterization tests | 4 |
| | | **total** | **76** |

### Setups

| ID | What the model gets |
|---|---|
| B3 | the code only (no graph summary) |
| S3 | the code plus the graph summary: the current single agent |
| A3 | S3 plus an Architect plan |
| D3 | A3 plus a debate (the Evaluator critiques the plan, then the Architect revises it; at most 2 rounds) |
| F3 | D3 plus an LLM review of the finished patch: **the full agent pipeline** |
| SN | the single agent sampled 7 independent times, with the first success kept. 7 tries spend about the same tokens as F3, so this is the equal-compute control. |

The "3" means up to 3 attempts, with a repair prompt after each failure. The first attempt of
each run is also reported on its own as B1, S1, A1, D1 or F1.

### Outcome

A patch is **improved** only if all of these hold:
- it is valid Python;
- it keeps the public interface and every caller in other files;
- it passes the behaviour check;
- it adds no new smells;
- the patch review approved it (F3 only);
- it removes at least one target smell.

*Improved* is the primary outcome. *Verified* is the same without the last condition.

### Statistics (fixed before the run)

- **Pairing:** every comparison is paired on the same cases.
- **Test:** exact McNemar, with a Holm correction over the 7 questions.
- **Confidence intervals:** bootstrap, 95%.
- **"No difference" claims:** need a TOST equivalence test within ±5 points. A non-significant
  result is reported as "not detected", never as "no effect".

## 3. What was expected

| | Planned (spec) | Actual |
|---|---|---|
| Cases | about 108 (R 18, C 60, E 30) | 76 (R 12, C 60, E 4); see §4 |
| Detectable difference | 12–15 points with about 108 cases | about 12–15 points (reported per comparison) |
| Pod time | 7–9 h | about 18 h, including building the cases |
| Hypotheses | the graph summary helps (S3 > B3); the agents help (F3 > S3); and they help beyond extra compute (F3 > SN) | see §5 |

The spec set no expected effect sizes. The statistics were designed so that a real advantage of
12–15 points or more would most likely be detected.

## 4. What was done, in order

1. **Checked the behaviour oracle for set R.** The 5 `requests` test files from Iteration 1
   missed 9 of 18 deliberately broken variants: half the targets were never executed. Set R
   therefore uses requests' whole offline test suite, which catches 18 of 18 and passes all 18
   unchanged rewrites (`oracle_strength.md`).
2. **Smoke run:** 2 cases under S3 and F3, to check the plans, critiques, reviews, prefix caching
   and sandbox end to end.
3. **Built the cases.** 12 of the 18 `requests` targets have a target smell. The django test
   split and BeautifulSoup4 gave only 17 eligible set-C cases out of 283 candidates, and the
   expert split has only 7 Python classes, so only 4 set-E cases.
4. **Topped set C up to 60** from django's training and validation files, keeping the existing
   33 cases unchanged. This is acceptable because the benchmark doesn't evaluate the GNN: the
   targets are fixed per case.
5. **Ran phase 1:** all 76 cases under B3, S3, A3, D3 and F3, seed 0.
6. **Ran phase 2:** SN, with N = 7 (the smallest N whose token cost reaches F3's median).
7. **Ran phase 3:** S3 and F3 again with seeds 1 and 2 on 30 random cases, to measure
   run-to-run variation.
8. **Generated the report** and the blinded human review sheet.

### Problems found and fixed during the run

| Problem | Fix |
|---|---|
| The equivalence test reported "equivalent" for a handful of identical outcomes. | The standard error collapsed to 0; replaced with the Bonett–Price adjusted test. Now 8 identical cases don't prove equivalence, while about 100 do. |
| Latency was distorted by cached answers: a setup that reused another's identical call looked fast. | The §5.6 latency criterion uses model plus sandbox time per run, which the cache doesn't shorten. |
| The characterizer's answers for large classes were cut off at 3,000 tokens (all 13 failures). | The limit was raised to 6,000 tokens for the set-C extension. |
| A flaky suite under load could count a correct patch as a regression. | A failing patched run is re-run once before it counts. |
| The report lacked most secondary metrics and didn't evaluate the decision rule. | Both added. |
| The case file had to grow while results already existed. | Each result is now tied to the hash of its own case, so unchanged cases keep their results. |

## 5. Results

### Main table (all 76 cases, seed 0)

| Setup | Improved | Verified | Improved on attempt 1 | Introduced smells | Median tokens per case | Prompt-cache hit | Median model + sandbox time |
|---|---|---|---|---|---|---|---|
| B3 (no graph) | 30.3% | 68.4% | 18.4% | 21.1% | 7,129 | 55% | 148 s |
| S3 (single agent) | 26.3% | 64.5% | 18.4% | 18.4% | 8,709 | 71% | 176 s |
| A3 (+ plan) | 31.6% | 72.4% | 17.1% | 19.7% | 12,742 | 65% | 185 s |
| D3 (+ debate) | 27.6% | 64.5% | 15.8% | 23.7% | 23,173 | 71% | 242 s |
| F3 (full pipeline) | 28.9% | 55.3% | 14.5% | 25.0% | 29,950 | 63% | 280 s |
| SN (7 single-agent tries) | 27.6% | 53.9% | 27.6% | 19.7% | 31,869 | 35% | 762 s |

### The seven questions (paired, improved outcome, Holm over 7)

| # | Question | Comparison | Difference [95% CI] | Holm p | Result |
|---|---|---|---|---|---|
| 1 | Does the graph summary help? | S3 vs B3 | −3.9 [−11.8, +3.9] | 1 | not detected |
| 2 | Does the plan help? | A3 vs S3 | +5.3 [−3.9, +14.5] | 1 | not detected |
| 3 | Does the debate help? | D3 vs A3 | −3.9 [−9.2, 0.0] | 1 | not detected |
| 4 | Does the patch review help? | F3 vs D3 | +1.3 [−3.9, +6.6] | 1 | not detected |
| 5 | Does the repair loop help? | S3 vs S1 | +7.9 [+2.6, +14.5] | 0.22 (raw 0.03) | not detected |
| 6 | Does the full pipeline beat the single agent? | F3 vs S3 | +2.6 [−6.6, +11.8] | 1 | not detected |
| 7 | Do the agents beat equal compute? | F3 vs SN | +1.3 [−7.9, +10.5] | 1 | not detected |

No comparison passes the ±5-point equivalence test either. So "no difference" can't be claimed;
only "no difference of about 12–15 points or more was detected".

### By set

| Set | B3 | S3 | A3 | D3 | F3 | SN |
|---|---|---|---|---|---|---|
| R (12, project tests) | 50.0% | 50.0% | 50.0% | 50.0% | 41.7% | 58.3% |
| C (60, characterization) | 28.3% | 23.3% | 30.0% | 25.0% | 28.3% | 23.3% |
| E (4, expert) | 0% | 0% | 0% | 0% | 0% | 0% |

Set E is too small to inform anything: no setup improved any of its 4 cases.

### Other findings

- **Agent steps.**
  - The plan helps first attempts: A3 is verified on attempt 1 in 47.4% of cases, against 36.8%
    for S3. It doesn't raise the final improved rate.
  - The debate changed the plan in 32–34% of cases, and approved it in round 1 in about 61%.
- **The patch review is strict.** It rejected 17.6% of patches that passed every automatic check.
  That's why F3's verified rate (55.3%) is lower than D3's (64.5%), while its improved rate is
  about the same.
- **Commonest failure:** the model removes the target smell by extracting a helper that itself
  has a new smell, usually Long Parameter List or Feature Envy. Broken behaviour is rare: about
  3–9% of chosen patches are regressions, and every regression was caught by the sandbox.
- **Cost.**
  - The full pipeline uses about 3.4 times S3's tokens and takes 1.59 times as long.
  - SN spends about the same tokens as F3 for a similar result.
  - Prefix caching serves 55–71% of prompt tokens from the cache for the agent setups.
- **Run-to-run variation.** Across seeds 0, 1 and 2 on 30 cases, the improved outcome flips on 5
  of 30 cases (16.7%) for both S3 and F3. Differences of a few points between setups are within
  this noise.

## 6. The decision (spec §5.6)

| Criterion | Holds? | Evidence |
|---|---|---|
| 1. F3 significantly beats S3 | **no** | +2.6 points, Holm p = 1 |
| 2. F3's designs are not rated lower by humans | pending | the human review is not done yet |
| 3. F3 is at most 2.5 times slower than S3 | yes | 1.59 times |

**Verdict: `/refactor-smell` keeps the single agent as its default.** The agent pipeline stays
available (`pipeline=agents`, `POST /agents/refactor`). Criterion 2 can't change the verdict,
because criterion 1 already fails.

## 7. What the thesis can and can't claim

**Can claim:**
- A working, measured verification pipeline: a Docker sandbox, characterization tests for code
  without tests, the check of callers in other files, and a repair loop. The repair loop gives
  the largest gain, +7.9 points, though not significant after correction.
- Measured costs of each agent step, and prefix-cache savings.
- An honest negative result. On this model and these 76 cases, neither the graph summary nor the
  agents raised the refactoring success rate by a detectable amount, and the full pipeline did
  not beat the same compute spent on independent tries.

**Can't claim:**
- that the agents or the graph context *help* refactoring;
- that they make *no* difference (the equivalence test was not passed);
- anything about effects smaller than about 12–15 points.

## 8. Limitations

- **Fewer cases than planned:** 76 instead of about 108. Set E has only 4 cases, and 43 of set C's
  60 come from django files the GNN was trained on.
- **Not all cases are equal.** In set R, behaviour is checked by real project tests. In sets C
  and E, it's checked by characterization tests, which only cover the cases the generator chose.
- **One model and one seed** for the main comparisons. Run-to-run variation (16.7% of cases flip)
  is about as large as the differences between setups.
- **Latency was measured under concurrency:** 4 to 12 jobs at once. It compares setups with each
  other, not with a single interactive request.
- **The smell rules can be gamed** by mechanical splitting. That is what the human review is for.

## 9. What's left

1. **Human review.** Both team members rate [`review/review_sheet.html`](review/review_sheet.html)
   independently, each in their own copy of `review/ratings_template.csv`. The sheet has 99
   blinded items: B3, S3 and F3 on the 33 cases where some setup succeeded. Then run:

   ```bash
   venv/bin/python src/evaluation/review_sheet.py analyze reports/review/ratings_rater1.csv reports/review/ratings_rater2.csv
   venv/bin/python src/evaluation/agent_benchmark.py --report-only
   ```

2. **The next experiment.** The data suggests a smell-aware repair step: when a patch introduces
   a smell in a new helper, send that back to the model with the helper's signature. That
   targets the commonest failure directly, which a heterogeneous-model debate wouldn't.
