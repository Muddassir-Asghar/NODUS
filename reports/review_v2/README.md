# Agents v2 human review (blinded)

This sheet was generated after the v2 test run had finished (852 of 852 jobs).
It is decision criterion 3 of `instructions/instructions_agents_v2.md`: M-v2's design-improvement
rating must not be lower than S-v2's.

* 35 cases (every test case that reached *improved* under at least one of the six conditions,
  seed 0), 70 items: for each case, the M-v2 patch and the S-v2 patch, shuffled, with no
  condition names.
* The key that unblinds the items is `data/eval/review_key_v2.json`. It is gitignored.
  **Do not open it before both raters have finished.**

## How to rate

1. Read `scoring_guide.md` again. It is the same guide that was used in both calibration rounds.
2. Open `review_sheet.html` in a browser. Each item shows the original code and one patched
   version as Version A and Version B, in a random order. The sheet does not say which is which;
   do not try to guess.
3. Copy `ratings_template.csv` to `ratings_rater1.csv` (Muddassir) or `ratings_rater2.csv`
   (Haider), and fill in every row:
   `a_readability, a_design, b_readability, b_design` (1-5) and `behaviour_same` (1-5).
4. Rate alone. Do not discuss items until both files are complete.

## Analysis

```bash
python src/evaluation/review_sheet.py --design v2 analyze reports/review_v2/ratings_rater1.csv reports/review_v2/ratings_rater2.csv
```

This writes the mean ratings per condition, the paired test and the weighted kappas. Add the
result to criterion 3 of the decision table. Criterion 1 (the primary test) already fails, so the
review cannot change the verdict; it measures whether the agents' patches read better.
