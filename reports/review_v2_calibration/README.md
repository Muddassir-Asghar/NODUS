# Calibration before the v2 human review

In the Iteration 2 review the two raters often gave different scores to the same code. Agreement
was close to chance on design and on behaviour. This calibration fixes the meaning of each score
before the v2 review. It uses dev cases only, never test cases. None of these items was in the
Iteration 2 review.

The ratings from these two rounds are practice. They are never used as results.

## What to rate

| Round | Sheet | Items |
|---|---|---|
| 1 | `round1/review_sheet.html` | 8 (4 cases × 2 versions) |
| 2 | `round2/review_sheet.html` | 6 (3 cases × 2 versions); these are larger pieces of code, over 200 lines |

Each item shows an original piece of code and a refactored version, as Version A and Version B in
random order. The sheet does not say which is which.

## Steps

1. **Read the scoring guide first.** It is at the top of each sheet and in `round1/scoring_guide.md`.
   Every score from 1 to 5 has a written meaning.
2. **Round 1, alone.** Each rater copies `round1/ratings_template.csv` to a file with their own
   name, for example `round1/muddassir.csv`, and fills it in. Do not talk about the items until both
   files are done. It takes about 20–30 minutes.
3. **Compare.**

   ```bash
   venv/bin/python src/evaluation/review_sheet.py --design v2-cal1 compare reports/review_v2_calibration/round1/muddassir.csv reports/review_v2_calibration/round1/haider.csv
   ```

   This writes `round1/compare.md`. It lists:
   - agreement per field;
   - how each rater used the 1–5 scale;
   - every item where the two of you differ by 2 or more.

   It does not reveal which version is the original.
4. **Discuss together.** For each listed item:
   - each of you says which anchor of the guide you chose and why;
   - agree which anchor fits;
   - if you discover a rule the guide is missing, write it under "Agreed rules" below.

   Do not change the ratings in the files.
5. **Round 2, alone.** Same as step 2, with `round2/`. Then compare with `--design v2-cal2`.
   - If the items to discuss are few, calibration is done.
   - If they are still many, discuss them as in step 4 before the v2 review.
6. **The v2 review.** After GPU session 2, rate `reports/review_v2/review_sheet.html` alone. Do not
   discuss it with each other until both files are finished.

## Outcome (2026-12-05)

Both raters rated both rounds alone. The rating files are `data/human/{muddassir,haider}_r{1,2}.csv`;
the comparisons are in `round1/compare.md` and `round2/compare.md`.

| Field | Iteration 2 review, kappa (99 items) | Round 1 (8 items) | Round 2 (6 items) |
|---|---|---|---|
| Design (A / B) | 0.11 / 0.13 | 0.76 / 0.81 | −0.15 / 0.20 |
| Readability (A / B) | 0.26 / 0.35 | 0.74 / 0.50 | 0.54 / 0.00 |
| Behaviour obviously the same | −0.02 | 0.90 | 0.96 |
| Items differing by 2 or more | — | none | none |

- No item differs by 2 or more in either round. Under step 5, calibration is done and the v2
  review can go ahead.
- Round 2's low design and readability kappas reflect the few items, not disagreement.
  - Almost all scores there were 2 or 3.
  - With so little spread, one point of difference moves kappa a lot.
  - The mean differences are 0.33–0.83, and no item differs by 2.
- Behaviour, where the raters disagreed most in Iteration 2, now agrees almost fully.
- One difference in scale use remains. In round 1, one rater gave 5 for readability more often (3
  and 1 items) than the other (2 and 0). The guide's anchor for 5 is "understood it on the first
  read; nothing to improve".

## Agreed rules

(Add here any rule the two of you agree on in step 4, with the date. These rules apply to the v2
review.)

-
