"""
Nodus - statistics of the agent ablation (src/evaluation/agent_stats.py).

Fixed before the run (instructions_iteration_2.md §5.5). Every comparison is paired on cases and
works on binary outcomes (improved or not):

  mcnemar_exact      exact two-sided McNemar test (binomial test on the discordant pairs)
  holm               Holm step-down correction over a family of p-values
  tost_paired        equivalence of two paired proportions within ±margin (two one-sided z-tests
                     on the paired difference; "no difference" may only be claimed when it passes)
  bootstrap_diff_ci  95% paired bootstrap CI of the difference in proportions (10,000 resamples,
                     fixed seed)
  mde                the smallest difference a comparison of this size can detect with 80% power
  wilcoxon / weighted_kappa   for the human review (review_sheet.py)
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from scipy import stats as _st

ALPHA = 0.05
TOST_MARGIN = 0.05
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261203


def _pairs(a: Sequence[bool], b: Sequence[bool]) -> Tuple[int, int, int, int]:
    """(both, a only, b only, neither)."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    return n11, n10, n01, len(a) - n11 - n10 - n01


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided McNemar p-value; 1.0 when there are no discordant pairs."""
    _, n10, n01, _ = _pairs(a, b)
    n = n10 + n01
    if n == 0:
        return 1.0
    return float(min(1.0, _st.binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue))


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    out: Dict[str, float] = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def tost_paired(a: Sequence[bool], b: Sequence[bool], margin: float = TOST_MARGIN) -> Dict[str, float]:
    """Two one-sided tests that the paired difference p_a - p_b lies within (-margin, +margin).

    Bonett-Price adjusted Wald statistic: 0.5 is added to each cell of the paired 2x2 table (n + 2
    pairs), so the standard error never collapses to 0. Without the adjustment, a handful of cases
    with no discordant pair would "prove" equivalence; with it, 8 such cases do not, ~100 do."""
    n = len(a)
    if n == 0:
        return {"diff": 0.0, "p_lower": 1.0, "p_upper": 1.0, "p": 1.0, "equivalent": False}
    _, n10, n01, _ = _pairs(a, b)
    a10, a01, m = n10 + 0.5, n01 + 0.5, n + 2
    d = (a10 - a01) / m
    se = math.sqrt(max((a10 + a01 - (a10 - a01) ** 2 / m) / m ** 2, 0.0))
    p_lower = 1.0 - _st.norm.cdf((d + margin) / se)       # H0: d <= -margin
    p_upper = _st.norm.cdf((d - margin) / se)             # H0: d >= +margin
    p = float(max(p_lower, p_upper))
    return {"diff": d, "p_lower": float(p_lower), "p_upper": float(p_upper), "p": p, "equivalent": p < ALPHA}


def bootstrap_diff_ci(a: Sequence[bool], b: Sequence[bool], *, n_boot: int = BOOTSTRAP_N,
                      seed: int = BOOTSTRAP_SEED, level: float = 0.95) -> Tuple[float, float, float]:
    """(difference, low, high): percentile CI of mean(a) - mean(b), resampling cases."""
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = [int(bool(x)) - int(bool(y)) for x, y in zip(a, b)]
    point = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(math.floor((1 - level) / 2 * n_boot))]
    hi = boots[min(n_boot - 1, int(math.ceil((1 + level) / 2 * n_boot)) - 1)]
    return point, lo, hi


def mde(n: int, discordant_rate: float, *, alpha: float = ALPHA, power: float = 0.8) -> Optional[float]:
    """Approximate minimal detectable paired difference (normal approximation of McNemar)."""
    if n <= 0 or discordant_rate <= 0:
        return None
    z = _st.norm.ppf(1 - alpha / 2) + _st.norm.ppf(power)
    return float(z * math.sqrt(discordant_rate / n))


@dataclass
class Comparison:
    id: int
    question: str
    a: str
    b: str
    n: int
    rate_a: float
    rate_b: float
    both: int
    a_only: int
    b_only: int
    neither: int
    diff: float
    ci_low: float
    ci_high: float
    p: float
    p_holm: float = 1.0
    significant: bool = False
    tost_p: float = 1.0
    equivalent: bool = False
    mde: Optional[float] = None
    verdict: str = ""

    def as_dict(self) -> Dict:
        return asdict(self)


def compare(cid: int, question: str, name_a: str, a: Sequence[bool], name_b: str, b: Sequence[bool]) -> Comparison:
    n = len(a)
    n11, n10, n01, n00 = _pairs(a, b)
    d, lo, hi = bootstrap_diff_ci(a, b)
    t = tost_paired(a, b)
    return Comparison(id=cid, question=question, a=name_a, b=name_b, n=n,
                      rate_a=sum(map(bool, a)) / n if n else 0.0, rate_b=sum(map(bool, b)) / n if n else 0.0,
                      both=n11, a_only=n10, b_only=n01, neither=n00, diff=d, ci_low=lo, ci_high=hi,
                      p=mcnemar_exact(a, b), tost_p=t["p"], equivalent=t["equivalent"],
                      mde=mde(n, (n10 + n01) / n if n else 0.0, alpha=ALPHA))


def finalize(comps: List[Comparison]) -> List[Comparison]:
    """Holm over the family, then the wording each result allows (§5.5)."""
    adj = holm({str(c.id): c.p for c in comps})
    for c in comps:
        c.p_holm = adj[str(c.id)]
        c.significant = c.p_holm < ALPHA
        if c.significant:
            c.verdict = f"{c.a if c.diff > 0 else c.b} better"
        elif c.equivalent:
            c.verdict = f"equivalent within ±{TOST_MARGIN * 100:.0f} points"
        else:
            c.verdict = "difference not detected"
    return comps


# ------------------------------------------------------------------------------------------
# human review
# ------------------------------------------------------------------------------------------
def wilcoxon(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Two-sided Wilcoxon signed-rank p-value on paired ratings (None if every pair ties)."""
    d = [a - b for a, b in zip(x, y)]
    if not any(d):
        return None
    return float(_st.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def weighted_kappa(r1: Sequence[int], r2: Sequence[int], categories: Sequence[int] = (1, 2, 3, 4, 5),
                   weights: str = "quadratic") -> Optional[float]:
    """Weighted Cohen's kappa between two raters (quadratic weights by default)."""
    if len(r1) != len(r2) or not r1:
        return None
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(r1, r2):
        obs[idx[a]][idx[b]] += 1
    n = float(len(r1))
    row = [sum(obs[i]) / n for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]

    def w(i, j):
        return ((i - j) / (k - 1)) ** 2 if weights == "quadratic" else abs(i - j) / (k - 1)
    po = sum(w(i, j) * obs[i][j] / n for i in range(k) for j in range(k))
    pe = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    if pe == 0:
        return 1.0
    return 1.0 - po / pe
