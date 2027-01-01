"""Pointwise 95% intervals from independent Hamming transmission counts."""

from dataclasses import dataclass
from math import expm1, log, sqrt
from statistics import NormalDist

import numpy as np

from hqec.analysis.hamming_monte_carlo import MASKS, mask_outcomes
from hqec.classical.hamming import CODEWORD_LENGTH, MESSAGE_LENGTH

CONFIDENCE = 0.95
ALPHA = 1 - CONFIDENCE
Z = NormalDist().inv_cdf(1 - ALPHA / 2)

# Each transmission contributes an integer count divided by this denominator.
BIT_DENOMINATORS = {
    "data_ber": MESSAGE_LENGTH,
    "residual_ber": CODEWORD_LENGTH,
    "uncoded_ber": MESSAGE_LENGTH,
}
PAIRS = {"failure": "uncoded_message_failure", "data_ber": "uncoded_ber"}


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    method: str
    event_count: int | None = None
    zero_event_upper_95: float | None = None


def _wilson(k: int, n: int) -> Interval:
    """Two-sided Wilson score limits and a separate one-sided zero-event bound."""
    proportion = k / n
    center = k + Z**2 / 2
    radius = Z * sqrt(k * (1 - proportion) + Z**2 / 4)
    denominator = n + Z**2
    return Interval(
        proportion,
        0.0 if k == 0 else (center - radius) / denominator,
        1.0 if k == n else (center + radius) / denominator,
        "wilson",
        k,
        -expm1(log(ALPHA) / n) if k == 0 else None,
    )


def _bounded(counts, n, values, denominator):
    """Two-sided empirical Bernstein interval for a bounded block mean.

    The support uses all possible masks, including ones with zero observations.
    Integer first and second moments avoid order-dependent floating point sums.
    """
    units = [round(float(x) * denominator) for x in values]
    first = sum(c * u for c, u in zip(counts, units, strict=True))
    second = sum(c * u * u for c, u in zip(counts, units, strict=True))
    mean = first / (n * denominator)
    variance = (n * second - first**2) / (n * (n - 1) * denominator**2)
    a, b = min(units) / denominator, max(units) / denominator

    # Apply Maurer and Pontil (2009), Theorem 4, once per tail at alpha/2.
    t = log(4 / ALPHA)
    radius = sqrt(2 * variance * t / n) + 7 * (b - a) * t / (3 * (n - 1))
    return Interval(
        mean, max(a, mean - radius), min(b, mean + radius), "empirical_bernstein"
    )


def intervals(counts) -> tuple[dict[str, Interval], dict[str, Interval]]:
    """Return marginal and paired (coded minus uncoded) intervals for one p."""
    counts = np.asarray(counts)
    if (
        counts.shape != (len(MASKS),)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
    ):
        raise ValueError("expected 128 nonnegative integer frequencies")
    weights = list(map(int, counts))
    n = sum(weights)
    if n < 2:
        raise ValueError("at least two transmissions are required")

    values = mask_outcomes()
    marginal = {}
    for name, outcomes in values.items():
        if name in BIT_DENOMINATORS:
            marginal[name] = _bounded(weights, n, outcomes, BIT_DENOMINATORS[name])
        else:
            events = sum(c for c, event in zip(weights, outcomes, strict=True) if event)
            marginal[name] = _wilson(events, n)

    paired = {}
    for name, control in PAIRS.items():
        # Promote flags before subtraction so a repaired transmission gives -1.
        difference = values[name].astype(float) - values[control]
        paired[name] = _bounded(weights, n, difference, BIT_DENOMINATORS.get(name, 1))
    return marginal, paired
