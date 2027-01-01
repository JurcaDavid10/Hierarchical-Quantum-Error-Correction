"""Simulate Hamming [7,4,3] transmission through independent bit flips.

For a sent codeword c and an error mask e, the syndrome of c XOR e equals
the syndrome of e. The decoder flips the same position in both cases.
Consequently correct(e) gives the residual error relative to c for every
message. Each independent trial only needs to sample a seven-bit mask.
"""

from collections.abc import Mapping
from functools import cache
from itertools import product
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from hqec.classical.hamming import (
    CODEWORD_LENGTH,
    DATA_INDICES,
    MESSAGE_LENGTH,
    correct,
)

# Index 64 represents 1000000, a flip at one-based position 1.
MASKS = tuple(product((0, 1), repeat=CODEWORD_LENGTH))
_MASK_WEIGHTS = 1 << np.arange(CODEWORD_LENGTH - 1, -1, -1, dtype=np.uint8)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def sample_masks(
    p: float, trials: int, *, seed: int, batch_size: int = 65_536
) -> np.ndarray:
    """Return frequencies of all 128 error masks in binary order.

    Each row consumes seven consecutive PCG64 uniforms. Changing the batch
    size leaves the stream unchanged for a fixed seed and NumPy version.
    """
    if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
        raise ValueError("p must be a real number in [0, 1]")
    trials = _integer("trials", trials, 1)
    if trials > np.iinfo(np.int64).max:
        raise ValueError("trials exceeds signed 64-bit capacity")
    batch_size = _integer("batch_size", batch_size, 1)
    seed = _integer("seed", seed, 0)
    rng = np.random.Generator(np.random.PCG64(seed))

    counts = np.zeros(len(MASKS), dtype=np.int64)
    for start in range(0, trials, batch_size):
        size = min(batch_size, trials - start)
        flips = rng.random((size, CODEWORD_LENGTH)) < p
        indices = flips @ _MASK_WEIGHTS
        counts += np.bincount(indices, minlength=len(MASKS))
    return counts


@cache
def mask_outcomes() -> Mapping[str, np.ndarray]:
    """Per-trial values in mask order. Bit rates are fractions within a block."""
    residuals, flags = [], []
    for mask in MASKS:
        residual, position = correct(mask)
        residuals.append(residual)
        flags.append(position is not None)

    detected = np.asarray(flags)
    residual = np.asarray(residuals)
    data = residual[:, DATA_INDICES]
    raw = np.asarray(MASKS)[:, DATA_INDICES]
    failed = data.any(axis=1)

    # The uncoded control uses the same four channel draws as the data bits.
    outcomes = {
        "uncoded_message_failure": raw.any(axis=1),
        "uncoded_ber": raw.mean(axis=1),
        "success": ~failed,
        "failure": failed,
        "detected": detected,
        "miscorrected": failed & detected,
        "undetected": failed & ~detected,
        "residual_ber": residual.sum(axis=1) / CODEWORD_LENGTH,
        "data_ber": data.sum(axis=1) / MESSAGE_LENGTH,
    }
    for values in outcomes.values():
        values.setflags(write=False)
    return MappingProxyType(outcomes)


def estimates(counts: np.ndarray) -> dict[str, float]:
    """Calculate empirical probabilities and BERs from a sampled histogram."""
    counts = np.asarray(counts)
    if (
        counts.shape != (len(MASKS),)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not counts.any()
    ):
        raise ValueError("expected 128 nonnegative integer counts with positive sum")
    trials = sum(map(int, counts))
    if trials > np.iinfo(np.int64).max:
        raise ValueError("total count exceeds signed 64-bit capacity")
    counts = counts.astype(np.int64, copy=False)
    return {
        name: float(counts @ values) / trials
        for name, values in mask_outcomes().items()
    }
