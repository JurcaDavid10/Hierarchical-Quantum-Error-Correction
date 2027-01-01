"""Exhaustive Hamming [7, 4, 3] analysis for a binary symmetric channel."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from math import fsum

import numpy as np

from hqec.classical.hamming import (
    CODEWORD_LENGTH,
    MESSAGE_LENGTH,
    correct,
    decode,
    encode,
    syndrome,
)


@dataclass(frozen=True, slots=True)
class WeightStats:
    """Aggregated recovery statistics for one physical error weight."""

    weight: int
    cases: int
    recovered: int
    detected: int
    miscorrected: int
    undetected: int
    residual_bits: int
    data_bit_errors: int


@cache
def analyze_by_weight() -> tuple[WeightStats, ...]:
    """Group all message and error-mask pairs by physical error weight."""
    messages = list(product((0, 1), repeat=MESSAGE_LENGTH))
    words = [(m, encode(m)) for m in messages]
    rows = []

    for w in range(CODEWORD_LENGTH + 1):
        cases = recovered = detected = miscorrected = undetected = 0
        residual_bits = data_bit_errors = 0

        for positions in combinations(range(CODEWORD_LENGTH), w):
            for message, sent in words:
                received = sent.copy()

                # Inject the selected physical bit flips.
                received[list(positions)] ^= 1

                # Record detection before applying correction.
                flagged = bool(syndrome(received).any())

                candidate, _ = correct(received)
                wrong = int(np.count_nonzero(decode(received) != message))

                cases += 1
                detected += int(flagged)

                residual_bits += int(np.count_nonzero(candidate != sent))

                data_bit_errors += wrong

                if wrong == 0:
                    recovered += 1
                elif flagged:
                    miscorrected += 1
                else:
                    undetected += 1

        rows.append(
            WeightStats(
                w,
                cases,
                recovered,
                detected,
                miscorrected,
                undetected,
                residual_bits,
                data_bit_errors,
            )
        )

    return tuple(rows)


def bsc_metrics(p: float) -> dict[str, float]:
    """Calculate exact finite-sum probabilities under independent bit flips.

    Information messages are uniformly distributed.

    The physical channel independently flips each transmitted
    bit with probability p.

    All encoding and decoding operations are assumed noiseless.
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")

    rows = analyze_by_weight()

    # Each row already includes all error placements of its weight
    # and all possible information messages.
    masses = [
        p**r.weight * (1 - p) ** (CODEWORD_LENGTH - r.weight) / 2**MESSAGE_LENGTH
        for r in rows
    ]

    def total(field):
        return fsum(
            getattr(r, field) * mass for r, mass in zip(rows, masses, strict=True)
        )

    mis = total("miscorrected")
    und = total("undetected")

    return {
        "success": total("recovered"),
        "failure": mis + und,
        "detected": total("detected"),
        "miscorrected": mis,
        "undetected": und,
        "residual_ber": total("residual_bits") / CODEWORD_LENGTH,
        "data_ber": total("data_bit_errors") / MESSAGE_LENGTH,
    }
