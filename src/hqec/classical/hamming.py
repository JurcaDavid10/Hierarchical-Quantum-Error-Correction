"""Classical binary Hamming [7, 4, 3] code.

All arithmetic is performed over GF(2).

One-based codeword positions:
    Parity positions: 1, 2, 4
    Data positions: 3, 5, 6, 7

The parity-check matrix uses binary column labels in ascending
order from 001 to 111, with the most significant bit first.
"""

import numpy as np

CODEWORD_LENGTH = 7
MESSAGE_LENGTH = 4
PARITY_BITS = 3
MINIMUM_DISTANCE = 3
CORRECTION_CAPABILITY = (MINIMUM_DISTANCE - 1) // 2

DATA_INDICES = (2, 4, 5, 6)
PARITY_INDICES = (0, 1, 3)


GENERATOR_MATRIX = np.array(
    [
        [1, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0],
        [1, 1, 0, 1, 0, 0, 1],
    ],
    dtype=np.uint8,
)


PARITY_CHECK_MATRIX = np.array(
    [
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ],
    dtype=np.uint8,
)


# Prevent accidental modification during experiments.
GENERATOR_MATRIX.setflags(write=False)
PARITY_CHECK_MATRIX.setflags(write=False)


def _bits(values, length: int) -> np.ndarray:
    """Validate shape and binary values before conversion to uint8."""
    bits = np.asarray(values)

    if bits.shape != (length,):
        raise ValueError(f"Expected a vector of length {length}")

    if bits.dtype.kind not in "biu" or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Expected binary integers or booleans")

    return bits.astype(np.uint8, copy=False)


def encode(message) -> np.ndarray:
    """Encode four information bits into a seven-bit codeword."""
    message_bits = _bits(message, MESSAGE_LENGTH)

    return (message_bits @ GENERATOR_MATRIX) % 2


def syndrome(received) -> np.ndarray:
    """Calculate the three-bit syndrome, most significant bit first."""
    received_bits = _bits(received, CODEWORD_LENGTH)

    return (PARITY_CHECK_MATRIX @ received_bits) % 2


def correct(received) -> tuple[np.ndarray, int | None]:
    """Apply single-error syndrome correction.

    Return the candidate codeword and the one-based position flipped.

    None indicates that the received syndrome was zero.

    A correction attempt does not guarantee successful recovery
    when multiple physical errors have occurred.
    """
    candidate = _bits(received, CODEWORD_LENGTH).copy()

    position = int(syndrome(candidate) @ [4, 2, 1])

    if position == 0:
        return candidate, None

    candidate[position - 1] ^= 1

    return candidate, position


def decode(received) -> np.ndarray:
    """Apply syndrome correction and extract the four information bits."""
    candidate, _ = correct(received)

    return candidate[list(DATA_INDICES)]
