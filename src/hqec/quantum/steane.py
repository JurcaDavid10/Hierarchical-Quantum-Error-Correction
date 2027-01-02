"""Steane [[7,1,3]] code with ideal encoding and algebraic Pauli recovery.

Strings here list q0 first (Hamming position 1). Reverse them for Qiskit
Pauli labels. Syndrome order is the three X checks followed by the Z checks.
"""

from itertools import product
from numbers import Integral

import numpy as np
import stim
from qiskit import QuantumCircuit

from hqec.classical.hamming import PARITY_CHECK_MATRIX

N = 7
K = 1
DISTANCE = 3
STABILIZERS = tuple(
    "".join(pauli if bit else "I" for bit in row)
    for pauli in "XZ"
    for row in PARITY_CHECK_MATRIX
)
LOGICAL_X = "X" * N
LOGICAL_Z = "Z" * N


def logical_state(bit: int) -> np.ndarray:
    """Return |bit_L> in little-endian statevector order, without a circuit."""
    if isinstance(bit, bool) or not isinstance(bit, Integral) or bit not in (0, 1):
        raise ValueError("logical basis index must be the integer 0 or 1")
    vectors = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
    words = (vectors @ PARITY_CHECK_MATRIX) % 2
    indices = (words ^ int(bit)) @ (1 << np.arange(N))
    amplitudes = np.zeros(2**N, dtype=complex)
    amplitudes[indices] = 1 / np.sqrt(len(indices))
    return amplitudes


# The input controls a representative on {0, 5, 6}. The three Hadamard
# controls add rows H[1] XOR H[2], H[2], H[0] to this word, respectively.
# Pairs within each layer act on disjoint wires.
_CX_LAYERS = (
    ((0, 5),),
    ((0, 6), (1, 5), (2, 4)),
    ((1, 0), (2, 6), (3, 5)),
    ((1, 4), (2, 0), (3, 6)),
    ((3, 4),),
)


def encoder() -> QuantumCircuit:
    """Encode an arbitrary state on q0 with q1 through q6 initialized to zero."""
    circuit = QuantumCircuit(N, name="Steane")
    circuit.h([1, 2, 3])
    for layer in _CX_LAYERS:
        for control, target in layer:
            circuit.cx(control, target)
    return circuit


def decoder() -> QuantumCircuit:
    """Invert the encoder. On the code space q0 holds the recovered state."""
    return encoder().inverse()


def stim_encoder() -> stim.Circuit:
    """Return the same Clifford transformation for stabilizer simulation."""
    circuit = stim.Circuit()
    circuit.append("H", [1, 2, 3])
    for layer in _CX_LAYERS:
        for control, target in layer:
            circuit.append("CX", [control, target])
    return circuit


def syndrome(error: str) -> tuple[int, ...]:
    """Ideal check flips for a phase-free Pauli in q0-first order."""
    if (
        not isinstance(error, str)
        or len(error) != N
        or any(p not in "IXYZ" for p in error)
    ):
        raise ValueError("expected seven letters from I, X, Y, Z")
    # Z and Y anticommute with X. X and Y anticommute with Z.
    return tuple(
        sum(int(bit) for bit, p in zip(row, error, strict=True) if p in types) % 2
        for types in ("ZY", "XY")
        for row in PARITY_CHECK_MATRIX
    )


def single_qubit_correction(bits: tuple[int, ...]) -> str:
    """Choose the unique weight-zero or weight-one Pauli with this syndrome.

    Higher-weight errors may share these syndromes and be miscorrected.
    Reject syndromes that cannot come from any single-qubit Pauli.
    """
    if len(bits) != 6 or any(
        not isinstance(b, Integral) or b not in (0, 1) for b in bits
    ):
        raise ValueError("expected six binary syndrome bits")
    z, x = (4 * int(a) + 2 * int(b) + int(c) for a, b, c in (bits[:3], bits[3:]))
    if x and z and x != z:
        raise ValueError("no single-qubit Pauli has this syndrome")
    recovery = ["I"] * N
    if x or z:
        position = x or z
        recovery[position - 1] = "Y" if x and z else ("X" if x else "Z")
    return "".join(recovery)
