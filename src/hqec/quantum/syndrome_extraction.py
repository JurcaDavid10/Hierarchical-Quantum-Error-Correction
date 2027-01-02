"""One Steane syndrome round with a single reusable measurement ancilla."""

import re
from collections.abc import Sequence
from numbers import Integral

import numpy as np
import stim
from qiskit import QuantumCircuit

from hqec.quantum import steane
from hqec.quantum.stabilizer_measurement import measure_qiskit, measure_stim

N_CHECKS = len(steane.STABILIZERS)
DEFAULT_SLOTS = range(N_CHECKS)


def _slots(clbits: Sequence[int], width: int) -> tuple[int, ...]:
    if not isinstance(clbits, Sequence):
        raise TypeError("clbits must be an ordered sequence")
    if len(clbits) != N_CHECKS:
        raise ValueError("expected six classical destinations")
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in clbits):
        raise TypeError("classical destinations must be integers")
    slots = tuple(map(int, clbits))
    if len(set(slots)) != N_CHECKS or any(i < 0 or i >= width for i in slots):
        raise ValueError("classical destinations must be distinct and in range")
    return slots


def extract_qiskit(
    circuit: QuantumCircuit,
    *,
    ancilla: int,
    block: Sequence[int] = range(steane.N),
    clbits: Sequence[int] = DEFAULT_SLOTS,
) -> QuantumCircuit:
    """Append six checks to a copy, storing check i in the existing clbits[i]."""
    slots = _slots(clbits, circuit.num_clbits)
    for check, slot in enumerate(slots):
        circuit = measure_qiskit(
            circuit, check, block=block, ancilla=ancilla, clbit=slot
        )
    return circuit


def extract_stim(
    circuit: stim.Circuit,
    *,
    ancilla: int,
    block: Sequence[int] = range(steane.N),
) -> stim.Circuit:
    """Append six checks to a copy, extending the measurement record in order."""
    for check in range(N_CHECKS):
        circuit = measure_stim(circuit, check, block=block, ancilla=ancilla)
    return circuit


def read_qiskit(key: str, *, clbits: Sequence[int] = DEFAULT_SLOTS) -> tuple[int, ...]:
    """Read one binary counts key in generator order, including register spaces.

    The displayed string must cover the classical wires in descending global
    index order. This holds for ordinary disjoint registers in circuit order.
    """
    if not isinstance(key, str) or not re.fullmatch(r"[01]+(?: [01]+)*", key):
        raise ValueError("expected a binary Qiskit counts key")
    bits = key.replace(" ", "")[::-1]
    return tuple(int(bits[i]) for i in _slots(clbits, len(bits)))


def read_stim(
    record: Sequence[int] | np.ndarray, *, start: int | None = None
) -> tuple[int, ...]:
    """Read one round from a tableau record or unpacked sampler row, last by default."""
    if start is None:
        start = len(record) - N_CHECKS
    if isinstance(start, bool) or not isinstance(start, Integral):
        raise TypeError("start must be an integer")
    start = int(start)
    if start < 0 or start + N_CHECKS > len(record):
        raise ValueError("record does not contain a full round at this offset")
    bits = record[start : start + N_CHECKS]
    if any(not isinstance(b, (Integral, np.bool_)) or b not in (0, 1) for b in bits):
        raise ValueError("expected binary Stim measurement results")
    return tuple(map(int, bits))
