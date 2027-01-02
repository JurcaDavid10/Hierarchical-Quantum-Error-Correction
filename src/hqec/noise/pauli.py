"""Deterministic Pauli errors for Qiskit and Stim circuits.

An unsigned label lists the first target on the left. Append errors to
copies so every trial can safely reuse the same prepared circuit.
"""

from collections.abc import Iterator, Sequence
from itertools import combinations, product
from numbers import Integral

import stim
from qiskit import QuantumCircuit


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def pauli_errors(width: int, weight: int) -> Iterator[str]:
    """Yield every error of exactly this weight, ordered by support then XYZ."""
    width = _integer(width, "width")
    weight = _integer(weight, "weight")
    if width < 1 or not 0 <= weight <= width:
        raise ValueError("expected width >= 1 and 0 <= weight <= width")
    for support in combinations(range(width), weight):
        for letters in product("XYZ", repeat=weight):
            label = ["I"] * width
            for index, letter in zip(support, letters, strict=True):
                label[index] = letter
            yield "".join(label)


def _operations(size: int, error: str, targets: Sequence[int] | None):
    if not isinstance(error, str) or not error or any(p not in "IXYZ" for p in error):
        raise ValueError("expected a nonempty string of I, X, Y, Z")
    if targets is None:
        targets = range(size)
    elif not isinstance(targets, Sequence):
        raise TypeError("targets must be an ordered sequence of indices")
    if len(error) != len(targets):
        raise ValueError(
            "use one letter per target or per circuit qubit if targets are omitted"
        )
    wires = tuple(_integer(q, "target") for q in targets)
    if len(set(wires)) != len(wires) or any(q < 0 or q >= size for q in wires):
        raise ValueError("targets must be distinct and inside the circuit")
    return [(q, p) for q, p in zip(wires, error, strict=True) if p != "I"]


def inject_qiskit(
    circuit: QuantumCircuit, error: str, *, targets: Sequence[int] | None = None
) -> QuantumCircuit:
    """Return a circuit with the requested physical Pauli gates appended."""
    operations = _operations(circuit.num_qubits, error, targets)
    result = circuit.copy()
    for qubit, pauli in operations:
        getattr(result, pauli.lower())(qubit)
    return result


def inject_stim(
    circuit: stim.Circuit, error: str, *, targets: Sequence[int] | None = None
) -> stim.Circuit:
    """Append deterministic gates to a copy, using Stim's existing wire range."""
    operations = _operations(circuit.num_qubits, error, targets)
    result = circuit.copy()
    for qubit, pauli in operations:
        result.append(pauli, [qubit])
    return result
