"""Measure one Steane generator with a dedicated, unverified ancilla.

Check indices follow steane.STABILIZERS. A zero records the +1 eigenspace
and a one records the -1 eigenspace. The supplied circuit stays unchanged.
"""

from collections.abc import Sequence
from numbers import Integral

import stim
from qiskit import QuantumCircuit

from hqec.quantum import steane


def _index(value: int, size: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < size:
        raise ValueError(f"{name} must be in range({size})")
    return int(value)


def _layout(size: int, check: int, block: Sequence[int], ancilla: int):
    generator = steane.STABILIZERS[_index(check, len(steane.STABILIZERS), "check")]
    if not isinstance(block, Sequence):
        raise TypeError("block must be an ordered sequence of indices")
    if len(block) != steane.N:
        raise ValueError("expected seven data wires")
    data = tuple(_index(q, size, "data wire") for q in block)
    if len(set(data)) != steane.N:
        raise ValueError("data wires must be distinct")
    ancilla = _index(ancilla, size, "ancilla")
    if ancilla in data:
        raise ValueError("ancilla must be outside the data block")
    support = [q for q, p in zip(data, generator, strict=True) if p != "I"]
    return ancilla, support, "X" in generator


def measure_qiskit(
    circuit: QuantumCircuit,
    check: int,
    *,
    ancilla: int,
    clbit: int,
    block: Sequence[int] = range(steane.N),
) -> QuantumCircuit:
    """Return a copy with one check. Reset the ancilla and overwrite clbit."""
    a, support, x_check = _layout(circuit.num_qubits, check, block, ancilla)
    bit = _index(clbit, circuit.num_clbits, "clbit")
    result = circuit.copy()
    result.reset(a)
    if x_check:
        result.h(a)
        for q in support:
            result.cx(a, q)
        result.h(a)
    else:
        for q in support:
            result.cx(q, a)
    result.measure(a, bit)
    return result


def measure_stim(
    circuit: stim.Circuit,
    check: int,
    *,
    ancilla: int,
    block: Sequence[int] = range(steane.N),
) -> stim.Circuit:
    """Reset an existing wire and append one record bit to a circuit copy."""
    a, support, x_check = _layout(circuit.num_qubits, check, block, ancilla)
    result = circuit.copy()
    result.append("R", [a])
    if x_check:
        result.append("H", [a])
        for q in support:
            result.append("CX", [a, q])
        result.append("H", [a])
    else:
        for q in support:
            result.append("CX", [q, a])
    result.append("M", [a])
    return result
