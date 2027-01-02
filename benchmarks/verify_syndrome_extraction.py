"""Verify one complete Steane syndrome round on each Pauli-damaged Bell state."""

import json
from collections import Counter
from math import comb

import numpy as np
import stim
from qiskit import QuantumCircuit
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Pauli, Statevector

from hqec.noise.pauli import inject_qiskit, inject_stim, pauli_errors
from hqec.quantum import steane
from hqec.quantum.syndrome_extraction import (
    N_CHECKS,
    extract_qiskit,
    extract_stim,
    read_qiskit,
    read_stim,
)

BLOCK = range(steane.N)
REFERENCE = steane.N
ANCILLA = REFERENCE + 1


def _prepare():
    q = QuantumCircuit(ANCILLA + 1, N_CHECKS)
    q.h(0)
    q.cx(0, REFERENCE)
    q.compose(steane.encoder(), qubits=BLOCK, inplace=True)
    s = stim.Circuit()
    s.append("H", [0])
    s.append("CX", [0, REFERENCE])
    s += steane.stim_encoder()
    # A dirty ancilla makes a missing initial reset detectable.
    q.x(ANCILLA)
    s.append("X", [ANCILLA])
    return q, s


def _qiskit_trace(circuit, label):
    """Evolve through mid-circuit measurements without using the prediction."""
    if circuit.data[-1].operation.name != "measure":
        raise ValueError(f"Qiskit missing terminal measurement for {label}")
    state = Statevector.from_int(0, 2**circuit.num_qubits)
    bits, states = [], []
    for step in circuit.data:
        wires = [circuit.find_bit(q).index for q in step.qubits]
        if step.operation.name != "measure":
            state = state.evolve(step.operation, qargs=wires)
            continue
        slots = [circuit.find_bit(c).index for c in step.clbits]
        if (wires, slots) != ([ANCILLA], [len(bits)]):
            raise ValueError(f"Qiskit measurement wiring mismatch for {label}")
        probabilities = state.probabilities(wires)
        outcome, state = state.measure(wires)
        bit = int(outcome)
        if not np.isclose(probabilities[bit], 1, rtol=0, atol=1e-12):
            raise ValueError(f"Qiskit nondeterministic measurement for {label}")
        bits.append(bit)
        states.append(state)
    return tuple(bits), states


def _stim_trace(circuit, label):
    if (circuit.num_measurements, circuit.count_determined_measurements()) != (
        N_CHECKS,
        N_CHECKS,
    ):
        raise ValueError(f"Stim expected six deterministic measurements for {label}")
    readout = stim.CircuitInstruction("M", [ANCILLA])
    if circuit[-1] != readout:
        raise ValueError(f"Stim wrong terminal measurement for {label}")
    simulator = stim.TableauSimulator()
    states = []
    for step in circuit:
        simulator.do(step)
        if step == readout:
            states.append(Statevector(simulator.state_vector(endian="little")))
    if len(states) != N_CHECKS:
        raise ValueError(f"Stim measurement wiring mismatch for {label}")
    return read_stim(simulator.current_measurement_record()), states


def _verify_round(backend, q, s, label, damaged):
    counts = backend.run(q, shots=1, seed_simulator=42).result().get_counts()
    (key,) = counts
    measured = read_qiskit(key)
    q_bits, q_states = _qiskit_trace(q, label)
    s_bits, s_states = _stim_trace(s, label)
    prediction = steane.syndrome(label)
    for source, bits in [
        ("Qiskit counts", measured),
        ("Qiskit statevector", q_bits),
        ("Stim record", s_bits),
    ]:
        if bits != prediction:
            raise ValueError(f"{source} mismatch for {label}: {bits} vs {prediction}")

    for i, (bit, state_q, state_s) in enumerate(
        zip(measured, q_states, s_states, strict=True)
    ):
        # Ancilla is the most significant wire. The data error must remain.
        target = Statevector.from_int(bit, 2).tensor(damaged)
        for name, state, tolerance in [
            ("Qiskit", state_q, 1e-12),
            ("Stim", state_s, 1e-6),
        ]:
            if not state.equiv(target, rtol=0, atol=tolerance):
                raise ValueError(
                    f"{name} joint state mismatch for {label} at check {i}"
                )
    return measured


def verify():
    """Compare measured six-bit words and the joint state after every check."""
    qc, sc = _prepare()
    backend = BasicSimulator()
    ideal = Statevector(
        np.concatenate([steane.logical_state(0), steane.logical_state(1)]) / np.sqrt(2)
    )
    trials = []
    for weight in range(3):
        group = {}
        for label in pauli_errors(steane.N, weight):
            if label in group or steane.N - label.count("I") != weight:
                raise ValueError(f"Duplicate or incorrect weight for {label}")
            q = extract_qiskit(inject_qiskit(qc, label, targets=BLOCK), ancilla=ANCILLA)
            s = extract_stim(inject_stim(sc, label, targets=BLOCK), ancilla=ANCILLA)
            damaged = ideal.evolve(Pauli("I" + label[::-1]))
            group[label] = _verify_round(backend, q, s, label, damaged)
        if len(group) != comb(steane.N, weight) * 3**weight:
            raise ValueError(f"Incomplete error set for weight {weight}")
        trials.append(group)

    words = [word for group in trials for word in group.values()]
    counts = Counter(words)
    histogram = Counter(counts.values())
    singles = set(trials[1].values())
    shared = sum(word in singles for word in trials[2].values())
    return {
        "experiment": "One sequential Steane syndrome round before recovery",
        "backends": ["Qiskit", "Stim"],
        "block_qubits": list(BLOCK),
        "reference_qubit": REFERENCE,
        "ancilla_qubit": ANCILLA,
        "check_order": list(steane.STABILIZERS),
        "cases_by_weight": {str(w): len(group) for w, group in enumerate(trials)},
        "verified_rounds_per_backend": len(words),
        "verified_joint_states_per_backend": len(words) * N_CHECKS,
        "one_counts_by_check_per_backend": [
            sum(column) for column in zip(*words, strict=True)
        ],
        "distinct_measured_syndromes": len(counts),
        "syndromes_by_number_of_patterns": {
            str(k): histogram[k] for k in sorted(histogram)
        },
        "weight_two_with_single_error_syndrome": shared,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
