"""Check physical Pauli placement on an encoded Bell pair before recovery."""

import json
from math import comb

import numpy as np
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

from hqec.noise.pauli import inject_qiskit, inject_stim, pauli_errors
from hqec.quantum import steane

BLOCK = range(steane.N)
REFERENCE = steane.N


def _prepare():
    qiskit = QuantumCircuit(steane.N + 1)
    qiskit.h(0)
    qiskit.cx(0, REFERENCE)
    qiskit.compose(steane.encoder(), qubits=BLOCK, inplace=True)
    tableau = stim.Circuit()
    tableau.append("H", [0])
    tableau.append("CX", [0, REFERENCE])
    tableau += steane.stim_encoder()
    return qiskit, tableau


def _check_trial(circuit, tableau, ideal, label):
    state = Statevector.from_instruction(inject_qiskit(circuit, label, targets=BLOCK))
    simulator = stim.TableauSimulator()
    simulator.do(inject_stim(tableau, label, targets=BLOCK))

    # The reference qubit is the most significant index bit in Qiskit.
    expected = ideal.evolve(Pauli("I" + label[::-1]))
    if not state.equiv(expected, rtol=0, atol=1e-12):
        raise ValueError(f"Qiskit state mismatch for {label}")
    observed = Statevector(simulator.state_vector(endian="little"))
    if not observed.equiv(expected, rtol=0, atol=1e-6):
        raise ValueError(f"Stim state mismatch for {label}")

    bits = steane.syndrome(label)
    for check, bit in zip(steane.STABILIZERS, bits, strict=True):
        sign = 1 - 2 * bit
        q_value = state.expectation_value(Pauli("I" + check[::-1]))
        s_value = simulator.peek_observable_expectation(stim.PauliString(check))
        if not np.isclose(q_value, sign, rtol=0, atol=1e-12) or s_value != sign:
            raise ValueError(f"Check {check} disagrees with syndrome for {label}")
    return bits


def verify():
    """Compare each full eight-qubit state and the six ideal check signs."""
    circuit, tableau = _prepare()
    ideal = Statevector(
        np.concatenate([steane.logical_state(0), steane.logical_state(1)]) / np.sqrt(2)
    )
    signatures = []
    for weight in range(3):
        trials = {}
        for label in pauli_errors(steane.N, weight):
            if label in trials or len(label) - label.count("I") != weight:
                raise ValueError(f"Duplicate or incorrect weight for {label}")
            trials[label] = _check_trial(circuit, tableau, ideal, label)
        if len(trials) != comb(steane.N, weight) * 3**weight:
            raise ValueError(f"Incomplete error set for weight {weight}")
        signatures.append(trials)

    singles = set(signatures[1].values())
    doubles = list(signatures[2].values())
    shared = sum(bits in singles for bits in doubles)
    return {
        "experiment": "Pauli injection after ideal Steane encoding, before recovery",
        "block_qubits": list(BLOCK),
        "reference_qubit": REFERENCE,
        "backends": ["Qiskit", "Stim"],
        "cases_by_weight": {str(w): len(t) for w, t in enumerate(signatures)},
        "verified_states_per_backend": sum(map(len, signatures)),
        "distinct_syndromes_by_weight": {
            str(w): len(set(t.values())) for w, t in enumerate(signatures)
        },
        "weight_two_with_single_error_syndrome": shared,
        "weight_two_without_single_error_syndrome": len(doubles) - shared,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
