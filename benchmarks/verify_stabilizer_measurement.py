"""Check individual Steane readouts on fresh copies of an encoded Bell pair."""

import json
from math import comb

import numpy as np
import stim
from qiskit import QuantumCircuit
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Pauli, Statevector

from hqec.noise.pauli import inject_qiskit, inject_stim, pauli_errors
from hqec.quantum import steane
from hqec.quantum.stabilizer_measurement import measure_qiskit, measure_stim

BLOCK = range(steane.N)
REFERENCE = steane.N
ANCILLA = REFERENCE + 1


def _prepare():
    qc = QuantumCircuit(ANCILLA + 1, 1)
    qc.h(0)
    qc.cx(0, REFERENCE)
    qc.compose(steane.encoder(), qubits=BLOCK, inplace=True)
    sc = stim.Circuit()
    sc.append("H", [0])
    sc.append("CX", [0, REFERENCE])
    sc += steane.stim_encoder()
    # Make the reset observable even on the first trial.
    qc.x(ANCILLA)
    sc.append("X", [ANCILLA])
    return qc, sc


def _check_qiskit(circuit, counts, bit, target, case):
    if counts != {str(bit): 1}:
        raise ValueError(f"Qiskit classical readout mismatch for {case}")
    # BasicSimulator returns counts. Inspect the same circuit just before
    # readout to check determinism and the full conditional state as well.
    prefix = circuit.copy()
    readout = prefix.data.pop()
    if (readout.operation.name, readout.qubits, readout.clbits) != (
        "measure",
        (prefix.qubits[ANCILLA],),
        (prefix.clbits[0],),
    ):
        raise ValueError(f"Qiskit wrong terminal measurement for {case}")
    state = Statevector.from_instruction(prefix)
    if not np.isclose(state.probabilities([ANCILLA])[bit], 1, rtol=0, atol=1e-12):
        raise ValueError(f"Qiskit expected outcome lacks unit probability for {case}")
    _, collapsed = state.measure([ANCILLA])
    if not collapsed.equiv(target, rtol=0, atol=1e-12):
        raise ValueError(f"Qiskit joint state mismatch for {case}")


def _check_stim(circuit, bit, target, case):
    if circuit.count_determined_measurements() != 1:
        raise ValueError(f"Stim expected one deterministic measurement for {case}")
    simulator = stim.TableauSimulator()
    simulator.do(circuit)
    if simulator.current_measurement_record() != [bit]:
        raise ValueError(f"Stim readout mismatch for {case}")
    state = Statevector(simulator.state_vector(endian="little"))
    if not state.equiv(target, rtol=0, atol=1e-6):
        raise ValueError(f"Stim joint state mismatch for {case}")


def verify():
    """Run six independent circuits per error and backend, without recovery."""
    qc, sc = _prepare()
    backend = BasicSimulator()
    ideal = Statevector(
        np.concatenate([steane.logical_state(0), steane.logical_state(1)]) / np.sqrt(2)
    )
    generators = steane.STABILIZERS
    ones = dict.fromkeys(generators, 0)
    cases = {}
    for weight in range(3):
        seen = set()
        for label in pauli_errors(steane.N, weight):
            if label in seen or steane.N - label.count("I") != weight:
                raise ValueError(f"Duplicate or incorrect weight for {label}")
            seen.add(label)
            damaged = ideal.evolve(Pauli("I" + label[::-1]))
            q = inject_qiskit(qc, label, targets=BLOCK)
            s = inject_stim(sc, label, targets=BLOCK)
            circuits = [
                measure_qiskit(q, i, ancilla=ANCILLA, clbit=0)
                for i in range(len(generators))
            ]
            counts = (
                backend.run(circuits, shots=1, seed_simulator=42).result().get_counts()
            )
            bits = steane.syndrome(label)
            for i, (check, bit, circuit, result) in enumerate(
                zip(generators, bits, circuits, counts, strict=True)
            ):
                # In little-endian order the ancilla is the most significant wire.
                target = Statevector.from_int(bit, 2).tensor(damaged)
                case = f"{label} measuring {check}"
                _check_qiskit(circuit, result, bit, target, case)
                _check_stim(measure_stim(s, i, ancilla=ANCILLA), bit, target, case)
                ones[check] += bit
        if len(seen) != comb(steane.N, weight) * 3**weight:
            raise ValueError(f"Incomplete error set for weight {weight}")
        cases[str(weight)] = len(seen)

    trials = sum(cases.values()) * len(generators)
    return {
        "experiment": "Independent Steane stabilizer measurements before recovery",
        "block_qubits": list(BLOCK),
        "reference_qubit": REFERENCE,
        "ancilla_qubit": ANCILLA,
        "backends": ["Qiskit", "Stim"],
        "cases_by_weight": cases,
        "verified_measurements_per_backend": trials,
        "verified_joint_states_per_backend": trials,
        "one_counts_by_check_per_backend": ones,
        "outcomes_per_backend": {
            "0": trials - sum(ones.values()),
            "1": sum(ones.values()),
        },
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
