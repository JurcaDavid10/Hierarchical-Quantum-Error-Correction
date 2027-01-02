"""Verify the ideal Steane encoder and Pauli recovery on half a Bell pair."""

import json
from itertools import product

import numpy as np
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

from hqec.quantum import steane

N = steane.N
CHECKS = tuple(stim.PauliString(p) for p in steane.STABILIZERS)


def code_parameters():
    """Find the code dimension and distance by exact Pauli enumeration."""
    if any(not a.commutes(b) for a, b in product(CHECKS, repeat=2)):
        raise ValueError("Noncommuting stabilizers")
    group = [stim.PauliString(N)]
    for check in CHECKS:
        group += [p * check for p in group]
    # Tuple keys drop the overall phase but preserve the Pauli on each wire.
    supports = {tuple(p) for p in group}
    if len(supports) != 64 or -stim.PauliString(N) in group:
        raise ValueError("Expected six independent stabilizer generators")

    normalizer = 0
    distance = N + 1
    for p in stim.PauliString.iter_all(N):
        if all(p.commutes(check) for check in CHECKS):
            normalizer += 1
            if tuple(p) not in supports:
                distance = min(distance, p.weight)
    if normalizer != 256 or distance != steane.DISTANCE:
        raise ValueError("Unexpected Steane normalizer or distance")
    return {
        "stabilizer_elements": len(group),
        "code_space_dimension": 2**N // len(group),
        "paulis_modulo_phase": 4**N,
        "commuting_paulis_modulo_phase": normalizer,
        "distance": distance,
    }


def _errors():
    yield "I" * N
    for qubit, op in product(range(N), "XYZ"):
        yield "I" * qubit + op + "I" * (N - qubit - 1)


def _check_state(state, simulator, target, stage):
    """Compare to a reference instead of only comparing backends to each other."""
    if not state.equiv(target, rtol=0, atol=1e-12):
        raise ValueError(f"Qiskit state mismatch at {stage}")
    observed = Statevector(simulator.state_vector(endian="little"))
    if not observed.equiv(target, rtol=0, atol=1e-6):
        raise ValueError(f"Stim state mismatch at {stage}")


def verify():
    """Use a noiseless reference at index 7, outside the encoded block."""
    properties = code_parameters()
    block = list(range(N))
    bell = QuantumCircuit(N + 1)
    bell.h(0)
    bell.cx(0, N)
    original = Statevector.from_instruction(bell)
    encode, decode = steane.encoder(), steane.decoder()
    encoded = original.evolve(encode, qargs=block)
    simulator = stim.TableauSimulator()
    simulator.h(0)
    simulator.cx(0, N)
    stim_encode = steane.stim_encoder()
    simulator.do(stim_encode)
    # The reference is the most significant statevector index bit.
    target = Statevector(
        np.concatenate([steane.logical_state(0), steane.logical_state(1)]) / np.sqrt(2)
    )
    _check_state(encoded, simulator, target, "encoding")
    signatures = set()
    for error in _errors():
        trial = simulator.copy()
        trial.do_pauli_string(stim.PauliString(error))
        state = encoded.evolve(Pauli(error[::-1]), qargs=block)
        signs = tuple(trial.peek_observable_expectation(p) for p in CHECKS)
        if 0 in signs:
            raise ValueError(f"Indeterminate check for {error}")
        qiskit_signs = [
            state.expectation_value(Pauli(check[::-1]), qargs=block)
            for check in steane.STABILIZERS
        ]
        if not np.allclose(qiskit_signs, signs, atol=1e-12, rtol=0):
            raise ValueError(f"Simulator check disagreement for {error}")
        bits = tuple((1 - sign) // 2 for sign in signs)
        if bits != steane.syndrome(error) or bits in signatures:
            raise ValueError(f"Incorrect or repeated syndrome for {error}")
        signatures.add(bits)
        # Recovery sees only the six ideal check outcomes.
        correction = steane.single_qubit_correction(bits)
        trial.do_pauli_string(stim.PauliString(correction))
        state = state.evolve(Pauli(correction[::-1]), qargs=block)
        _check_state(state, trial, target, f"recovery of {error}")
        trial.do(stim_encode.inverse())
        state = state.evolve(decode, qargs=block)
        _check_state(state, trial, original, f"decoding of {error}")

    return {
        "physical_qubits": N,
        "logical_qubits": steane.K,
        **properties,
        "check_order_q0_first": steane.STABILIZERS,
        "encoder_gates": dict(encode.count_ops()),
        "encoder_depth": encode.depth(),
        "single_qubit_paulis": len(signatures) - 1,
        "distinct_syndromes_including_identity": len(signatures),
        "bell_round_trips_per_backend": len(signatures),
        "backends": ["Qiskit", "Stim"],
        "scope": "Ideal check eigenvalues and Pauli recovery, noiseless gates and reference",
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
