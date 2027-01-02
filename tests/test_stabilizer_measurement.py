"""Verify the gates, conditional projections and reported Steane check bits."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Operator, Pauli, Statevector

from hqec.quantum.stabilizer_measurement import measure_qiskit, measure_stim

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/verify_stabilizer_measurement.py"
# Explicit independent fixtures in increasing data-wire order.
CHECKS = ("IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ")


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import verify_stabilizer_measurement
    return verify_stabilizer_measurement


@pytest.mark.parametrize("index", range(6))
def test_exact_gates_on_permuted_block(index):
    block = [8, 2, 0, 9, 6, 1, 4]
    a = 3
    qc, sc = QuantumCircuit(10, 3), stim.Circuit("I 9")
    original_q, original_s = qc.copy(), sc.copy()
    q = measure_qiskit(qc, index, block=block, ancilla=a, clbit=2)
    s = measure_stim(sc, index, block=block, ancilla=a)
    assert qc == original_q and sc == original_s

    support = [block[i] for i, p in enumerate(CHECKS[index]) if p != "I"]
    expected = qc.copy()
    expected.reset(a)
    cx = [(a, q) if index < 3 else (q, a) for q in support]
    if index < 3:
        expected.h(a)
    for control, target in cx:
        expected.cx(control, target)
    if index < 3:
        expected.h(a)
    expected.measure(a, 2)
    assert q == expected
    gates = " ".join(f"{c} {t}" for c, t in cx)
    h = "H 3\n" if index < 3 else ""
    assert s == sc + stim.Circuit(f"R 3\n{h}CX {gates}\n{h}M 3")
    assert s.num_measurements == 1


@pytest.mark.parametrize("index", range(6))
def test_both_measurement_operators_on_entire_data_space(index):
    q = measure_qiskit(QuantumCircuit(8, 1), index, ancilla=7, clbit=0)
    s = measure_stim(stim.Circuit("I 7"), index, ancilla=7)
    # Strip preparation, reset and readout. Columns 0..127 have ancilla input 0.
    unitary = QuantumCircuit(8)
    for gate in q.data[1:-1]:
        unitary.append(gate)
    uq = Operator(unitary).data
    us = s[2:-1].to_tableau().to_unitary_matrix(endian="little")
    generator = Pauli(CHECKS[index][::-1]).to_matrix()
    for bit, sign in [(0, 1), (1, -1)]:
        projector = (np.eye(128) + sign * generator) / 2
        rows = slice(bit * 128, (bit + 1) * 128)
        np.testing.assert_allclose(uq[rows, :128], projector, atol=1e-12, rtol=0)
        np.testing.assert_allclose(us[rows, :128], projector, atol=1e-6, rtol=0)


def test_random_outcome_projects_data_and_repeats():
    # |0>^7 is not an eigenstate of IIIXXXX. Each branch has probability half.
    q = measure_qiskit(QuantumCircuit(8, 2), 0, ancilla=7, clbit=0)
    state = Statevector.from_instruction(q.remove_final_measurements(inplace=False))
    np.testing.assert_allclose(state.probabilities([7]), [0.5, 0.5])
    twice = measure_qiskit(q, 0, ancilla=7, clbit=1)
    counts = (
        BasicSimulator().run(twice, shots=64, seed_simulator=42).result().get_counts()
    )
    assert set(counts) == {"00", "11"}

    s = measure_stim(stim.Circuit("I 7"), 0, ancilla=7)
    assert s.count_determined_measurements() == 0
    repeated = measure_stim(s, 0, ancilla=7)
    assert repeated.count_determined_measurements() == 1
    simulator = stim.TableauSimulator()
    simulator.do(repeated)
    first, second = simulator.current_measurement_record()
    assert first == second
    branch = np.zeros(128)
    branch[0] = 1 / np.sqrt(2)
    branch[0b1111000] = (-1) ** first / np.sqrt(2)
    expected = Statevector.from_int(int(first), 2).tensor(Statevector(branch))
    assert Statevector(simulator.state_vector(endian="little")).equiv(expected)


@pytest.mark.parametrize("index", [0, 3])
def test_reset_and_existing_measurement_record(index):
    # One spectator bit already holds 1. The dedicated ancilla also starts at 1.
    qc = QuantumCircuit(9, 3)
    qc.x([7, 8])
    qc.measure(7, 0)
    sc = stim.Circuit("X 7 8\nM 7")
    if index == 0:
        qc.h(range(7))
        sc += stim.Circuit("H 0 1 2 3 4 5 6")
    q = measure_qiskit(qc, index, ancilla=np.int64(8), clbit=2)
    s = measure_stim(sc, index, ancilla=np.int64(8))
    assert BasicSimulator().run(q, shots=1).result().get_counts() == {"001": 1}
    simulator = stim.TableauSimulator()
    simulator.do(s)
    assert simulator.current_measurement_record() == [True, False]


def test_nonzero_readout_in_requested_slot():
    qc = QuantumCircuit(8, 3)
    qc.x(4)
    q = measure_qiskit(qc, 3, ancilla=7, clbit=2)
    assert BasicSimulator().run(q, shots=1).result().get_counts() == {"100": 1}


@pytest.mark.parametrize(
    ("updates", "exception"),
    [
        ({"check": -1}, ValueError),
        ({"check": 6}, ValueError),
        ({"check": False}, TypeError),
        ({"check": 1.0}, TypeError),
        ({"ancilla": 0}, ValueError),
        ({"ancilla": 6}, ValueError),
        ({"ancilla": 8}, ValueError),
        ({"ancilla": -1}, ValueError),
        ({"ancilla": True}, TypeError),
        ({"block": range(6)}, ValueError),
        ({"block": range(8)}, ValueError),
        ({"block": set(range(7))}, TypeError),
        ({"block": [0, 0, 2, 3, 4, 5, 6]}, ValueError),
        ({"block": [8, 1, 2, 3, 4, 5, 6]}, ValueError),
        ({"block": [-1, 1, 2, 3, 4, 5, 6]}, ValueError),
        ({"block": [False, 1, 2, 3, 4, 5, 6]}, TypeError),
    ],
)
def test_invalid_layout_rejected_even_on_idle_wires(updates, exception):
    options = {"check": 0, "ancilla": 7, **updates}
    qc, sc = QuantumCircuit(8, 1), stim.Circuit("I 7")
    with pytest.raises(exception):
        measure_qiskit(qc, clbit=0, **options)
    with pytest.raises(exception):
        measure_stim(sc, **options)
    assert qc.size() == 0 and sc == stim.Circuit("I 7")


@pytest.mark.parametrize(
    ("size", "slot", "exception"),
    [
        (0, 0, ValueError),
        (2, 2, ValueError),
        (1, -1, ValueError),
        (1, False, TypeError),
    ],
)
def test_invalid_classical_destination(size, slot, exception):
    qc = QuantumCircuit(8, size)
    with pytest.raises(exception):
        measure_qiskit(qc, 0, ancilla=7, clbit=slot)
    assert qc.size() == 0


@pytest.mark.usefixtures("audit")
def test_verification_report(capsys):
    runpy.run_path(str(SCRIPT), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["cases_by_weight"] == {"0": 1, "1": 21, "2": 189}
    assert report["block_qubits"] == list(range(7))
    assert (report["reference_qubit"], report["ancilla_qubit"]) == (7, 8)
    assert report["backends"] == ["Qiskit", "Stim"]
    assert report["verified_measurements_per_backend"] == 1266
    assert report["verified_joint_states_per_backend"] == 1266
    assert report["one_counts_by_check_per_backend"] == dict.fromkeys(CHECKS, 104)
    assert report["outcomes_per_backend"] == {"0": 642, "1": 624}


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        ([], "Incomplete"),
        (["IIIIIII", "IIIIIII"], "Duplicate"),
        (["XIIIIII"], "incorrect weight"),
    ],
)
def test_invalid_error_set(audit, monkeypatch, labels, reason):
    monkeypatch.setattr(audit, "pauli_errors", lambda n, w: iter(labels))
    with pytest.raises(ValueError, match=reason):
        audit.verify()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("wrong_bit", "classical readout"),
        ("wrong_wire", "terminal measurement"),
        ("random", "unit probability"),
        ("phase", "joint state"),
    ],
)
def test_qiskit_verifier_rejects_faults(audit, fault, reason):
    q = QuantumCircuit(9, 1)
    q.h(7)
    target = Statevector.from_instruction(q)
    if fault == "phase":
        q.z(7)
    if fault == "random":
        q.h(8)
    q.measure(0 if fault == "wrong_wire" else 8, 0)
    counts = {"1": 1} if fault == "wrong_bit" else {"0": 1}
    with pytest.raises(ValueError, match=reason):
        audit._check_qiskit(q, counts, 0, target, "negative control")


@pytest.mark.parametrize(
    ("fault", "reason"),
    [("H 8", "deterministic"), ("X 8", "readout"), ("Z 7", "joint state")],
)
def test_stim_verifier_rejects_faults(audit, fault, reason):
    q = QuantumCircuit(9)
    q.h(7)
    target = Statevector.from_instruction(q)
    s = stim.Circuit(f"H 7\n{fault}\nM 8")
    with pytest.raises(ValueError, match=reason):
        audit._check_stim(s, 0, target, "negative control")
