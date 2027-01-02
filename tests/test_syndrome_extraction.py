"""End-to-end tests for sequential extraction and backend record conventions."""

import json
import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import stim
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector

from hqec.noise.pauli import inject_qiskit, inject_stim
from hqec.quantum import steane
from hqec.quantum.syndrome_extraction import (
    extract_qiskit,
    extract_stim,
    read_qiskit,
    read_stim,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/verify_syndrome_extraction.py"
CHECKS = ("IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ")


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import verify_syndrome_extraction
    return verify_syndrome_extraction


def test_single_ancilla_gate_schedule_and_nonmutation():
    qc, sc = QuantumCircuit(8, 6), stim.Circuit("I 7")
    q = extract_qiskit(qc, ancilla=7)
    s = extract_stim(sc, ancilla=7)
    assert qc.size() == 0 and sc == stim.Circuit("I 7")
    assert q.num_qubits == s.num_qubits == 8
    assert q.count_ops() == {"reset": 6, "h": 6, "cx": 24, "measure": 6}
    assert q.depth() == 42
    expected_q, expected_s = qc.copy(), sc.copy()
    for i, label in enumerate(CHECKS):
        expected_q.reset(7)
        expected_s.append("R", [7])
        if i < 3:
            expected_q.h(7)
            expected_s.append("H", [7])
        for j, p in enumerate(label):
            if p != "I":
                pair = [7, j] if i < 3 else [j, 7]
                expected_q.cx(*pair)
                expected_s.append("CX", pair)
        if i < 3:
            expected_q.h(7)
            expected_s.append("H", [7])
        expected_q.measure(7, i)
        expected_s.append("M", [7])
    assert q == expected_q and s == expected_s


def test_every_word_twice_on_the_same_block_without_repreparation():
    # Build witnesses from the two binary Hamming positions without the decoder.
    qc = QuantumCircuit(8, 12)
    qc.compose(steane.encoder(), qubits=range(7), inplace=True)
    sc = steane.stim_encoder() + stim.Circuit("X 7")
    qc.x(7)
    backend = BasicSimulator()
    for z, x in product(range(8), repeat=2):
        word = tuple(map(int, f"{z:03b}{x:03b}"))
        label = "".join("IXZY"[2 * (j == z) + (j == x)] for j in range(1, 8))
        q = inject_qiskit(qc, label, targets=range(7))
        s = inject_stim(sc, label, targets=range(7))
        for slots in (range(6), range(6, 12)):
            q = extract_qiskit(q, ancilla=7, clbits=slots)
            s = extract_stim(s, ancilla=7)
        (key,) = backend.run(q, shots=1, seed_simulator=42).result().get_counts()
        assert read_qiskit(key) == read_qiskit(key, clbits=range(6, 12)) == word
        simulator = stim.TableauSimulator()
        simulator.do(s)
        record = simulator.current_measurement_record()
        assert len(record) == s.count_determined_measurements() == 12
        assert read_stim(record, start=0) == read_stim(record) == word


def test_coherent_input_selects_one_syndrome_and_repeats_it():
    # H on q4 gives (X + Z)/sqrt(2). The X and Z branches have different words.
    q = QuantumCircuit(8, 12)
    q.compose(steane.encoder(), qubits=range(7), inplace=True)
    q.h(4)
    s = steane.stim_encoder() + stim.Circuit("H 4\nI 7")
    for slots in (range(6), range(6, 12)):
        q = extract_qiskit(q, ancilla=7, clbits=slots)
        s = extract_stim(s, ancilla=7)
    expected = {(0, 0, 0, 1, 0, 1), (1, 0, 1, 0, 0, 0)}
    counts = BasicSimulator().run(q, shots=32, seed_simulator=42).result().get_counts()
    assert {read_qiskit(key) for key in counts} == expected
    for key in counts:
        assert read_qiskit(key) == read_qiskit(key, clbits=range(6, 12))
    assert s.count_determined_measurements() == 11
    sim = stim.TableauSimulator()
    sim.do(s)
    record = sim.current_measurement_record()
    assert read_stim(record) == read_stim(record, start=0)
    assert read_stim(record) in expected


@pytest.mark.parametrize(
    ("label", "word"),
    [
        ("IIIIIII", "000000"),
        ("XIIIIII", "000001"),
        ("IIIZIII", "100000"),
        ("IIIIYII", "101101"),
        ("XIIIIZI", "110001"),
        ("IIXIIII", "000011"),
        ("XXIIIII", "000011"),
    ],
)
def test_literal_words_and_qiskit_display_order(label, word):
    q = QuantumCircuit(8, 6)
    q.compose(steane.encoder(), qubits=range(7), inplace=True)
    q = extract_qiskit(inject_qiskit(q, label, targets=range(7)), ancilla=7)
    s = inject_stim(steane.stim_encoder(), label) + stim.Circuit("I 7")
    sim = stim.TableauSimulator()
    sim.do(extract_stim(s, ancilla=7))
    counts = BasicSimulator().run(q, shots=1).result().get_counts()
    assert counts == {word[::-1]: 1}
    bits = tuple(map(int, word))
    assert (
        read_qiskit(next(iter(counts)))
        == read_stim(sim.current_measurement_record())
        == bits
    )


def test_stim_unpacked_sampler_row():
    s = steane.stim_encoder() + stim.Circuit("X 0\nZ 5\nI 7")
    sampler = extract_stim(s, ancilla=7).compile_sampler(seed=42)
    for row in sampler.sample(shots=4):
        assert read_stim(row) == (1, 1, 0, 0, 0, 1)


def test_permuted_data_and_slots_with_prior_measurement():
    q = QuantumCircuit(QuantumRegister(9), ClassicalRegister(3), ClassicalRegister(5))
    q.x(3)
    q.measure(3, 1)
    s = stim.Circuit("X 3\nM 3\nI 8")
    block = [4, 5, 7, 8, 2, 1, 6]
    slots = [7, 5, 4, 0, 2, 6]
    q.compose(steane.encoder(), qubits=block, inplace=True)
    for gate in steane.stim_encoder():
        s.append(gate.name, [block[t.value] for t in gate.targets_copy()])
    q = inject_qiskit(q, "XIIIIZI", targets=block)
    s = inject_stim(s, "XIIIIZI", targets=block)
    q = extract_qiskit(q, ancilla=0, block=block, clbits=slots)
    s = extract_stim(s, ancilla=0, block=block)
    (key,) = BasicSimulator().run(q, shots=1).result().get_counts()
    sim = stim.TableauSimulator()
    sim.do(s)
    record = sim.current_measurement_record()
    assert key == "11100 010"
    assert record == [1, 1, 1, 0, 0, 0, 1]
    assert read_qiskit(key, clbits=slots) == read_stim(record) == (1, 1, 0, 0, 0, 1)


@pytest.mark.parametrize(
    ("slots", "exception"),
    [
        (set(range(6)), TypeError),
        (range(5), ValueError),
        (range(7), ValueError),
        ([0, 1, 2, 3, 4, True], TypeError),
        ([0, 1, 2, 3, 4, 5.0], TypeError),
        ([0, 1, 2, 3, 4, 0], ValueError),
        ([0, 1, 2, 3, 4, -1], ValueError),
        (range(1, 7), ValueError),
    ],
)
def test_invalid_classical_layout(slots, exception):
    q = QuantumCircuit(8, 6)
    with pytest.raises(exception):
        extract_qiskit(q, ancilla=7, clbits=slots)
    with pytest.raises(exception):
        read_qiskit("000000", clbits=slots)
    assert q.size() == 0


@pytest.mark.parametrize("ancilla", [0, 6, 8, -1])
def test_ancilla_must_be_a_spare_existing_wire(ancilla):
    with pytest.raises(ValueError):
        extract_qiskit(QuantumCircuit(8, 6), ancilla=ancilla)
    with pytest.raises(ValueError):
        extract_stim(stim.Circuit("I 7"), ancilla=ancilla)


@pytest.mark.parametrize(
    "key", [None, "", "001", "0x0f", "111  010", "010012", "100011 "]
)
def test_invalid_key(key):
    with pytest.raises(ValueError):
        read_qiskit(key)


@pytest.mark.parametrize(
    ("record", "start", "exception"),
    [
        ([0] * 5, None, ValueError),
        ([1] * 6, -1, ValueError),
        ([0] * 7, 2, ValueError),
        ([1] * 7, True, TypeError),
        ([0] * 6, 0.0, TypeError),
        ([1] * 5 + [2], None, ValueError),
        ([0] * 5 + [0.0], 0, ValueError),
        ("100011", 0, ValueError),
    ],
)
def test_invalid_record(record, start, exception):
    with pytest.raises(exception):
        read_stim(record, start=start)


@pytest.mark.usefixtures("audit")
def test_verification_report(capsys):
    runpy.run_path(str(SCRIPT), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["check_order"] == list(CHECKS)
    assert report["block_qubits"] == list(range(7))
    assert (report["reference_qubit"], report["ancilla_qubit"]) == (7, 8)
    assert report["backends"] == ["Qiskit", "Stim"]
    assert report["cases_by_weight"] == {"0": 1, "1": 21, "2": 189}
    assert report["verified_rounds_per_backend"] == 211
    assert report["verified_joint_states_per_backend"] == 1266
    assert report["one_counts_by_check_per_backend"] == [104] * 6
    assert report["distinct_measured_syndromes"] == 64
    assert report["syndromes_by_number_of_patterns"] == {"1": 1, "3": 42, "4": 21}
    assert report["weight_two_with_single_error_syndrome"] == 63


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        ([], "Incomplete"),
        (["IIIIIII", "IIIIIII"], "Duplicate"),
        (["XIIIIII"], "incorrect weight"),
    ],
)
def test_invalid_enumeration(audit, monkeypatch, labels, reason):
    monkeypatch.setattr(audit, "pauli_errors", lambda n, w: iter(labels))
    with pytest.raises(ValueError, match=reason):
        audit.verify()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("wrong_wire", "wiring"),
        ("wrong_slot", "wiring"),
        ("random", "nondeterministic"),
        ("trailing_gate", "terminal"),
    ],
)
def test_faulty_qiskit_trace(audit, fault, reason):
    q = QuantumCircuit(9, 6)
    if fault == "random":
        q.h(8)
    q.measure(7 if fault == "wrong_wire" else 8, int(fault == "wrong_slot"))
    if fault == "trailing_gate":
        q.x(7)
    with pytest.raises(ValueError, match=reason):
        audit._qiskit_trace(q, "test")


@pytest.mark.parametrize(
    ("gates", "reason"),
    [
        ("R 8\nM 8\n" * 5, "deterministic"),
        ("H 8\nM 8\n" * 6, "deterministic"),
        ("R 8\nM 8\n" * 6 + "X 7", "terminal"),
        ("R 7\nM 7\n" + "R 8\nM 8\n" * 5, "wiring"),
    ],
    ids=["short", "random", "trailing_gate", "wrong_wire"],
)
def test_faulty_stim_trace(audit, gates, reason):
    with pytest.raises(ValueError, match=reason):
        audit._stim_trace(stim.Circuit(gates), "test")


@pytest.mark.parametrize("name", ["read_qiskit", "read_stim"])
def test_wrong_record_rejected(audit, monkeypatch, name):
    monkeypatch.setattr(audit, name, lambda value: (1, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="mismatch"):
        audit.verify()


@pytest.mark.parametrize("backend", ["Qiskit", "Stim"])
def test_transient_reference_phase_fault_rejected(audit, backend):
    # The second Z cancels the first before the next check. All bits and
    # the final state are correct, so an endpoint-only comparison misses it.
    qc, sc = audit._prepare()
    q = extract_qiskit(qc, ancilla=8)
    s = extract_stim(sc, ancilla=8)
    if backend == "Qiskit":
        index = next(i for i, g in enumerate(q.data) if g.operation.name == "measure")
        z = QuantumCircuit(9, 6)
        z.z(7)
        q.data.insert(index + 1, z.data[0])
        q.data.insert(index, z.data[0])
    else:
        index = next(i for i, g in enumerate(s) if g.name == "M")
        s = s[:index] + stim.Circuit("Z 7\nM 8\nZ 7") + s[index + 1 :]
    ideal = Statevector(
        np.concatenate([steane.logical_state(i) for i in [0, 1]]) / np.sqrt(2)
    )
    with pytest.raises(ValueError, match=f"{backend} joint state mismatch.*check 0"):
        audit._verify_round(BasicSimulator(), q, s, "IIIIIII", ideal)
