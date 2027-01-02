"""Validate the placement of physical gates before syndrome extraction."""

import json
import runpy
import subprocess
import sys
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli, Statevector

from hqec.noise.pauli import inject_qiskit, inject_stim, pauli_errors
from hqec.quantum import steane

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/verify_pauli_injection.py"


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import verify_pauli_injection
    return verify_pauli_injection


def test_all_steane_labels_once():
    seen = set()
    for weight in range(8):
        labels = list(pauli_errors(7, weight))
        assert len(labels) == comb(7, weight) * 3**weight
        assert all(7 - label.count("I") == weight for label in labels)
        seen.update(labels)
    assert seen == {"".join(p) for p in product("IXYZ", repeat=7)}


def test_order_and_lazy_generation():
    assert list(pauli_errors(2, 0)) == ["II"]
    assert list(pauli_errors(2, 1)) == ["XI", "YI", "ZI", "IX", "IY", "IZ"]
    assert list(pauli_errors(2, 2)) == [
        "XX",
        "XY",
        "XZ",
        "YX",
        "YY",
        "YZ",
        "ZX",
        "ZY",
        "ZZ",
    ]
    assert next(pauli_errors(49, 25)) == "X" * 25 + "I" * 24


@pytest.mark.parametrize(("width", "weight"), [(0, 0), (-1, 0), (7, -1), (7, 8)])
def test_bad_dimensions(width, weight):
    with pytest.raises(ValueError):
        next(pauli_errors(width, weight))


@pytest.mark.parametrize(
    ("width", "weight"), [(True, 1), (3, False), (7, 0.5), ("7", 1)]
)
def test_non_integer_dimensions(width, weight):
    with pytest.raises(TypeError):
        next(pauli_errors(width, weight))


def test_identity_and_nonmutation():
    qc = QuantumCircuit(3)
    qc.h(2)
    sc = stim.Circuit("H 2")
    for original, inject in [(qc, inject_qiskit), (sc, inject_stim)]:
        before = original.copy()
        unchanged = inject(original, "III")
        assert unchanged == before and unchanged is not original
        first = inject(original, "IXI")
        second = inject(original, "IYI")
        assert first != second and original == before
        assert inject(original, "IXI") == first


def test_exact_gate_targets_even_when_the_state_cannot_distinguish_them():
    # A misplaced Z on a zero qubit could pass a state-only check.
    targets = (4, 0, 3, 1)
    qc = inject_qiskit(QuantumCircuit(6), "YIZX", targets=targets)
    gates = [
        (item.operation.name, qc.find_bit(item.qubits[0]).index) for item in qc.data
    ]
    assert gates == [("y", 4), ("z", 3), ("x", 1)]
    sc = inject_stim(stim.Circuit("I 5"), "YIZX", targets=targets)
    assert sc == stim.Circuit("I 5\nY 4\nZ 3\nX 1")


def test_all_three_wire_operators_with_permuted_map():
    for letters in product("IXYZ", repeat=3):
        label = "".join(letters)
        qc = inject_qiskit(QuantumCircuit(4), label, targets=[2, 0, 3])
        expected = Pauli(letters[2] + letters[0] + "I" + letters[1])
        np.testing.assert_array_equal(Operator(qc).data, expected.to_matrix())
        sc = inject_stim(stim.Circuit("I 3"), label, targets=[2, 0, 3])
        physical = stim.PauliString(letters[1] + "I" + letters[0] + letters[2])
        assert stim.Tableau.from_circuit(sc).to_pauli_string() == physical


def test_seven_wire_block_with_spectators_in_larger_register():
    # Test indexing only. No exponentially large states are constructed.
    targets = range(42, 49)
    qc = inject_qiskit(QuantumCircuit(50), "XIIIIIZ", targets=targets)
    assert [qc.find_bit(inst.qubits[0]).index for inst in qc.data] == [42, 48]
    sc = inject_stim(stim.Circuit("I 49"), "XIIIIIZ", targets=targets)
    assert sc == stim.Circuit("I 49\nX 42\nZ 48")


@pytest.mark.parametrize(
    ("label", "targets", "exception"),
    [
        ("", None, ValueError),
        ("XIZ", None, ValueError),
        ("+XYZ", None, ValueError),
        ("ixii", None, ValueError),
        ("I_XI", None, ValueError),
        (None, None, ValueError),
        ("X", [0, 1], ValueError),
        ("IX", [0, 0], ValueError),
        ("I", [-1], ValueError),
        ("X", [4], ValueError),
        ("Y", [True], TypeError),
        ("X", [1.5], TypeError),
        ("ZI", {0, 1}, TypeError),
    ],
)
def test_bad_inputs_before_any_gate(label, targets, exception):
    for original, inject in [
        (QuantumCircuit(4), inject_qiskit),
        (stim.Circuit("I 3"), inject_stim),
    ]:
        before = original.copy()
        with pytest.raises(exception):
            inject(original, label, targets=targets)
        assert original == before


def test_steane_input_requires_explicit_block_for_reference():
    circuit = QuantumCircuit(8)
    circuit.h(0)
    circuit.cx(0, 7)
    circuit.compose(steane.encoder(), qubits=range(7), inplace=True)
    with pytest.raises(ValueError):
        inject_qiskit(circuit, "XIIIIII")
    original = Statevector.from_instruction(circuit)
    for label in pauli_errors(7, 1):
        damaged = inject_qiskit(circuit, label, targets=range(7))
        correction = steane.single_qubit_correction(steane.syndrome(label))
        repaired = inject_qiskit(damaged, correction, targets=range(7))
        assert Statevector.from_instruction(repaired).equiv(original)


def test_weight_two_syndrome_multiplicities():
    # Equal letters give the shared pattern at the XOR of the two positions.
    counts = Counter()
    for label in pauli_errors(7, 2):
        bits = steane.syndrome(label)
        counts[bits] += 1
        support = [i for i, p in enumerate(label) if p != "I"]
        i, j = support
        if label[i] == label[j]:
            k = ((i + 1) ^ (j + 1)) - 1
            assert steane.single_qubit_correction(bits) == "I" * k + label[i] + "I" * (
                6 - k
            )
        else:
            with pytest.raises(ValueError, match="no single-qubit"):
                steane.single_qubit_correction(bits)
    assert (0,) * 6 not in counts
    assert len(counts) == 63 and set(counts.values()) == {3}


def test_same_syndrome_can_hide_distinct_states(audit):
    qc, _ = audit._prepare()
    single, double = "IIXIIII", "XXIIIII"
    assert steane.syndrome(single) == steane.syndrome(double)
    a, b = [
        Statevector.from_instruction(inject_qiskit(qc, p, targets=range(7)))
        for p in (single, double)
    ]
    assert abs(a.inner(b)) < 1e-12


def test_verification_cli_is_repeatable(tmp_path, capsys):
    runpy.run_path(str(SCRIPT), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert report == json.loads(result.stdout)
    assert report["cases_by_weight"] == {"0": 1, "1": 21, "2": 189}
    assert report["distinct_syndromes_by_weight"] == {"0": 1, "1": 21, "2": 63}
    assert report["verified_states_per_backend"] == 211
    assert report["weight_two_with_single_error_syndrome"] == 63
    assert report["weight_two_without_single_error_syndrome"] == 126


@pytest.mark.parametrize(
    ("name", "reason"), [("inject_qiskit", "Qiskit"), ("inject_stim", "Stim")]
)
def test_missing_injection_rejected(audit, monkeypatch, name, reason):
    monkeypatch.setattr(audit, name, lambda circuit, *args, **kwargs: circuit.copy())
    with pytest.raises(ValueError, match=reason):
        audit.verify()


def test_incorrect_syndrome_rejected(audit, monkeypatch):
    monkeypatch.setattr(steane, "syndrome", lambda label: (1,) * 6)
    with pytest.raises(ValueError, match="disagrees"):
        audit.verify()


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        ([], "Incomplete"),
        (["IIIIIII", "IIIIIII"], "Duplicate"),
        (["XIIIIII"], "incorrect weight"),
    ],
)
def test_bad_enumerator_rejected(audit, monkeypatch, labels, reason):
    monkeypatch.setattr(audit, "pauli_errors", lambda n, w: iter(labels))
    with pytest.raises(ValueError, match=reason):
        audit.verify()
