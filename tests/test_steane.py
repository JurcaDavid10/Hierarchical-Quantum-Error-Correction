"""Steane CSS, phase conventions, encoder action and ideal recovery."""

import json
import runpy
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli, Statevector

from hqec.classical.hamming import encode
from hqec.quantum import steane as code

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/verify_steane.py"


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import verify_steane
    return verify_steane


def test_checks_and_logical_algebra():
    assert code.STABILIZERS == (
        "IIIXXXX",
        "IXXIIXX",
        "XIXIXIX",
        "IIIZZZZ",
        "IZZIIZZ",
        "ZIZIZIZ",
    )
    checks = [Pauli(p[::-1]) for p in code.STABILIZERS]
    x, z = Pauli(code.LOGICAL_X), Pauli(code.LOGICAL_Z)
    assert all(a.commutes(b) for a, b in product(checks, checks + [x, z]))
    assert not x.commutes(z)
    assert (code.N, code.K, code.DISTANCE) == (7, 1, 3)


@pytest.mark.parametrize("bit", [0, 1])
def test_logical_basis_is_hamming_parity_class(bit):
    # Independent reference from G instead of the row span of H.
    expected = np.zeros(128)
    for message in product((0, 1), repeat=4):
        word = encode(message)
        if int(word.sum()) % 2 == bit:
            expected[sum(int(b) << i for i, b in enumerate(word))] = 1 / np.sqrt(8)
    assert np.count_nonzero(expected) == 8
    np.testing.assert_allclose(code.logical_state(bit), expected, atol=1e-14)
    v = Statevector(expected)
    for label in code.STABILIZERS:
        assert v.expectation_value(Pauli(label[::-1])) == pytest.approx(1)
    np.testing.assert_allclose(
        v.evolve(Pauli(code.LOGICAL_X)).data, code.logical_state(1 - bit)
    )
    np.testing.assert_allclose(
        v.evolve(Pauli(code.LOGICAL_Z)).data, (-1) ** bit * expected
    )


@pytest.mark.parametrize("bad", [True, -1, 2, 0.0, "1", None])
def test_invalid_logical_state(bad):
    with pytest.raises(ValueError, match="basis"):
        code.logical_state(bad)


def test_unitary_inverse_and_resources():
    encoder = code.encoder()
    assert encoder.num_qubits == 7 and encoder.num_clbits == 0
    assert encoder.count_ops() == {"h": 3, "cx": 11}
    assert encoder.depth() == 5
    matrix = Operator(encoder.compose(code.decoder())).data
    np.testing.assert_allclose(matrix, np.eye(128), atol=1e-13)
    stim_c = code.stim_encoder()
    assert stim.Tableau.from_circuit(stim_c + stim_c.inverse()) == stim.Tableau(7)


@pytest.mark.parametrize(
    "a,b", [(1, 0), (0, 1), (1, 1), (1, -1), (1, 1j), (1, -1j), (2, 1 + 2j)]
)
def test_encoding_preserves_relative_phase(a, b):
    amplitudes = np.array([a, b], dtype=complex)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(128, dtype=complex)
    initial[:2] = amplitudes
    actual = Statevector(initial).evolve(code.encoder())
    expected = amplitudes[0] * code.logical_state(0) + amplitudes[
        1
    ] * code.logical_state(1)
    np.testing.assert_allclose(actual.data, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(actual.evolve(code.decoder()).data, initial, atol=1e-13)


@pytest.mark.parametrize("basis,sign", list(product("XYZ", [1, -1])))
def test_encoder_against_independently_specified_stim_stabilizers(basis, sign):
    # For seven physical qubits i X_L Z_L = -Y tensor 7.
    logical = stim.PauliString(basis * 7)
    logical.sign = -sign if basis == "Y" else sign
    ref = stim.TableauSimulator()
    ref.set_state_from_stabilizers(
        [stim.PauliString(s) for s in code.STABILIZERS] + [logical]
    )
    sim = stim.TableauSimulator()
    if sign < 0:
        sim.x(0)
    if basis != "Z":
        sim.h(0)
    if basis == "Y":
        sim.s(0)
    sim.do(code.stim_encoder())
    assert sim.canonical_stabilizers() == ref.canonical_stabilizers()


@pytest.mark.parametrize("qubit,letter", list(product(range(7), "XYZ")))
def test_position_order_and_pauli_recovery(qubit, letter):
    label = "I" * qubit + letter + "I" * (6 - qubit)
    column = tuple(map(int, f"{qubit + 1:03b}"))
    zero = (0, 0, 0)
    expected = (column if letter in "ZY" else zero) + (
        column if letter in "XY" else zero
    )
    assert code.syndrome(label) == expected
    assert code.single_qubit_correction(expected) == label
    check = QuantumCircuit(7)
    getattr(check, letter.lower())(qubit)
    np.testing.assert_array_equal(Operator(check).data, Pauli(label[::-1]).to_matrix())


@pytest.mark.parametrize("error", ["", "I" * 6, "X" * 8, "IIIIIAI", "iiiiiii", None])
def test_invalid_pauli(error):
    with pytest.raises(ValueError, match="seven"):
        code.syndrome(error)


@pytest.mark.parametrize("bits", [(1,) * 5, (0,) * 7, (2,) * 6, (0.5,) * 6, "000000"])
def test_invalid_bits(bits):
    with pytest.raises(ValueError, match="six"):
        code.single_qubit_correction(bits)


def test_full_syndrome_domain():
    accepted = set()
    for bits in product((0, 1), repeat=6):
        if any(bits[:3]) and any(bits[3:]) and bits[:3] != bits[3:]:
            with pytest.raises(ValueError, match="single-qubit"):
                code.single_qubit_correction(bits)
        else:
            correction = code.single_qubit_correction(bits)
            assert code.syndrome(correction) == bits
            accepted.add(correction)
    assert len(accepted) == 22 and "I" * 7 in accepted


def test_two_flips_can_cause_a_logical_error():
    error = "XXIIIII"
    recovery = code.single_qubit_correction(code.syndrome(error))
    assert recovery == "IIXIIII"
    start = Statevector(code.logical_state(0))
    result = start.evolve(Pauli(error[::-1])).evolve(Pauli(recovery[::-1]))
    assert result.equiv(code.logical_state(1))
    assert code.syndrome("XXXIIII") == (0,) * 6


def test_all_pauli_checks_and_bell_round_trips(audit):
    report = audit.verify()
    assert report["stabilizer_elements"] == 64
    assert report["code_space_dimension"] == 2
    assert report["paulis_modulo_phase"] == 16384
    assert report["commuting_paulis_modulo_phase"] == 256
    assert report["distance"] == 3
    assert report["distinct_syndromes_including_identity"] == 22
    assert report["single_qubit_paulis"] == 21
    assert report["bell_round_trips_per_backend"] == 22


def test_cli_runs_outside_repository(tmp_path, monkeypatch, capsys):
    run = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=True,
        text=True,
        capture_output=True,
        cwd=tmp_path,
    )
    monkeypatch.syspath_prepend(SCRIPT.parent)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == json.loads(run.stdout)


@pytest.mark.parametrize(
    "last,reason", [("ZIIIIII", "Noncommuting"), ("IIIXXXX", "independent")]
)
def test_bad_checks_rejected(audit, monkeypatch, last, reason):
    monkeypatch.setattr(audit, "CHECKS", (*audit.CHECKS[:-1], stim.PauliString(last)))
    with pytest.raises(ValueError, match=reason):
        audit.code_parameters()


def test_wrong_distance_rejected(audit, monkeypatch):
    monkeypatch.setattr(code, "DISTANCE", 4)
    with pytest.raises(ValueError, match="distance"):
        audit.code_parameters()


@pytest.mark.parametrize("backend", ["Stim", "Qiskit"])
def test_reference_detects_wrong_state(audit, backend):
    target = Statevector.from_label("0")
    sim = stim.TableauSimulator()
    sim.set_num_qubits(1)
    if backend == "Stim":
        sim.x(0)
    state = target if backend == "Stim" else Statevector.from_label("1")
    with pytest.raises(ValueError, match=backend):
        audit._check_state(state, sim, target, "test")


def test_repeated_error_rejected(audit, monkeypatch):
    monkeypatch.setattr(audit, "_errors", lambda: ["IIIIIII"] * 2)
    with pytest.raises(ValueError, match="repeated"):
        audit.verify()


def test_nonstabilizer_observable_rejected(audit, monkeypatch):
    monkeypatch.setattr(audit, "code_parameters", dict)
    monkeypatch.setattr(audit, "CHECKS", (stim.PauliString("XIIIIII"),))
    with pytest.raises(ValueError, match="Indeterminate"):
        audit.verify()


def test_opposite_check_sign_rejected(audit, monkeypatch):
    monkeypatch.setattr(audit, "CHECKS", (-audit.CHECKS[0], *audit.CHECKS[1:]))
    with pytest.raises(ValueError, match="disagreement"):
        audit.verify()
