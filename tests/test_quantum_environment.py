"""Validate the quantum simulation environment and simulator agreement."""

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

import hqec
import hqec.analysis
import hqec.classical
import hqec.decoders
import hqec.noise
import hqec.quantum


def test_hqec_package_imports():
    """Verify that all HQEC subpackages are importable."""
    packages = [
        hqec,
        hqec.analysis,
        hqec.classical,
        hqec.decoders,
        hqec.noise,
        hqec.quantum,
    ]

    for package in packages:
        assert package.__file__ is not None


def build_qiskit_bell_state(error: str) -> Statevector:
    """Prepare a Bell state and inject a single-qubit Pauli error."""
    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.cx(0, 1)

    if error != "I":
        circuit.append(Pauli(error).to_instruction(), [0])

    return Statevector.from_instruction(circuit)


def build_stim_bell_state(error: str) -> stim.TableauSimulator:
    """Prepare the equivalent Bell state using Stim."""
    circuit = stim.Circuit()

    circuit.append("H", [0])
    circuit.append("CX", [0, 1])

    if error != "I":
        circuit.append(error, [0])

    simulator = stim.TableauSimulator()
    simulator.do(circuit)

    return simulator


def test_qiskit_bell_state():
    """Verify the analytical Bell state amplitudes."""
    state = build_qiskit_bell_state("I")

    expected = np.array(
        [1, 0, 0, 1],
        dtype=complex,
    ) / np.sqrt(2)

    np.testing.assert_allclose(
        state.data,
        expected,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("error", "expected_xx", "expected_zz"),
    [
        ("I", 1, 1),
        ("X", 1, -1),
        ("Z", -1, 1),
        ("Y", -1, -1),
    ],
)
def test_pauli_error_signatures(error, expected_xx, expected_zz):
    """Compare analytical and simulated stabilizer expectations."""
    qiskit_state = build_qiskit_bell_state(error)
    stim_state = build_stim_bell_state(error)

    expectations = {
        "XX": expected_xx,
        "ZZ": expected_zz,
    }

    for observable, expected in expectations.items():
        qiskit_value = qiskit_state.expectation_value(Pauli(observable))

        stim_value = stim_state.peek_observable_expectation(
            stim.PauliString(observable)
        )

        assert qiskit_value == pytest.approx(expected, abs=1e-12)
        assert stim_value == expected
        assert qiskit_value == pytest.approx(stim_value, abs=1e-12)


@pytest.mark.parametrize("error", ["I", "X", "Y", "Z"])
def test_simulator_statevector_agreement(error):
    """Compare simulator states while allowing global phase."""
    qiskit_state = build_qiskit_bell_state(error)
    stim_state = build_stim_bell_state(error)

    stim_vector = Statevector(stim_state.state_vector(endian="little"))

    assert qiskit_state.equiv(stim_vector, atol=1e-6)


def test_qubit_ordering():
    """Verify consistent little-endian qubit ordering."""
    circuit = QuantumCircuit(2)
    circuit.x(0)

    qiskit_state = Statevector.from_instruction(circuit)

    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(2)
    simulator.x(0)

    expected = np.array([0, 1, 0, 0], dtype=complex)

    np.testing.assert_allclose(
        qiskit_state.data,
        expected,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        simulator.state_vector(endian="little"),
        expected,
        atol=1e-6,
    )
