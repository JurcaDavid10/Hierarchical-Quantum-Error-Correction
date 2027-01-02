# Measuring one Steane stabilizer

An ancilla interacts with four of the seven data qubits and supplies
one classical bit. For a generator $S$, the bit $b$ identifies the
eigenvalue $(-1)^b$. A **zero** means +1 and a **one** means −1.
Either result is compatible with many errors.

The [Pauli injection experiment](PAULI_INJECTION.md) inspected ideal
stabilizer signs. Here the [circuits](../src/hqec/quantum/stabilizer_measurement.py)
obtain the bit through gates and a measurement. The algebraic syndrome
serves as an independent prediction for the [verifier](../benchmarks/verify_stabilizer_measurement.py).

## Run the experiment

From the repository root in the [project environment](../README.md#7-installation),
run

```bash
python benchmarks/verify_stabilizer_measurement.py
python -m pytest -q tests/test_stabilizer_measurement.py
```

The verifier prints JSON. It uses Qiskit's built-in BasicSimulator,
Statevector and Stim. It writes no benchmark files.

## Choose a generator

Check indices follow the [Steane conventions](STEANE_CODE.md).
The first label character addresses the first member of the data block.

| Index | Generator | Data positions | An odd number of these errors on the support gives 1 |
| ---: | --- | --- | --- |
| 0 | `IIIXXXX` | 3, 4, 5, 6 | Y or Z |
| 1 | `IXXIIXX` | 1, 2, 5, 6 | Y or Z |
| 2 | `XIXIXIX` | 0, 2, 4, 6 | Y or Z |
| 3 | `IIIZZZZ` | 3, 4, 5, 6 | X or Y |
| 4 | `IZZIIZZ` | 1, 2, 5, 6 | X or Y |
| 5 | `ZIZIZIZ` | 0, 2, 4, 6 | X or Y |

For an encoded input with a Pauli error, each anticommuting factor
changes the sign. Two such changes cancel. For example, a Z on qubit 4
flips check 0. Adding another Z on qubit 5 restores its original sign.

Both circuits reset the ancilla to $|0\\rangle$ and measure it in the Z
basis at the end. Only the ancilla is measured.

* **X generator.** Apply H to the ancilla. Use it as the control of
  four CNOTs, one per supported data qubit. Apply H to the ancilla again.
  The two ancilla branches apply either the identity or $S$ to the data.
  The second H converts their relative sign into the readout bit.
* **Z generator.** Use the four supported data qubits as controls, each
  targeting the same ancilla. The ancilla records their computational
  basis parity.

## Example with a known error

This example uses seven data wires and one spare wire. A Z error on
qubit 4 gives a deterministic one for the first X generator.

```python
import stim
from qiskit import QuantumCircuit
from qiskit.providers.basic_provider import BasicSimulator
from hqec.noise.pauli import inject_qiskit, inject_stim
from hqec.quantum import steane
from hqec.quantum.stabilizer_measurement import measure_qiskit, measure_stim

block = range(7)
qc = QuantumCircuit(8, 1)
qc.compose(steane.encoder(), qubits=block, inplace=True)
sc = steane.stim_encoder() + stim.Circuit("I 7")
qc = inject_qiskit(qc, "IIIIZII", targets=block)
sc = inject_stim(sc, "IIIIZII", targets=block)

q = measure_qiskit(qc, 0, ancilla=7, clbit=0)
s = measure_stim(sc, 0, ancilla=7)
assert BasicSimulator().run(q, shots=1).result().get_counts() == {"1": 1}
simulator = stim.TableauSimulator()
simulator.do(s)
assert simulator.current_measurement_record() == [True]
```

Each function returns a copy. The optional `block` argument maps the
seven positions to distinct wires in the given order, defaulting to
`range(7)`. All wires must already lie within the circuit width.
In Stim, `I 7` establishes the eighth wire in this example.
Reserve a disposable ancilla outside the block. The caller must keep
any reference or other valuable state off this wire because reset
discards its prior state. Qiskit overwrites the requested classical bit.
Stim appends one outcome to its measurement record.

## What happens to the state

For an arbitrary pure input $|\\psi\\rangle$, outcome $b$ selects the
unnormalized state $P_b|\\psi\\rangle$ with probability equal to its
squared norm, where

$$
P_b = \\frac{I+(-1)^b S}{2}.
$$

An eigenstate gives a definite result and survives the measurement.
A superposition of the two eigenspaces generally changes. The
[tests](../tests/test_stabilizer_measurement.py) extract both
$128 \\times 128$ operators from the gate matrices on each backend and
compare them with these projectors for all six generators. They also
measure `IIIXXXX` on seven unencoded zeroes. The first outcome has
equal probabilities, and repeating that check returns the same bit.

## Bell-pair verification

The verifier reserves qubits 0 through 6 for the data, 7 for an
untouched Bell reference and 8 for the ancilla. It prepares the ancilla
in $|1\\rangle$ to exercise the reset. Each generator starts from a
fresh copy of the encoded Bell circuit with the specified error $E$
on the data. The expected data and reference state after measurement is

$$
(E \\otimes I_R)
\\frac{|0_L\\rangle|0\\rangle_R + |1_L\\rangle|1\\rangle_R}{\\sqrt{2}}.
$$

The error remains present. The verifier compares the entire state,
including the measured ancilla $|b\\rangle$, up to global phase.
A change to the relative logical phase can fail this comparison even
when the classical bit is correct.

* Qiskit executes the circuit with one shot and simulator seed 42.
  A separate statevector calculation checks unit probability for the
  predicted bit, measures the ancilla and verifies the collapsed
  state with absolute tolerance $10^{-12}$.
* Stim checks that one measurement is predictable, executes the
  circuit and compares its actual record and little-endian statevector
  to the prediction. The state tolerance is $10^{-6}$.

| Error weight | Patterns | Trials per backend | Zeroes | Ones |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 6 | 6 | 0 |
| 1 | 21 | 126 | 78 | 48 |
| 2 | 189 | 1,134 | 558 | 576 |
| **Total** | **211** | **1,266** | **642** | **624** |

Each generator gives 8 ones among the single errors. There are four
supported positions and two anticommuting letters per position. For a
double error to flip the sign, the other error must commute. It has
nine choices outside the support and three on the remaining supported
positions. This gives $8(9+3)=96$ double errors and 104 ones overall
per generator. The totals count patterns under enumeration. A physical
error probability would require a noise model.

## Limits

These trials verify ideal individual measurements. They do not execute
all six checks on the same input or apply feedback. With a bare ancilla,
a fault between CNOTs can propagate to several data qubits. For example,
an X on the control ancilla of an X check propagates to subsequent
targets. This experiment provides no fault-tolerance guarantee.
