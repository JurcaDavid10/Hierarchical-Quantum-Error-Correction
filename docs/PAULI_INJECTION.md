# Deterministic Pauli injection

The [injection functions](../src/hqec/noise/pauli.py) append a specified
pattern of physical X, Y and Z gates to a copy of a prepared circuit.
Each trial starts from the same original circuit. The functions neither
sample a noise distribution nor perform recovery.

The [Steane verification](STEANE_CODE.md) used Pauli operators on
simulator states. This milestone inserts gates into the circuits themselves,
so later syndrome extraction circuits can run after the same preparation
and errors on both backends.

## Run the experiment

From the repository root in the [project environment](../README.md#7-installation),
run

```bash
python benchmarks/verify_pauli_injection.py
python -m pytest -q tests/test_pauli_injection.py
```

The [verifier](../benchmarks/verify_pauli_injection.py) prints a JSON
summary and leaves the saved Hamming results and Steane code unchanged.

## Place a known error

A label lists one uppercase letter from `IXYZ` per target. The first
letter addresses the first target. An I leaves that wire alone without
adding a gate. The **weight** counts nonidentity positions. A Y on one
qubit has weight one even though it affects both sets of checks.

The following example adds a Y on qubit 4 after encoding the logical
zero state. The original circuits remain available for other trials.

```python
from hqec.noise.pauli import inject_qiskit, inject_stim, pauli_errors
from hqec.quantum import steane

qc = steane.encoder()
sc = steane.stim_encoder()
label = "IIIIYII"
damaged_qc = inject_qiskit(qc, label)
damaged_sc = inject_stim(sc, label)
assert steane.syndrome(label) == (1, 0, 1, 1, 0, 1)

for single in pauli_errors(7, 1):
    trial = inject_qiskit(qc, single)
    assert trial.size() == qc.size() + 1
```

Append any later extraction circuit to the returned copy. Injection occurs
after the last operation already present in the input circuit.

## Keep the reference and ancillas outside the block

With no target list, a label must cover the entire circuit, starting at
qubit 0. For a register containing other qubits, give an ordered list,
tuple or range of distinct block positions. The indices are zero-based.
In Stim, the highest wire index already present in the circuit determines
its width. Explicitly initialize any additional wires before using them.

```python
import stim
from qiskit import QuantumCircuit
from hqec.noise.pauli import inject_qiskit, inject_stim
from hqec.quantum import steane

block = range(7)
qc = QuantumCircuit(8)
qc.h(0)
qc.cx(0, 7)
qc.compose(steane.encoder(), qubits=block, inplace=True)
sc = stim.Circuit("H 0\nCX 0 7") + steane.stim_encoder()

# X on qubit 0 and Z on qubit 5. Qubit 7 remains the reference.
trial_qc = inject_qiskit(qc, "XIIIIZI", targets=block)
trial_sc = inject_stim(sc, "XIIIIZI", targets=block)
```

The API uses the same label for both backends. Direct Qiskit Pauli
operators use the reverse string convention. For example, the independent
reference operator in this eight-wire experiment is
`Pauli("I" + label[::-1])`. The leading I protects the reference qubit.

## Read the results

For weight $w$ there are $\binom{7}{w}3^w$ labels. The generator enumerates
supports in ascending combination order and assigns letters in X, Y, Z
order. It produces one label at a time. Tests cover all 16,384 labels
over weights zero through seven. The circuit experiment covers the
following 211 cases on **each** backend.

| Weight | Meaning | Circuits per backend | Distinct syndromes within weight |
| ---: | --- | ---: | ---: |
| 0 | No error | 1 | 1 |
| 1 | One Pauli on any data qubit | 21 | 21 |
| 2 | Two Paulis on different data qubits | 189 | 63 |

For each case, compare the complete eight-qubit state before recovery to
the analytical encoded Bell state acted on by the corresponding Pauli
operator. Compare up to global phase with absolute tolerances of
$10^{-12}$ for Qiskit and $10^{-6}$ for Stim. The verifier also checks
all six ideal stabilizer signs against the algebraic syndrome. The three
X checks come first, followed by the three Z checks.

### Why different errors can have the same syndrome

Consider X errors on qubits 0 and 1. Their Hamming positions are 1 and 2.
Combining the binary labels gives $001\oplus010=011$, the label of
position 3. Thus `XXIIIII` and `IIXIIII` both produce `000011`.
Their corrupted Bell states are orthogonal. Correcting both as a single X
on qubit 2 would leave a logical X in the two-error case.

Of the 189 double errors, **63** use identical Pauli letters and share a
syndrome with a single error. The **126** mixed-letter pairs have different
nonzero X and Z syndrome triples. The single-error recovery rule rejects
those triples. Each of the 63 nonzero six-bit syndromes occurs three times
among double errors. The 21 single-error syndromes are a subset, so the
table's last column cannot be summed across weights.

These counts describe the enumerated patterns. An experimental failure
probability would also require a noise distribution and a specified decoder.
Here the signs come directly from ideal simulators. The next step is to
extract checks through explicit ancilla interactions and measurements.
