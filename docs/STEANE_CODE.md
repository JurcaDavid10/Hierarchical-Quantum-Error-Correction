# Steane [[7,1,3]] encoder and ideal recovery

The [quantum module](../src/hqec/quantum/steane.py) encodes one input
qubit into a seven-qubit block. It provides the inverse transformation
and a recovery rule for an ideal six-bit syndrome. The
[verification script](../benchmarks/verify_steane.py) checks that the
encoder preserves entanglement with an external reference, including
after each single-qubit Pauli error and its correction.

## Run the checks

Use the [project environment](../README.md#7-installation) from the
repository root. These commands do not update any archived results.

```bash
python -m pytest -q tests/test_steane.py
python benchmarks/verify_steane.py
```

The verifier reports six independent checks, a two-dimensional code
space, distance three and 22 successful Bell-pair round trips per backend.
The last count includes one error-free case and 21 nonidentity errors.

## From Hamming parity checks to quantum checks

Use the [classical parity-check matrix](../src/hqec/classical/hamming.py)
with the existing column order. Each row selects a product of X operators
and a product of Z operators. These six generators commute because each
pair of rows overlaps on an even number of positions, including a row
paired with itself. Equivalently, $HH^T=0$ over the binary field.

| H row | Physical qubits | X check | Z check |
| --- | --- | --- | --- |
| 0 | 3, 4, 5, 6 | `IIIXXXX` | `IIIZZZZ` |
| 1 | 1, 2, 5, 6 | `IXXIIXX` | `IZZIIZZ` |
| 2 | 0, 2, 4, 6 | `XIXIXIX` | `ZIZIZIZ` |

**Ordering matters.** Hamming position 1 is qubit 0. This module and Stim
write qubit 0 on the left of a Pauli string. Qiskit Pauli labels put it
on the right, so pass `Pauli(label[::-1])` for the unsigned strings above.
Both statevectors use qubit 0 as the least significant index bit when
Stim is queried with `endian="little"`.

Every independent +1 check halves the initial 128-dimensional space.
The six generators therefore leave two dimensions. The verifier checks
all $4^7=16{,}384$ Pauli strings modulo global phase. Of these, 256 commute
with all checks. After excluding the 64 stabilizer elements modulo phase,
the minimum weight of a remaining operator is three. This establishes
the distance without relying on the success of the single-error tests.

## Logical basis and phase

Let $D$ be the eight binary sums of the three rows of $H$, including
the zero sum. Use the same positive amplitudes for both basis states.

$$
|0_L\rangle=\frac{1}{\sqrt{8}}\sum_{d\in D}|d\rangle,\qquad
|1_L\rangle=X^{\otimes 7}|0_L\rangle.
$$

The X checks permute the terms in each sum. The Z checks give every
term a positive sign. The all-ones vector complements every bit and
exchanges the two sets. The logical operators $X_L=X^{\otimes 7}$ and
$Z_L=Z^{\otimes 7}$ commute with the checks and anticommute with each
other. Their phase convention gives $Y_L=iX_LZ_L=-Y^{\otimes 7}$.
The tests prepare the six logical Pauli eigenstates independently from
their signed stabilizers in Stim, so a wrong relative sign is detectable.

## What the encoder does

Put $\alpha|0\rangle+\beta|1\rangle$ on qubit 0 and initialize qubits
1 through 6 to zero. The first two controlled X operations from qubit 0
select the zero word or the representative `1000011` in qubit-first order.
This representative is the complement of the sum of rows 0 and 1 of $H$.
Three Hadamards produce equally weighted choices of three independent
rows. The remaining controlled X gates add the selected rows.

| Control | Binary contribution in qubit-first order | Source |
| --- | --- | --- |
| 1 | `1100110` | Row 1 XOR row 2 |
| 2 | `1010101` | Row 2 |
| 3 | `0001111` | Row 0 |

The resulting state is $\alpha|0_L\rangle+\beta|1_L\rangle$. The
circuit uses three Hadamards and eleven controlled X gates at depth
five before transpilation, assuming unrestricted connectivity.
The inverse returns the input to qubit 0 and resets the other six qubits
to zero for a state in the code space. Apply recovery before the inverse
when a correctable error is present.

This example checks a complex superposition and then decodes it.

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from hqec.quantum.steane import decoder, encoder, logical_state

circuit = QuantumCircuit(7)
circuit.h(0)
circuit.s(0)
original = Statevector.from_instruction(circuit)
encoded = original.evolve(encoder())
target = (logical_state(0) + 1j * logical_state(1)) / np.sqrt(2)
np.testing.assert_allclose(encoded.data, target, atol=1e-12)
assert encoded.evolve(decoder()).equiv(original)
```

## Decoding the ideal syndrome

The first three bits are outcomes of the X checks in row order, so they
locate a Z component. The last three come from the Z checks and locate
an X component. A +1 eigenvalue maps to 0 and a −1 eigenvalue maps to 1.
Read each triple as a binary integer, most significant bit first.

| Error on qubit 4 (position 5) | X checks | Z checks | Correction |
| --- | --- | --- | --- |
| None | `000` | `000` | Identity |
| X | `000` | `101` | X on qubit 4 |
| Z | `101` | `000` | Z on qubit 4 |
| Y | `101` | `101` | Y on qubit 4 |

The weight-zero and weight-one errors have 22 distinct syndromes. The
recovery function rejects the other 42, whose two nonzero triples disagree.
Even an accepted syndrome cannot certify that only one qubit was affected.
For example, X errors on qubits 0 and 1 yield the same syndrome as X on
qubit 2. Applying that correction leaves `XXXIIII`, which changes logical
zero into logical one while satisfying all checks.

## What the Bell-pair test establishes

Qubit 7 is an untouched reference entangled with the input on qubit 0.
The simulators execute the same gate schedule and compare the encoded
state against the analytical basis. For every error case the verifier
compares both simulators' check signs with the algebraic syndrome. The
recovery rule receives only the syndrome bits. The verifier compares the
entire joint state before and after the inverse, allowing global phase.
A decoder that preserves the two basis labels but loses coherence would
fail this test.

These are ideal statevector and stabilizer checks. No ancilla measures
the syndrome here. The verification assumes perfect gates and an
error-free reference. It supplies no physical noise threshold, measured
logical error rate or fault-tolerant circuit guarantee. Syndrome extraction
with explicit ancillas is the next experiment.

## References

- Andrew Steane, [Multiple Particle Interference and Quantum Error Correction](https://arxiv.org/abs/quant-ph/9601029).
- Error Correction Zoo, [Steane code](https://errorcorrectionzoo.org/c/steane), for the stabilizer tableau, basis states and encoding references.
