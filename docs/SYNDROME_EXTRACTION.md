# Extracting the six-bit Steane syndrome

One [extraction round](../src/hqec/quantum/syndrome_extraction.py)
measures all six generators on the same seven data qubits. It reuses
one ancilla and records one bit per check. The data remain encoded.
The round ends before any correction.

## Run the experiment

From the repository root in the [project environment](../README.md#7-installation),
run

```bash
python benchmarks/verify_syndrome_extraction.py
python -m pytest -q tests/test_syndrome_extraction.py
```

The [verifier](../benchmarks/verify_syndrome_extraction.py) prints JSON
and leaves the archived benchmarks unchanged.

## From one check to a complete round

The [individual measurement experiment](STABILIZER_MEASUREMENT.md)
starts each check from a fresh preparation. Here check $i+1$ acts on
the data left by check $i$. Only the ancilla resets. Each check returns
0 for eigenvalue +1 and 1 for eigenvalue −1.

| Bit | Generator, q0 first | Data positions | Default Qiskit slot |
| ---: | --- | --- | --- |
| 0 | `IIIXXXX` | 3, 4, 5, 6 | c0 |
| 1 | `IXXIIXX` | 1, 2, 5, 6 | c1 |
| 2 | `XIXIXIX` | 0, 2, 4, 6 | c2 |
| 3 | `IIIZZZZ` | 3, 4, 5, 6 | c3 |
| 4 | `IZZIIZZ` | 1, 2, 5, 6 | c4 |
| 5 | `ZIZIZIZ` | 0, 2, 4, 6 | c5 |

The six generators commute. For outcome $b_i$ the data projector is
$P_i=(I+(-1)^{b_i}S_i)/2$. The round applies the product of those
projectors, with normalization on the observed branch. A Pauli error
on an encoded state leaves a simultaneous eigenstate. Each outcome is
therefore deterministic and the data retain that error. A superposition
across syndrome sectors can instead collapse into one of them.

One round adds **24 CNOTs, 6 Hadamards, 6 resets and 6 measurements**.
All 42 operations touch the same ancilla. This is the depth of the
isolated Qiskit circuit under unit operation durations. It excludes
preparation, injection, routing, feedback and hardware timing.

## Worked example with two errors

An X on q0 and a Z on q5 give the label `XIIIIZI`. The Z component at
Hamming position 6 flips the X checks according to `110`. The X
component at position 1 flips the Z checks according to `001`.
The canonical word is **110001**. Qiskit displays **100011** because
the default counts key lists c5 first. Stim lists results as measured.

```python
import stim
from qiskit import QuantumCircuit
from qiskit.providers.basic_provider import BasicSimulator
from hqec.noise.pauli import inject_qiskit, inject_stim
from hqec.quantum import steane
from hqec.quantum.syndrome_extraction import (
    extract_qiskit, extract_stim, read_qiskit, read_stim,
)

label = "XIIIIZI"
qc = QuantumCircuit(8, 6)
qc.compose(steane.encoder(), qubits=range(7), inplace=True)
sc = steane.stim_encoder() + stim.Circuit("I 7")
qc = inject_qiskit(qc, label, targets=range(7))
sc = inject_stim(sc, label, targets=range(7))

q = extract_qiskit(qc, ancilla=7)
s = extract_stim(sc, ancilla=7)
counts = BasicSimulator().run(q, shots=1, seed_simulator=42).result().get_counts()
sim = stim.TableauSimulator()
sim.do(s)
assert counts == {"100011": 1}
word = read_qiskit(next(iter(counts)))
assert word == read_stim(sim.current_measurement_record()) == (1, 1, 0, 0, 0, 1)
assert word == steane.syndrome(label)
```

Both builders return copies. Pass a seven-wire `block` in logical
position order for noncontiguous layouts. Reserve an existing ancilla
outside that block and away from any reference. Stim's `I 7` establishes
the extra wire in the example. Reset discards its previous state.

* **Qiskit.** Reserve six distinct classical destinations. Use the same
  `clbits` mapping when building and reading. The reader accepts one
  binary key, including spaces between ordinary disjoint registers
  displayed in descending global index order. For two rounds retaining
  both words, allocate twelve bits and use `range(6)` then `range(6, 12)`.
  Reusing the same slots overwrites the first word.
* **Stim.** Each round appends six entries. By default `read_stim` reads
  the last six. To read a round followed by more measurements, save
  `start = sc.num_measurements` before appending it and pass `start=start`
  to the reader. Supply a tableau record or a single unpacked sampler row.

## Verification on an encoded Bell pair

The experiment uses q0 through q6 for data, q7 for the untouched Bell
reference and q8 for the ancilla. Preparing q8 in the one state exercises
the first reset. For each [injected pattern](PAULI_INJECTION.md) the
verifier checks three independently obtained records against the
[algebraic prediction](STEANE_CODE.md).

1. Qiskit's BasicSimulator executes one complete circuit with one shot
   and seed 42. The reader converts its classical key to generator order.
2. A Qiskit statevector follows the same operations through all resets
   and measurements. Each observed outcome must have unit probability
   within absolute tolerance $10^{-12}$.
3. Stim checks that six results are predictable and runs the circuit
   on one tableau simulator. The verifier reads the measurement record.

After **each** measurement the full nine-qubit state must match the
analytical corrupted Bell state tensored with the observed ancilla
basis state, up to global phase. The absolute tolerances are $10^{-12}$
for Qiskit and $10^{-6}$ for Stim. The tests insert a relative phase
error on the reference just before the first readout and undo it just
afterward. The intermediate comparison detects this transient error
even though the final state and all six bits agree.

## Interpreting the measured words

Each backend executes 211 complete rounds, one for each of the 1, 21
and 189 patterns at weights zero, one and two. There are 1,266 state
comparisons per backend. Each check produces 104 ones. The six-bit
words cover all 64 possible syndromes.

| Patterns per word | Distinct words | Patterns | Source |
| ---: | ---: | ---: | --- |
| 1 | 1 | 1 | Identity |
| 3 | 42 | 126 | Three mixed-letter double errors |
| 4 | 21 | 84 | One single error and three same-letter double errors |

For example, `IIXIIII` and `XXIIIII` both yield `000011`. All 63
same-letter double errors share words with single errors. These
multiplicities describe the enumerated set. Probabilities depend on a
noise model.

The [tests](../tests/test_syndrome_extraction.py) also construct one
representative for every six-bit word and run two consecutive rounds
without re-encoding. A separate Hadamard on q4 prepares a superposition
of two syndrome sectors. The first round selects one word and the
second reproduces it. Neither repeat test contributes to the 211 trials.

All gates, resets and measurements are ideal. A fault on the shared
ancilla can spread through later CNOTs. This experiment establishes
syndrome extraction and makes no fault-tolerance or logical error-rate
claim. Recovery from the measured bits is the next experiment.
