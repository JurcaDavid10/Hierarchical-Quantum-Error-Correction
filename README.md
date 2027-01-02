# Hierarchical Quantum Error Correction (HQEC)

HQEC studies how encoding affects information reliability and resource
cost. The completed **classical Hamming [7,4,3] benchmark** establishes
the baseline for the [Steane [[7,1,3]] implementation](docs/STEANE_CODE.md).
The quantum tests encode half of a Bell pair and recover it after each
of the 21 single-qubit Pauli errors with ideal syndrome information.

At a 25% physical flip probability, Hamming coding reduces the probability
of a wrong four-bit message from **68.36% to 55.51%**. The fraction of
incorrect data bits rises from **25.00% to 26.17%**. The remaining failed
messages contain more wrong bits on average.

![The information-bit error curves cross at 21.1325% physical noise. The signed difference changes from negative to positive.](figures/hamming/03_bit_error_rate.png)

Read the [classical benchmark guide](docs/HAMMING_BENCHMARKS.md) for a
worked decoding example, the exact comparison and the experimental limits.
The [figure guide](docs/HAMMING_FIGURES.md) explains the six plots.

### Verify the quantum code

After [installation](#7-installation), run the ideal Steane checks from
the repository root.

```bash
python benchmarks/verify_steane.py
```

Qiskit and Stim simulate the encoder and inverse. The verifier obtains
check eigenvalues from each simulator and compares the recovered joint
state with the original Bell pair. The eighth qubit is a reference
outside the code block.

### Check physical Pauli injection

```bash
python benchmarks/verify_pauli_injection.py
```

The [injection experiment](docs/PAULI_INJECTION.md) inserts physical
Pauli gates into copies of the encoded circuit. It verifies all 211
patterns of weight zero, one or two on each backend before recovery.
Of the 189 two-qubit patterns, 63 share a syndrome with a single error.

### Measure individual Steane stabilizers

```bash
python benchmarks/verify_stabilizer_measurement.py
```

The [ancilla circuits](docs/STABILIZER_MEASUREMENT.md) measure each of
the six generators on a fresh copy of each prepared state. Qiskit and
Stim each verify 1,266 readouts and the corresponding joint states of
the seven data qubits, the Bell reference and the measured ancilla.

### Extract a complete Steane syndrome

```bash
python benchmarks/verify_syndrome_extraction.py
```

The [six-bit extraction circuit](docs/SYNDROME_EXTRACTION.md) resets
and reuses one ancilla on the same encoded block. The 211 error patterns
produce all 64 possible syndromes. Both simulators check the joint state
after every measurement, including intermediate states within a round.

### Verify the classical results

```bash
python benchmarks/verify_hamming.py
```

The command checks the nine benchmark inputs and twelve figure exports,
recomputes the exact and statistical checks in temporary storage and
prints a JSON summary. Add `--replay` to repeat the 11 million transmissions
and compare all sampled mask counts. Both modes preserve the archived files.

## 1. Research motivation

Physical qubits are susceptible to errors arising from interactions
with their environment and imperfections in quantum operations.

Quantum error correction protects quantum information by encoding
logical qubits into larger collections of physical qubits.

Individual error-correcting codes have limited correction capabilities.
Hierarchical encoding provides a mechanism for extending these
capabilities through multiple levels of protection.

This project investigates the effectiveness and limitations of
concatenated quantum error-correcting codes through reproducible
computational experiments.

## 2. Research questions

The project aims to investigate the following questions.

- How does hierarchical encoding affect logical error probability?
- How does the distribution of physical errors influence recovery?
- How do decoding strategies affect correction performance?
- Under which noise conditions does additional encoding improve reliability?
- What computational and physical data-qubit overhead accompanies
  additional levels of protection?

## 3. Mathematical foundations

The investigation progresses through three principal constructions.

| Code | Parameters | Information units | Encoded units | Distance |
|---|---|---:|---:|---:|
| Classical Hamming | [7,4,3] | 4 bits | 7 bits | 3 |
| Quantum Steane | [[7,1,3]] | 1 logical qubit | 7 data qubits | 3 |
| Concatenated Steane | [[49,1,9]] | 1 logical qubit | 49 data qubits | 9 |

The classical Hamming code provides the mathematical foundation
for introducing parity-check matrices and syndrome decoding.

The Steane code extends these concepts to quantum information
through the Calderbank-Shor-Steane construction.

The concatenated Steane code introduces hierarchical protection
by encoding each outer-level qubit using an additional Steane code.

The listed data-qubit counts exclude ancillary qubits required
for syndrome extraction and other implementation-specific operations.

## 4. Planned experimental methodology

### Encoding configurations

- Unprotected quantum memory
- Single-level Steane encoding
- Two-level concatenated Steane encoding

### Error models

- Bit-flip errors
- Phase-flip errors
- Combined bit-phase errors
- Independent depolarizing noise
- Multiple simultaneous physical errors
- Selected correlated error patterns

### Decoding strategies

- Syndrome-based decoding
- Hierarchical hard-decision decoding
- Weighted hierarchical decoding

### Evaluation metrics

- Physical error probability
- Logical error probability
- Successful recovery rate
- Error correction capability
- Data-qubit overhead
- Encoding circuit depth
- Quantum gate counts
- Classical decoding time
- Simulation runtime
- Memory consumption

## 5. Technology stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NumPy | Binary matrices and numerical operations |
| SciPy | Statistical and mathematical analysis |
| Qiskit | Quantum circuit construction and validation |
| Stim | Stabilizer circuit simulation |
| Pandas | Experimental data management |
| Matplotlib | Scientific visualization |
| psutil | Computational resource monitoring |
| pytest | Automated testing |
| Ruff | Code quality and formatting |

## 6. Repository structure

```text
Hierarchical-Quantum-Error-Correction/
├── src/
│   └── hqec/
│       ├── classical/
│       ├── quantum/
│       ├── decoders/
│       ├── noise/
│       └── analysis/
├── tests/
├── benchmarks/
├── benchmark_outputs/
├── examples/
├── docs/
├── figures/
├── presentation/
├── report/
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 7. Installation

### Prerequisites

- Python 3.12
- Git

### Clone the repository

```bash
git clone https://github.com/JurcaDavid10/Hierarchical-Quantum-Error-Correction.git

cd Hierarchical-Quantum-Error-Correction
```

### Create a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### Install the development package

```bash
python -m pip install -e ".[dev]"
```

### Reproduce the recorded dependency environment

The requirements file contains pinned dependency versions from
the validated development environment.

```bash
python -m pip install -r requirements.txt

python -m pip install -e ".[dev]"

python -m pip check
```

## 8. Testing and validation

Execute the complete automated test suite.

```bash
python -m pytest -v
```

Check code quality and formatting.

```bash
python -m ruff check src tests benchmarks

python -m ruff format --check src tests benchmarks
```

### What the tests cover

The classical tests check the binary matrices, all 16 messages and all
128 error masks, analytical channel probabilities, simulation, uncertainty,
figure contents and the saved benchmark files. The simulator tests cover
Bell states, Pauli signs, qubit ordering and agreement between Qiskit
and Stim on the tested circuits. The Steane tests also check the code
distance, logical phases, syndrome order and ideal single-error recovery.

## 9. Development environment

The initial development environment was validated on Apple Silicon.

| Component | Configuration |
|---|---|
| Processor | Apple M2 |
| Architecture | ARM64 |
| Physical memory | 16 GiB |
| Operating system | macOS 27.3.1 |
| Python | 3.12.16 |
| Qiskit | 2.6.3 |
| Stim | 1.16.0 |
| NumPy | 2.6.0 |
| SciPy | 1.18.1 |
| Pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

## 10. Development roadmap

| Milestone | Objective | Status |
|---|---|---|
| 1.0 | Project initialization and environment validation | Completed |
| 2.0–2.8.8 | [Classical Hamming implementation and benchmarks](docs/HAMMING_BENCHMARKS.md) | Completed |
| 3.0 | [Steane encoder, inverse and ideal Pauli recovery](docs/STEANE_CODE.md) | Implemented |
| 4.0 | Error injection and syndrome extraction circuits | In progress |
| 4.1 | [Deterministic Pauli injection](docs/PAULI_INJECTION.md) | Implemented |
| 4.2 | [Ancilla-based stabilizer measurement](docs/STABILIZER_MEASUREMENT.md) | Implemented |
| 4.3 | [Extract all six syndrome bits in one circuit](docs/SYNDROME_EXTRACTION.md) | Implemented |
| 4.4 | Recover the encoded state using measured syndrome bits | Next |
| 5.0 | Hierarchical Steane encoding | Planned |
| 6.0 | Hierarchical decoding strategies | Planned |
| 7.0 | Experimental noise analysis | Planned |
| 8.0 | Performance and resource overhead analysis | Planned |
| 9.0 | Project-wide experiment tracking and scientific visualization | Planned |
| 10.0 | Academic report and presentation | Planned |

## 11. Reproducibility

| Reproduction step | Evidence and instructions |
| --- | --- |
| Check the classical code and analytical model | [Benchmark guide](docs/HAMMING_BENCHMARKS.md) · [Exact tables](benchmark_outputs/hamming/exact/) |
| Replay the seeded simulation | [Sampling method](docs/HAMMING_MONTE_CARLO.md) · [Mask counts and estimates](benchmark_outputs/hamming/monte_carlo/) |
| Interpret pointwise intervals | [Uncertainty methods](docs/HAMMING_UNCERTAINTY.md) · [Interval tables](benchmark_outputs/hamming/uncertainty/) |
| Inspect or reproduce the figures | [Plotting instructions](docs/HAMMING_FIGURES.md) · [PNG and PDF files](figures/hamming/) · [Checksums](figures/hamming/manifest.json) |

## 12. Scope and limitations

The Hamming reliability results describe a classical binary symmetric
channel with ideal encoding and decoding. The coded and uncoded cases
transmit seven and four bits respectively for the same payload. The
21.1325% crossover concerns the mean information-bit error rate for this
model. Quantum logical error rates, circuit noise, fault-tolerance
thresholds and hardware costs require separate experiments.

The Steane recovery baseline uses exact stabilizer eigenvalues.
The extraction experiments measure individual generators and complete
six-bit syndromes with ideal gates, resets and readout. They stop before
recovery. Feedback from measured bits and tolerance to circuit faults
remain open.

## Author

David Jurca
