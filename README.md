# Hierarchical Quantum Error Correction (HQEC)

Implementation and experimental evaluation of hierarchical quantum
error correction using concatenated Steane codes.

The project investigates how multiple levels of quantum error correction
influence logical information reliability, decoding performance and
computational resource overhead.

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
python -m ruff check src tests

python -m ruff format --check src tests
```

### Initial environment validation

The initial validation suite covers the following functionality.

- HQEC package imports
- Analytical Bell state preparation
- Pauli error signatures
- Stabilizer expectation values
- Cross-simulator statevector agreement
- Global phase equivalence
- Qubit ordering conventions

| Validation | Result |
|---|---|
| Automated tests | 11 passed |
| Dependency consistency | Passed |
| Static analysis | Passed |
| Qiskit and Stim agreement | Passed for tested circuits |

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
| 2.0 | Classical Hamming code implementation | Planned |
| 3.0 | Quantum Steane code implementation | Planned |
| 4.0 | Quantum error injection and syndrome extraction | Planned |
| 5.0 | Hierarchical Steane encoding | Planned |
| 6.0 | Hierarchical decoding strategies | Planned |
| 7.0 | Experimental noise analysis | Planned |
| 8.0 | Performance and resource overhead analysis | Planned |
| 9.0 | Experiment tracking and scientific visualization | Planned |
| 10.0 | Academic report and presentation | Planned |

## 11. Reproducibility

The project follows an incremental experimental methodology.

Each implementation milestone will include appropriate automated
correctness tests, explicit assumptions and documented limitations.

Experimental configurations, random seeds, dependency versions
and relevant computational resource measurements will be preserved
where applicable.

Deterministic validation and probabilistic experiments will be
reported separately.

## 12. Scope and limitations

The current repository establishes the development environment
and validates fundamental quantum simulation operations.

The initial scientific investigation will focus on simulated
quantum memory under explicitly defined error models.

Ideal encoding, syndrome extraction and recovery assumptions
will be identified separately from circuit-level noise models.

Quantum memory simulations alone do not establish fault-tolerant
computational thresholds or real quantum hardware performance.

Implementation-specific experimental results will be added
following independent validation.

## Author

David Jurca
