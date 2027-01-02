# Classical Hamming [7,4,3] benchmark

**When does coding help?** With an ideal decoder and independent flips,
the Hamming code gives a lower message failure probability than uncoded
transmission for every physical flip probability strictly between 0 and
50%. The average fraction of wrong data bits is lower with coding only
below the **21.1325% crossover** in this range. Above that point and below
50%, fewer messages fail, but the failures contain more wrong bits on average.

This guide consolidates the classical study through the
[scientific figures checkpoint](https://github.com/JurcaDavid10/Hierarchical-Quantum-Error-Correction/commit/cb3871bdc23087884f960600632052c11fee7a4a).
The benchmark uses equiprobable messages and noiseless encoding, syndrome
measurement and recovery. Each of the seven transmitted bits flips
independently with probability $p$. The uncoded control sends the same
four data bits. The two schemes use different numbers of channel bits.

## 1. Follow one message through the decoder

The [codec](../src/hqec/classical/hamming.py) uses arithmetic modulo two.
The four data positions are 3, 5, 6 and 7. The parity positions are 1, 2
and 4. All positions below are one-based, starting at the left.

For a row vector $m$, the transmitted word is $c=mG$. The matrices obey
$GH^T=0$, so the syndrome of the received word $r=c\oplus e$ depends
only on the error mask $e$.

$$
G=\begin{pmatrix}
1&1&1&0&0&0&0\\
1&0&0&1&1&0&0\\
0&1&0&1&0&1&0\\
1&1&0&1&0&0&1
\end{pmatrix},
\qquad
H=\begin{pmatrix}
0&0&0&1&1&1&1\\
0&1&1&0&0&1&1\\
1&0&1&0&1&0&1
\end{pmatrix}.
$$

The columns of $H$ are the binary representations of positions 1 through
7. The decoder reads $Hr^T$ most significant bit first. For a nonzero
syndrome it flips the corresponding position. A zero syndrome leaves the
word unchanged.

Run this example from the repository root after installing the package.

```python
from hqec.classical.hamming import correct, decode, encode, syndrome

word = encode([1, 0, 1, 1])
for flips in [(), (5,), (1, 2), (1, 2, 3)]:
    received = word.copy()
    for position in flips:
        received[position - 1] ^= 1
    _, attempted = correct(received)
    print(flips, received, syndrome(received), attempted, decode(received))
```

| Flipped positions | Received | Syndrome | Decoder flips | Decoded | Outcome |
| --- | --- | --- | --- | --- | --- |
| None | `0110011` | `000` | None | `1011` | Clean |
| 5 | `0110111` | `101` | 5 | `1011` | Corrected |
| 1, 2 | `1010011` | `011` | 3 | `0011` | Miscorrected |
| 1, 2, 3 | `1000011` | `000` | None | `0011` | Undetected |

The last two rows explain why detection and recovery must be counted
separately. Two flipped parity bits can induce a decoder error on a data
bit. A third physical flip at that same data position can instead produce
a different valid codeword and a zero syndrome.

## 2. Count the cases before assigning probabilities

The [exhaustive analysis](../src/hqec/analysis/hamming.py) evaluates
$16\times 128=2{,}048$ message and mask pairs. The minimum codeword
distance is three. Each codeword has eight words within distance one,
including itself, and the 16 disjoint sets cover all 128 received words.
With at least two flips, the decoder always returns a different
codeword. Systematic encoding then implies a different data message.

| Outcome | Cases | Meaning |
| --- | ---: | --- |
| Clean | 16 | No bit changed |
| Corrected | 112 | Exactly one flip was reversed |
| Miscorrected | 1,680 | The decoder acted and returned the wrong data |
| Undetected | 240 | The syndrome was zero despite wrong data |

For weight $w$ the table contains $16\binom{7}{w}$ cases. Each contributes
$p^w(1-p)^{7-w}/16$ to its event probability. Raw counts give the correct
channel probabilities only when $p=0.5$.

[Weight table](../benchmark_outputs/hamming/exact/error_weights.csv) ·
[Weight distribution](../figures/hamming/01_error_weights.pdf) ·
[Outcome probabilities](../figures/hamming/04_error_classes.pdf)

## 3. Separate message failure from bit error rate

Let $q=1-p$. A message fails if at least one of its four decoded bits
is wrong. The Hamming decoder recovers exactly the zero-flip and
single-flip cases. Uncoded transmission succeeds when all four bits arrive
unchanged. The exact failure probabilities and their signed difference are

$$
F_c=1-q^7-7pq^6,\qquad F_u=1-q^4,
$$

$$
F_c-F_u=-p q^4(1-2p)(4-3p).
$$

All factors after the minus sign are positive for $0<p<0.5$. The coded
message therefore fails less often throughout this open interval.
For small $p$, the implementation sums failure cases directly to avoid
subtracting nearly equal numbers.

The information-bit error rate (BER) is the expected number of incorrect
data bits divided by four. Weighting the data-bit errors in the exhaustive
table gives

$$
B_c=p^2(9-26p+30p^2-12p^3),\qquad B_u=p,
$$

$$
B_c-B_u=-p q(1-2p)(1-6p+6p^2).
$$

The last factor changes sign at $p_*=(3-\sqrt{3})/6$ in the open interval
under study. The [exact benchmark](../benchmarks/benchmark_hamming_exact.py)
checks the finite sums against independent expressions at 503 values of
$p$ and compares a numerical root with the analytical one.

| Physical flips | Uncoded failure | Coded failure | Uncoded BER | Coded BER |
| ---: | ---: | ---: | ---: | ---: |
| 1% | 3.9404% | 0.2031% | 1.0000% | 0.0874% |
| 10% | 34.3900% | 14.9694% | 10.0000% | 6.6880% |
| 20% | 59.0400% | 42.3283% | 20.0000% | 19.6160% |
| 25% | 68.3594% | 55.5054% | 25.0000% | 26.1719% |
| 50% | 93.7500% | 93.7500% | 50.0000% | 50.0000% |

**Why the results diverge at 25%.** If $K$ counts wrong data bits,
successful messages contribute zero to its mean. Thus
$E[K\mid K>0]=4B/F$ when $F>0$. At 25% noise, an uncoded failure
contains **1.463** incorrect bits on average. A coded failure contains
**1.886**. The increase in errors per failure outweighs the decrease
in the number of failed messages.

[Exact rates](../benchmark_outputs/hamming/exact/channel_metrics.csv) ·
[Analytical checks](../benchmark_outputs/hamming/exact/summary.json) ·
[Message failure](../figures/hamming/02_message_failure.pdf) ·
[BER crossover](../figures/hamming/03_bit_error_rate.pdf)

## 4. Interpret the sampled experiment

The [Monte Carlo run](../benchmark_outputs/hamming/monte_carlo/run.json)
used seed 42, 11 physical probabilities and 1,000,000 transmissions per
probability. The uncoded control uses the same four data-position flips
as the coded transmission. Each block supplies one independent observation.

- At $p=0.0001$, the analytical expectation is 0.21 coded failures per
  million. Zero were observed. The one-sided 95% upper limit is about
  three failures per million.
- At $p=0.211$, the detection probability was underestimated by about
  820 parts per million. The upper endpoint of its Wilson interval fell
  about five parts per million below the exact reference.
- At 21.1% and 21.2%, the paired BER intervals both include zero. The
  exact model establishes the crossover more precisely than the sample.
- At 25%, the paired message failure difference was −12.883 percentage
  points and the paired BER difference was +1.175 percentage points.
  Both intervals exclude zero, with opposite signs.

Overall, 98 of 99 individual intervals and 22 of 22 paired intervals
contain the reference. These are pointwise 95% intervals. The counts
describe this run and cannot establish simultaneous or long-run coverage.

[Sampling method](HAMMING_MONTE_CARLO.md) ·
[Interval methods](HAMMING_UNCERTAINTY.md) ·
[Individual intervals](../benchmark_outputs/hamming/uncertainty/intervals.csv) ·
[Paired differences](../benchmark_outputs/hamming/uncertainty/paired_differences.csv) ·
[Monte Carlo errors](../figures/hamming/05_monte_carlo.pdf) ·
[Paired intervals](../figures/hamming/06_paired_differences.pdf)

## 5. Verify or reproduce the study

Follow the [installation instructions](../README.md#7-installation) and
activate the Python 3.12 environment. The quick audit reads the archived
[figure manifest](../figures/hamming/manifest.json), checks the expected
names and SHA-256 digests of nine inputs and twelve exports, validates the
tables against the model and histograms, and prints a JSON report.

```bash
python benchmarks/verify_hamming.py
```

For a full replay, run

```bash
python benchmarks/verify_hamming.py --replay
python -m pytest -q
git diff HEAD --exit-code -- benchmark_outputs/hamming/ figures/hamming/
```

The replay uses temporary storage, verifies the point seeds and compares
the integer mask histogram byte for byte. It does not redraw the figures. Numerical
checks allow relative tolerance $10^{-12}$ and absolute tolerance $10^{-15}$
for floating-point rates. Compare the reported manifest hash with the
version in Git when checking a specific revision. A checksum records file
identity. The scientific tests check the meaning of the plotted quantities.

To regenerate every stage separately, use an isolated directory under
the ignored scratch area. The following commands leave tracked results intact.

```bash
mkdir -p benchmark_outputs/scratch
work=$(mktemp -d benchmark_outputs/scratch/hamming.XXXXXX)
python benchmarks/benchmark_hamming_exact.py --output-dir "$work/exact"
python benchmarks/benchmark_hamming_monte_carlo.py \
    --trials 1000000 --seed 42 --batch-size 65536 --output-dir "$work/monte_carlo"
python benchmarks/benchmark_hamming_uncertainty.py \
    --input-dir "$work/monte_carlo" --output-dir "$work/uncertainty"
python benchmarks/plot_hamming.py --input-dir "$work" --output-dir "$work/figures"
```

Use the [figure guide](HAMMING_FIGURES.md) to read the plots. Rendering
libraries and platforms can change the bytes of a fresh PNG or PDF.
Always compare saved exports with the manifest produced alongside them.

## 6. What carries over to the Steane study

The three binary parity checks, their column order and the syndrome
convention provide a starting point for the quantum implementation.
The [matrix tests](../tests/test_hamming_matrices.py) also verify
$HH^T=0$ modulo two, the orthogonality condition for using the same rows
as commuting X and Z checks. Future experiments must separately validate
logical states, error classes and quantum recovery.

The rates here contain no phase errors, correlated channel noise, faulty
gates or noisy measurements. They cannot establish a quantum threshold,
logical qubit performance or hardware cost.
