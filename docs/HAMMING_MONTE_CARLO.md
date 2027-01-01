# Sampling errors in the Hamming [7,4,3] code

## Reproduce the experiment

From the repository root with the development environment active, run

```bash
python -m pytest -q tests/test_hamming_monte_carlo.py
python benchmarks/benchmark_hamming_monte_carlo.py --trials 1000000 --seed 42
```

The benchmark uses 11 physical flip probabilities, including 0.211 and
0.212 on either side of the analytical information-bit error crossover.
Each probability has its own random stream. The default experiment uses
11 million independent seven-bit transmissions. For an exploratory run
use `--trials 10000 --output-dir benchmark_outputs/scratch/hamming`.

## What one trial measures

Each transmitted bit flips independently with probability $p$. Encoding,
syndrome extraction and correction are ideal. The decoder flips the bit
identified by a nonzero syndrome. A correction attempt can introduce an
additional error.

Let $c$ be the encoded word, $e$ the sampled error mask and $H$ the
parity-check matrix. Since $Hc^T=0$, the receiver sees the syndrome

$$H(c \oplus e)^T = He^T.$$

The correction therefore depends only on the mask. Decoding the mask as
an error on the all-zero word gives the same residual error as sending
any other codeword and comparing the result with that word. The test
suite checks this statement for all 16 messages and all 128 masks.

Seven independent uniform draws generate each mask. The benchmark counts
the observed masks in batches, then weights the decoder outcomes by these
counts. Only after sampling does it call the exact model for comparison.

For the uncoded control, positions 3, 5, 6 and 7 supply the four independent
flips for the same message. This pairs the coded and uncoded observations.
The comparison uses equal per-bit channel noise and equal payloads. The
coded case transmits seven bits for each four-bit payload.

## Reading the results

The output directory is `benchmark_outputs/hamming/monte_carlo/`.

| File | Contents |
| --- | --- |
| `run.json` | Physical probabilities, corresponding seeds in grid order, NumPy version, trial count and batch size |
| `mask_counts.csv` | Observations for each seven-bit mask at each probability, including masks with zero observations |
| `comparison.csv` | Nine empirical metrics, exact values and signed differences (estimate minus exact) |

Read the mask column as text to preserve leading zeroes. The leftmost
digit denotes position 1. The sum of counts at each probability must equal
the number of trials at that probability.

A message fails if any decoded data bit is wrong. A failure is classified
as a miscorrection when the syndrome was nonzero and as undetected when
it was zero. Detection includes correctly repaired single-bit flips.
Data BER measures the mean fraction of four incorrect decoded bits.
Residual BER uses all seven corrected codeword positions.

For uncertainty estimates, the independent observation is one transmitted
block. Decoded bit errors within a block can be correlated. The histogram
retains the per-mask counts needed to analyze paired differences later.

At $p=0.0001$, the exact failure probability is approximately
$2.10 \times 10^{-7}$. One million trials give only 0.21 expected failures.
Observing zero failures at this point is plausible. Use the exact reference
for rare events and the analytical crossover for the boundary between
improvement and degradation. A finite sample can reverse a small difference.
