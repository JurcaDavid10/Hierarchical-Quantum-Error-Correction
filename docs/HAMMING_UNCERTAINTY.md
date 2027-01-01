# How reliable are the sampled Hamming results?

The experiment at commit 4689685 contains 11 separate sets of one million
independent transmissions. This analysis reads those counts directly. It
measures sampling uncertainty under independent bit flips and an ideal
codec. It does not account for model error or noisy physical gates.

## Reproduce the analysis

From the repository root with the development environment active, run

```bash
python -m pytest -q tests/test_hamming_uncertainty.py
python benchmarks/benchmark_hamming_uncertainty.py
```

The default input and output directories are under
`benchmark_outputs/hamming/`. The benchmark reads the three files in
`monte_carlo/` and creates the following files in `uncertainty/`.

| File | What to look for |
| --- | --- |
| `intervals.csv` | Nine metrics per probability with the estimate, two-sided limits, method and exact value |
| `paired_differences.csv` | Coded minus uncoded differences in message failure and information-bit error rates |
| `summary.json` | Input checksums, trial totals and any exact values outside their intervals |

To analyze another saved run, specify both `--input-dir` and
`--output-dir`. The input must follow the Monte Carlo benchmark's format.
The analysis validates mask labels and totals, reconstructs the estimates
and checks every stored comparison against the exact channel model.
Input checksums identify the files used. Identical counts can produce
minor last-digit differences in floating-point exports across platforms.

## Reading an interval

Each interval applies to one metric at one fixed physical flip probability.
These are pointwise 95% intervals. They provide no simultaneous 95% guarantee
over the full table. Several metrics share the same transmissions. Counting
how many intervals contain their exact references in this one run does not
estimate the long-run coverage of the methods.

### Binary outcomes

For six events, each block supplies one yes-or-no outcome. The events are
uncoded message failure, success, failure, detection, miscorrection and
undetected corruption. We report two-sided Wilson score intervals with
nominal 95% coverage [1]. If the event count is zero we also give a separate
one-sided exact 95% upper limit [2]. For $n$ independent trials this solves
$(1-U)^n=0.05$, so $U=1-0.05^{1/n}$.

At $p=0.0001$, no coded message failed in a million transmissions.
The one-sided upper limit is about 3 failures per million. The analytical
rate of 0.21 failures per million is compatible with this result.
The separate two-sided Wilson upper endpoint is about 3.84 per million.

### Bit-error rates and paired comparisons

One trial contributes the fraction of erroneous bits within a block.
The raw and decoded message fractions use four positions. The residual
codeword fraction uses seven. The statistical sample size is the number
of independent blocks, since errors within a decoded block may be correlated.

The uncoded control uses the same four data flips as the coded block.
For each mask we subtract the uncoded result from the coded result before
computing the sample variance. The failure difference takes values in
$[-1,1]$. The data bit-error rate difference lies in $[-1/4,1/4]$ because
the decoder changes at most one data bit. A negative mean favors coding.

We use a conservative empirical Bernstein interval [3] for each bounded
mean. If mask $i$ has count $c_i$ and outcome $x_i$, then $n=\sum_i c_i$,
$\bar x=\sum_i c_i x_i/n$ and $s^2=\sum_i c_i(x_i-\bar x)^2/(n-1)$.
Apply Theorem 4 to the rescaled outcome and its complement, assigning
0.025 to each tail. With $t=\log(4/0.05)$ and possible outcomes in $[a,b]$,
the two-sided radius in the original units is

$$
r=\sqrt{\frac{2s^2t}{n}}+\frac{7(b-a)t}{3(n-1)}.
$$

Intersect $[\bar x-r,\bar x+r]$ with $[a,b]$. The range includes all
128 possible masks, even those with zero observations. The interval
retains a positive width when every sampled outcome is identical.
The paired export labels the coded error rate as lower or higher only
when the entire interval lies on the corresponding side of zero.

## What the checkpoint shows

All differences and limits below are in percentage points. Multiply the
probability differences in the CSV by 100 to obtain these units.

| Physical flips | Coded minus uncoded metric | Estimate | 95% interval |
| ---: | --- | ---: | ---: |
| 10% | Message failure | −19.430 | [−19.562, −19.298] |
| 21.1% | Data bit errors | −0.017 | [−0.067, +0.033] |
| 21.2% | Data bit errors | +0.025 | [−0.025, +0.075] |
| 25% | Message failure | −12.883 | [−13.021, −12.745] |
| 25% | Data bit errors | +1.175 | [+1.124, +1.226] |

At 25% noise, fewer messages fail with coding, yet the average fraction
of wrong data bits increases. At 21.1% and 21.2% noise, both paired
bit-error intervals include zero. Use the exact analytical crossover
near 21.1325% when describing where the mean bit-error advantage changes sign.

The detection interval at $p=0.211$ ends at 0.77733441. The exact detection
probability is 0.77733940. This is the only missed reference among the
99 individual intervals. All 22 paired intervals contain their references.

## Method references

1. [NIST, confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).
2. [NIST, exact binomial confidence limits](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm).
3. [Maurer and Pontil (2009), Empirical Bernstein Bounds and Sample Variance Penalization, Theorem 4](https://arxiv.org/pdf/0907.3740).
