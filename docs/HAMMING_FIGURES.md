# Reading the Hamming [7,4,3] reliability figures

At a physical flip probability of 25%, coding makes whole messages more
reliable while increasing the average fraction of wrong data bits. Figures
2 and 3 explain the distinction. Figure 6 shows what the paired experiment
can resolve near the information-bit crossover.

## Reproduce the figures

Run these commands from the repository root with the development environment
active. The nine benchmark inputs are already present at commit `3fc7d6d`.

```bash
python -m pytest -q tests/test_hamming_figures.py
python benchmarks/plot_hamming.py
git diff HEAD --exit-code -- benchmark_outputs/hamming/
```

The default destination is `figures/hamming/`. Each figure has a 300 dpi
PNG (3000 × 1875 pixels) for slides and a vector PDF with embedded fonts
for print. The exporter also writes `manifest.json`. To inspect an
independent export without replacing the default figures, run

```bash
python benchmarks/plot_hamming.py --output-dir benchmark_outputs/scratch/figures
```

Use `--input-dir` to select another Hamming result directory with the same
layout and probability grids. See [the sampling procedure](HAMMING_MONTE_CARLO.md)
and [the interval methods](HAMMING_UNCERTAINTY.md) for the corresponding
benchmark commands. The plotting command never samples new transmissions.

## Figure guide

| Figure | What it measures | What to look for |
| --- | --- | --- |
| 01 · Error weights | Counts of message and error-mask pairs | All 128 cases with zero or one flip recover. Of the 1,920 failures, 1,680 involve a miscorrection and 240 go undetected. |
| 02 · Message failure | Probability that at least one of four data bits is wrong | At 10% noise, the exact probability falls from 34.39% uncoded to 14.97% coded. |
| 03 · Bit error rate | Expected fraction of incorrect information bits | The analytical crossover is 21.1325%. The second panel shows the signed gap in percentage points. |
| 04 · Error classes | Outcomes per transmission | Each transmission has one of four outcomes. Detection includes both successful corrections and miscorrections. |
| 05 · Monte Carlo | Signed errors for all 99 estimates | The outline identifies a missed pointwise interval. The sign of a cell indicates overestimation or underestimation. |
| 06 · Paired differences | Coded minus uncoded rates for 11 physical probabilities | Negative values favor coding. The enlarged third panel repeats the two data-bit intervals nearest the crossover. |

### Counts, rates and error classes

The enumeration covers 16 messages and 128 masks. Each bar in Figure 1
counts cases. For the probability curves, an individual mask of weight
$w$ has probability $p^w(1-p)^{7-w}$, and the 16 messages are equiprobable.
Treating all 2,048 cases as equally likely would describe only $p=0.5$.

Figure 4 partitions transmissions into no flips, successful correction,
miscorrection and undetected corruption. The probability of successful
correction is the detection probability minus the miscorrection probability.
Subtracting successful correction from total recovery gives the probability
of no flips. Miscorrections and undetected corruptions sum to message failure.
The percentages in the table are rounded separately.

### Why the metrics diverge

The model assumes independent bit flips and ideal encoding, syndrome
measurement and recovery. Both schemes deliver a four-bit payload over the
same per-bit channel. The coded scheme uses seven channel bits, so this
comparison does not control for bandwidth or energy.

The exact model gives the following results at $p=0.25$.

| Metric | Uncoded | Hamming | Coded minus uncoded |
| --- | ---: | ---: | ---: |
| Message failure | 68.36% | 55.51% | −12.85 percentage points |
| Information-bit error rate | 25.00% | 26.17% | +1.17 percentage points |

A failed message can contain several wrong bits. Coding reduces the
probability of any error here, but the remaining failures contain enough
wrong bits to increase the mean error fraction. The nontrivial equality
of the two bit error rates occurs at $p=(3-\sqrt{3})/6$. The marker uses
the analytical root from the exact summary. This is a classical comparison
under the stated channel model. It gives no quantum fault-tolerance threshold.

### Sampling uncertainty

The saved experiment used seed 42 and 1,000,000 transmissions at each of
11 probabilities. Each column in Figure 5 shares the same sampled blocks.
Each cell shows $10^6(\mathrm{estimate}-\mathrm{exact})$ rounded to the
nearest integer. A displayed zero may conceal a small discrepancy.
Zero observed events do not prove zero risk.

At 21.1% noise the estimated detection probability is 0.776519. It is
about 820 parts per million below the exact 0.77733940. The upper Wilson
endpoint, 0.77733441, falls short of that reference by about 5 parts per
million. These differences measure two distinct distances.

In Figure 6 the coded and uncoded observations share the data-position
flips. The bars use the saved empirical Bernstein intervals on the paired
differences. Some bars are narrower than their markers. The panels use
different horizontal scales, and rows are equally spaced categories.
The data-bit intervals at 21.1% and 21.2% both include zero. The experiment
alone cannot establish which scheme has a lower bit error rate at either
point. The analytical model supplies the crossover.

Overall, 98 of 99 individual intervals and 22 of 22 paired intervals contain
their references. These pointwise 95% intervals make no joint coverage claim.

## Validation and provenance

The exporter checks the stored exact tables against the analytical benchmark
and reconstructs the uncertainty tables from the saved mask counts in a
temporary directory. It compares all four tables and both summaries,
including the three Monte Carlo input hashes. The figures use the stored
tables. Rendering finishes in a separate directory before the exporter
rechecks the inputs and replaces the named files, with the manifest last.

The manifest records SHA-256 digests for all nine source files and twelve
figures, the rendering version, trial totals, crossover and missed references.
The tests compare repeat exports in one environment. Font libraries,
platforms and Matplotlib versions can change file bytes. Validate a local
export against its own manifest. From the repository root, run

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

output = Path("figures/hamming")
manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
for root, key, count in [
    (Path("benchmark_outputs/hamming"), "source_sha256", 9),
    (output, "output_sha256", 12),
]:
    entries = manifest[key]
    assert len(entries) == count
    for name, digest in entries.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
print("Verified 9 inputs and 12 figure files.")
PY
```
