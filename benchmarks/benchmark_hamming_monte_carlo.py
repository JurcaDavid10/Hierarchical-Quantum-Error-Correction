"""Compare sampled Hamming recovery with the exact channel model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hqec.analysis.hamming import bsc_metrics
from hqec.analysis.hamming_monte_carlo import MASKS, estimates, sample_masks

GRID = (0.0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.211, 0.212, 0.25, 0.5)
DEFAULT_OUTPUT = Path("benchmark_outputs/hamming/monte_carlo")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path, *, trials: int, seed: int, batch_size: int) -> dict:
    """Use a separate reproducible random stream for each grid point."""
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    streams = np.random.SeedSequence(seed).spawn(len(GRID))
    histograms, comparisons = [], []
    point_seeds = []
    for p, stream in zip(GRID, streams, strict=True):
        point_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
        point_seeds.append(point_seed)
        counts = sample_masks(p, trials, seed=point_seed, batch_size=batch_size)
        observed = estimates(counts)
        # Exact results enter only after the estimate has been computed.
        exact = {
            "uncoded_message_failure": p * (4 - 6 * p + 4 * p**2 - p**3),
            "uncoded_ber": p,
            **bsc_metrics(p),
        }

        for mask, count in zip(MASKS, counts, strict=True):
            histograms.append(
                {
                    "physical_p": p,
                    "mask": "".join(map(str, mask)),
                    "count": int(count),
                }
            )
        for name, value in observed.items():
            comparisons.append(
                {
                    "physical_p": p,
                    "metric": name,
                    "estimate": value,
                    "exact": exact[name],
                    "difference": value - exact[name],
                }
            )

    summary = {
        "model": "Independent bit flips, ideal Hamming [7,4,3] codec",
        "control": "Uncoded bits share the four data-position flips",
        "seed": seed,
        "rng": "PCG64, one uint64 seed per SeedSequence child in grid order",
        "numpy_version": np.__version__,
        "grid": list(GRID),
        "point_seeds": point_seeds,
        "trials_per_probability": trials,
        "total_trials": len(GRID) * trials,
        "batch_size": batch_size,
        "mask_order": "Left to right, codeword positions 1 through 7",
    }

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "mask_counts.csv", histograms)
    write_csv(output / "comparison.csv", comparisons)
    (output / "run.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials", type=int, default=1_000_000, help="Trials per probability"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = run(
        args.output_dir, trials=args.trials, seed=args.seed, batch_size=args.batch_size
    )
    print(json.dumps(summary, indent=2))
