"""Exact Hamming [7,4,3] benchmarks under independent physical bit flips."""

import argparse
import csv
import json
from dataclasses import asdict
from math import comb, fsum, isclose, sqrt
from pathlib import Path

from scipy.optimize import brentq

from hqec.analysis.hamming import analyze_by_weight, bsc_metrics

GRID = sorted({i / 1000 for i in range(501)} | {0.0001, 0.0005})


def reference(p):
    """Calculate independent analytical performance predictions."""
    q = 1 - p

    weights = [comb(7, w) * p**w * q ** (7 - w) for w in range(8)]

    failure = fsum(weights[2:])

    undetected = 7 * p**3 * q**4 + 7 * p**4 * q**3 + p**7

    ber = p**2 * (9 - 26 * p + 30 * p**2 - 12 * p**3)

    return {
        "success": q**7 + 7 * p * q**6,
        "failure": failure,
        "detected": fsum(weights[1:]) - undetected,
        "miscorrected": failure - undetected,
        "undetected": undetected,
        "residual_ber": ber,
        "data_ber": ber,
    }


def write_csv(path, rows):
    """Write deterministic CSV results."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(rows)


def run(output):
    """Execute exhaustive analysis and analytical validation."""
    weights = [asdict(row) for row in analyze_by_weight()]

    channels = []
    max_error = 0.0

    for p in GRID:
        observed = bsc_metrics(p)
        expected_metrics = reference(p)

        for key, expected in expected_metrics.items():
            value = observed[key]

            max_error = max(
                max_error,
                abs(value - expected),
            )

            if not isclose(
                value,
                expected,
                rel_tol=1e-12,
                abs_tol=1e-15,
            ):
                raise ValueError(f"{p=}, {key}: {value} vs {expected}")

        # Expanded form of 1 - (1 - p)**4.
        uncoded = p * (4 - 6 * p + 4 * p**2 - p**3)

        channels.append(
            {
                "physical_p": p,
                "uncoded_message_failure": uncoded,
                **observed,
            }
        )

    # Find the nontrivial information-bit error crossover.
    root = brentq(
        lambda p: bsc_metrics(p)["data_ber"] - p,
        0.20,
        0.25,
    )

    exact = (3 - sqrt(3)) / 6

    if abs(root - exact) > 1e-12:
        raise ValueError("Unexpected bit error crossover")

    summary = {
        "model": ("Independent bit flips, uniform four-bit messages, ideal codec"),
        "cases": sum(row["cases"] for row in weights),
        "probabilities": len(channels),
        "max_absolute_error": max_error,
        "ber_crossover_numeric": root,
        "ber_crossover_analytic": exact,
    }

    output.mkdir(parents=True, exist_ok=True)

    write_csv(
        output / "error_weights.csv",
        weights,
    )

    write_csv(
        output / "channel_metrics.csv",
        channels,
    )

    (output / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_outputs/hamming/exact"),
    )

    args = parser.parse_args()

    print(
        json.dumps(
            run(args.output_dir),
            indent=2,
        )
    )
