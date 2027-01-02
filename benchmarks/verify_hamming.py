"""Audit the saved classical Hamming study without replacing any results."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import benchmark_hamming_monte_carlo as simulation
    from . import plot_hamming as plots
else:
    import benchmark_hamming_monte_carlo as simulation
    import plot_hamming as plots


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = tuple(f"{name}.{ext}" for name in plots.FIGURES for ext in ("pdf", "png"))


def _check_files(folder, names, expected):
    # Only open paths defined by the benchmark, even for an edited manifest.
    if set(expected) != set(names):
        raise ValueError(f"Incorrect file list for {folder.name}")
    for name in names:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Checksum mismatch for {name}")


def _replay(folder, run):
    """Check the integer experiment independently of floating-point formatting."""
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        replay = simulation.run(
            target,
            trials=run["trials_per_probability"],
            seed=run["seed"],
            batch_size=run["batch_size"],
        )
        if replay["point_seeds"] != run["point_seeds"]:
            raise ValueError("Monte Carlo replay produced different point seeds")
        if (target / "mask_counts.csv").read_bytes() != (
            folder / "mask_counts.csv"
        ).read_bytes():
            raise ValueError("Monte Carlo replay produced different mask counts")


def _comparison(channel, p):
    row = channel.loc[p]
    return {
        "physical_p": p,
        "message_failure": {
            "uncoded": float(row.uncoded_message_failure),
            "coded": float(row.failure),
        },
        "data_ber": {"uncoded": p, "coded": float(row.data_ber)},
        # Successful messages contribute zero wrong bits to the overall mean.
        "mean_wrong_bits_per_failed_message": {
            "uncoded": float(4 * p / row.uncoded_message_failure),
            "coded": float(4 * row.data_ber / row.failure),
        },
    }


def verify(root: Path, *, replay: bool = False) -> dict:
    """Check the archived tables, their interpretation and the figure exports."""
    source = root / "benchmark_outputs/hamming"
    figures = root / "figures/hamming"
    manifest_file = figures / "manifest.json"
    manifest_bytes = manifest_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    _check_files(source, plots.INPUTS, manifest["source_sha256"])
    _check_files(figures, OUTPUTS, manifest["output_sha256"])

    # Reuse the exporter’s numerical checks, without calling its renderer.
    data = plots.load_results(source)
    mc = source / "monte_carlo"
    run = json.loads((mc / "run.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (source / "uncertainty/summary.json").read_text(encoding="utf-8")
    )
    expected = {
        "model": "Hamming [7,4,3] with independent flips and ideal decoding",
        "figure_count": len(plots.FIGURES),
        "png_dpi": plots.DPI,
        "ber_crossover_analytic": data.crossover,
        "source_seed": run["seed"],
        "total_trials": run["total_trials"],
        "trials_per_probability": data.trials,
        "pointwise_confidence": summary["confidence"],
        "outside_interval": summary["outside_interval"],
        "metric_intervals": len(data.intervals),
        "paired_intervals": len(data.pairs),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Inconsistent figure manifest field {key}")

    if replay:
        _replay(mc, run)
    return {
        "figure_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "verified_inputs": len(plots.INPUTS),
        "verified_exports": len(OUTPUTS),
        "exhaustive_counts": {
            name: int(data.weights[name].sum())
            for name in ("cases", "recovered", "miscorrected", "undetected")
        },
        "exact_probabilities": len(data.channel),
        "sampled_probabilities": len(run["grid"]),
        "replay": "matched" if replay else "not requested",
        **expected,
        "exact_comparisons": [_comparison(data.channel, p) for p in (0.10, 0.25)],
        "individual_references_inside": int(data.intervals.contains_exact.sum()),
        "paired_references_inside": int(data.pairs.contains_exact.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also regenerate point seeds and mask counts in temporary storage",
    )
    args = parser.parse_args()
    print(json.dumps(verify(ROOT, replay=args.replay), indent=2, allow_nan=False))
