"""Validate saved Hamming results and export six PNG/PDF figure pairs."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import pandas as pd

from hqec.analysis.hamming_figures import FIGURES, STYLE, Results

if __package__:
    from . import benchmark_hamming_exact as exact
    from . import benchmark_hamming_uncertainty as uncertainty
    from .benchmark_hamming_monte_carlo import GRID
else:
    import benchmark_hamming_exact as exact
    import benchmark_hamming_uncertainty as uncertainty
    from benchmark_hamming_monte_carlo import GRID

ROOT = Path(__file__).resolve().parents[1]
TABLES = (
    "exact/error_weights.csv",
    "exact/channel_metrics.csv",
    "uncertainty/intervals.csv",
    "uncertainty/paired_differences.csv",
)
INPUTS = (
    *TABLES,
    "exact/summary.json",
    "uncertainty/summary.json",
    *(f"monte_carlo/{name}" for name in uncertainty.INPUTS),
)
DPI = 300


def _hashes(folder, files):
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files
    }


def _table(source, check, name):
    """Allow floating-point roundoff, preserving all row and column checks."""
    stored = pd.read_csv(source / name)
    expected = pd.read_csv(check / name)
    try:
        pd.testing.assert_frame_equal(stored, expected, rtol=1e-12, atol=1e-15)
    except AssertionError as error:
        raise ValueError(f"Inconsistent benchmark data in {name}") from error
    return stored


def load_results(source):
    """Check all saved rows against the model and histograms without resampling."""
    run = json.loads((source / "monte_carlo/run.json").read_text(encoding="utf-8"))
    if run["grid"] != list(GRID):
        raise ValueError("Expected the Hamming Monte Carlo probability grid")
    with TemporaryDirectory() as tmp:
        check = Path(tmp)
        reference = exact.run(check / "exact")
        summary = uncertainty.run(source / "monte_carlo", check / "uncertainty")
        weights, channel, intervals, pairs = [
            _table(source, check, name) for name in TABLES
        ]

    meta = json.loads((source / "exact/summary.json").read_text(encoding="utf-8"))
    saved = json.loads(
        (source / "uncertainty/summary.json").read_text(encoding="utf-8")
    )
    if saved != summary:
        raise ValueError("Inconsistent uncertainty summary or source hashes")
    for key, value in reference.items():
        if isinstance(value, float):
            if not isclose(meta[key], value, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Incorrect exact summary value for {key}")
        elif meta[key] != value:
            raise ValueError(f"Incorrect exact summary value for {key}")

    return Results(
        weights.set_index("weight"),
        channel.set_index("physical_p"),
        meta["ber_crossover_analytic"],
        intervals,
        pairs,
        run["trials_per_probability"],
    )


def run(source: Path, output: Path) -> dict:
    """Stage complete exports before replacing any existing figures."""
    source, output = source.resolve(), output.resolve()
    if output == source or any(
        output.is_relative_to(source / subdir)
        for subdir in ("exact", "monte_carlo", "uncertainty")
    ):
        raise ValueError("Use a separate directory for the figures")
    inputs = _hashes(source, INPUTS)
    data = load_results(source)
    summary = json.loads(
        (source / "uncertainty/summary.json").read_text(encoding="utf-8")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, mpl.rc_context(STYLE):
        stage = Path(tmp)
        files = []
        for name, make_figure in FIGURES.items():
            fig = make_figure(data)
            fig.savefig(stage / f"{name}.png", dpi=DPI)
            fig.savefig(stage / f"{name}.pdf", metadata={"CreationDate": None})
            files.extend([f"{name}.png", f"{name}.pdf"])
            fig.clear()
        if _hashes(source, INPUTS) != inputs:
            raise ValueError("Benchmark inputs changed during rendering")
        manifest = {
            "model": "Hamming [7,4,3] with independent flips and ideal decoding",
            "source_sha256": inputs,
            "output_sha256": _hashes(stage, files),
            "figure_count": len(FIGURES),
            "png_dpi": DPI,
            "matplotlib_version": mpl.__version__,
            "ber_crossover_analytic": data.crossover,
            "source_seed": summary["source_seed"],
            "total_trials": summary["total_trials"],
            "trials_per_probability": data.trials,
            "pointwise_confidence": summary["confidence"],
            "outside_interval": summary["outside_interval"],
            "metric_intervals": len(data.intervals),
            "paired_intervals": len(data.pairs),
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        output.mkdir(exist_ok=True)
        for name in [*files, "manifest.json"]:
            (stage / name).replace(output / name)
        return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "benchmark_outputs/hamming"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/hamming")
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output_dir), indent=2))
