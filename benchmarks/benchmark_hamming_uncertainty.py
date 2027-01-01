"""Calculate pointwise uncertainty using an existing Hamming Monte Carlo run."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path

from hqec.analysis.hamming import bsc_metrics
from hqec.analysis.hamming_monte_carlo import MASKS
from hqec.analysis.hamming_uncertainty import CONFIDENCE, PAIRS, intervals

ROOT = Path(__file__).resolve().parents[1] / "benchmark_outputs" / "hamming"
INPUTS = ("run.json", "mask_counts.csv", "comparison.csv")
LABELS = tuple("".join(map(str, mask)) for mask in MASKS)


def _rows(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"unexpected columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"malformed row in {path.name}")
            yield row


def _load(source):
    meta = json.loads((source / "run.json").read_text(encoding="utf-8"))
    grid = meta["grid"]
    n = meta["trials_per_probability"]
    if (
        type(n) is not int
        or n < 2
        or not grid
        or len(set(grid)) != len(grid)
        or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in grid)
        or n * len(grid) != meta["total_trials"]
    ):
        raise ValueError("invalid probability grid or trial totals in run.json")

    hist = {p: {} for p in grid}
    for row in _rows(source / "mask_counts.csv", ["physical_p", "mask", "count"]):
        p, label, count = float(row["physical_p"]), row["mask"], int(row["count"])
        if p not in hist or label in hist[p] or label not in LABELS or count < 0:
            raise ValueError(f"invalid or duplicate mask at {p=}, {label=}")
        hist[p][label] = count
    for p, bins in hist.items():
        if len(bins) != len(LABELS) or sum(bins.values()) != n:
            raise ValueError(f"incomplete histogram or incorrect total at {p=}")

    previous = {}
    fields = ["physical_p", "metric", "estimate", "exact", "difference"]
    for row in _rows(source / "comparison.csv", fields):
        key = (float(row["physical_p"]), row["metric"])
        if key in previous:
            raise ValueError(f"duplicate comparison {key}")
        previous[key] = row
    return meta, hist, previous


def _check(row, interval, exact, p, name):
    expected = {
        "estimate": interval.estimate,
        "exact": exact,
        "difference": interval.estimate - exact,
    }
    if row is None or any(
        not isclose(float(row[k]), v, rel_tol=1e-12, abs_tol=1e-15)
        for k, v in expected.items()
    ):
        raise ValueError(f"missing or inconsistent comparison at {p=}, {name=}")


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(source: Path, output: Path) -> dict:
    """Validate all inputs and regenerate the statistics without sampling."""
    if source.resolve() == output.resolve():
        raise ValueError("use a separate directory for uncertainty results")
    meta, hist, previous = _load(source)
    singles, pairs = [], []
    for p, bins in hist.items():
        marginal, paired = intervals([bins[label] for label in LABELS])
        exact = {
            "uncoded_message_failure": p * (4 - 6 * p + 4 * p**2 - p**3),
            "uncoded_ber": p,
            **bsc_metrics(p),
        }
        for name, ci in marginal.items():
            _check(previous.pop((p, name), None), ci, exact[name], p, name)
            singles.append(
                {
                    "physical_p": p,
                    "metric": name,
                    **asdict(ci),
                    "exact": exact[name],
                    "contains_exact": ci.lower <= exact[name] <= ci.upper,
                }
            )
        for name, ci in paired.items():
            control = PAIRS[name]
            delta = exact[name] - exact[control]
            direction = (
                "lower" if ci.upper < 0 else "higher" if ci.lower > 0 else "unresolved"
            )
            pairs.append(
                {
                    "physical_p": p,
                    "metric": name,
                    "control": control,
                    "estimate": ci.estimate,
                    "lower": ci.lower,
                    "upper": ci.upper,
                    "method": ci.method,
                    "exact": delta,
                    "contains_exact": ci.lower <= delta <= ci.upper,
                    "coded_error": direction,
                }
            )
    if previous:
        raise ValueError("unexpected rows in comparison.csv")

    summary = {
        "confidence": CONFIDENCE,
        "scope": "pointwise, one independent observation per transmission",
        "paired_sign": "coded minus uncoded",
        "source_sha256": {
            file: hashlib.sha256((source / file).read_bytes()).hexdigest()
            for file in INPUTS
        },
        "source_seed": meta["seed"],
        "total_trials": meta["total_trials"],
        "trials_per_probability": meta["trials_per_probability"],
        "probabilities": len(hist),
        "metric_intervals": len(singles),
        "paired_intervals": len(pairs),
        "zero_event_rows": sum(r["event_count"] == 0 for r in singles),
        "outside_interval": {
            group: [
                [r["physical_p"], r["metric"]] for r in rows if not r["contains_exact"]
            ]
            for group, rows in (("metrics", singles), ("paired", pairs))
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    _write(output / "intervals.csv", singles)
    _write(output / "paired_differences.csv", pairs)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        newline="\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "monte_carlo")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "uncertainty")
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output_dir), indent=2))
