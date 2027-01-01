"""Cross-check inference, checkpoint validation and deterministic exports."""

import csv
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from hqec.analysis.hamming_monte_carlo import MASKS
from hqec.analysis.hamming_uncertainty import intervals
from hqec.classical.hamming import correct, decode

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "benchmark_hamming_uncertainty.py"
SOURCE = ROOT / "benchmark_outputs" / "hamming" / "monte_carlo"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("events", [0, 1, 100, 776519, 999999, 1000000])
def test_wilson_against_scipy(events):
    n = 1_000_000
    hist = [n - events] + [0] * 126 + [events]
    marginal, _ = intervals(hist)
    ci = marginal["failure"]
    expected = binomtest(events, n).proportion_ci(method="wilson")
    assert ci.method == "wilson"
    assert ci.event_count == events
    assert (ci.lower, ci.upper) == pytest.approx(
        (expected.low, expected.high), abs=1e-14
    )
    if events == 0:
        assert ci.lower == 0
        assert (1 - ci.zero_event_upper_95) ** n == pytest.approx(0.05, abs=1e-10)
    else:
        assert ci.zero_event_upper_95 is None


def test_block_and_paired_limits_against_expanded_transmissions():
    """Build individual trial records through the original codec."""
    counts = np.arange(1, 129)
    singles, pairs = intervals(counts)
    words = []
    for mask, count in zip(MASKS, counts, strict=True):
        raw = sum(mask[i] for i in (2, 4, 5, 6))
        data = int(decode(mask).sum())
        residual = int(correct(mask)[0].sum())
        words.extend([(raw, data, residual)] * count)
    raw, data, residual = np.asarray(words).T
    n = len(words)

    for interval, values in [
        (singles["uncoded_ber"], raw / 4),
        (singles["data_ber"], data / 4),
        (singles["residual_ber"], residual / 7),
        (pairs["failure"], (data > 0).astype(int) - (raw > 0).astype(int)),
        (pairs["data_ber"], (data - raw) / 4),
    ]:
        variance = np.var(values, ddof=1)
        radius = sqrt(2 * variance * log(80) / n) + 7 * np.ptp(values) * log(80) / (
            3 * (n - 1)
        )
        assert interval.method == "empirical_bernstein"
        assert interval.estimate == pytest.approx(np.mean(values), abs=1e-14)
        assert interval.lower == pytest.approx(np.mean(values) - radius, abs=1e-14)
        assert interval.upper == pytest.approx(np.mean(values) + radius, abs=1e-14)


def test_all_zero_histogram_except_clean_mask():
    single, paired = intervals([1_000_000] + [0] * 127)
    assert single["data_ber"].lower == 0 < single["data_ber"].upper
    assert single["success"].upper == 1
    for ci in paired.values():
        assert ci.lower < 0 < ci.upper


def test_pairing_changes_uncertainty_even_with_identical_marginal_means():
    # Clean or fully flipped words always give matching failure indicators.
    same = [5000] + [0] * 126 + [5000]
    # One data flip is repaired. Two parity flips cause miscorrection.
    opposite = [0] * 128
    opposite[int("0010000", 2)] = opposite[int("1100000", 2)] = 5000
    a, paired_a = intervals(same)
    b, paired_b = intervals(opposite)
    for name in ("failure", "uncoded_message_failure"):
        assert a[name] == b[name]
    assert paired_a["failure"].estimate == paired_b["failure"].estimate == 0
    assert paired_a["failure"].upper < paired_b["failure"].upper


@pytest.mark.parametrize(
    "bad",
    [
        [0] * 128,
        [1] + [0] * 127,
        [1] * 127,
        [-1] + [4] * 127,
        [0.5] * 128,
        [True] * 128,
    ],
)
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        intervals(bad)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    directory = tmp_path_factory.mktemp("uncertainty")
    for folder in ["first", "repeat"]:
        command = [
            sys.executable,
            str(SCRIPT),
            "--input-dir",
            str(SOURCE),
            "--output-dir",
            str(directory / folder),
        ]
        subprocess.run(
            command, cwd=directory, check=True, capture_output=True, text=True
        )
    return directory


def test_repeated_exports_and_provenance(result):
    first = result / "first"
    names = {"summary.json", "intervals.csv", "paired_differences.csv"}
    assert {p.name for p in first.iterdir()} == names
    for name in names:
        content = (first / name).read_bytes()
        assert content == (result / "repeat" / name).read_bytes()
        assert b"\r" not in content
    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    assert summary["confidence"] == 0.95
    assert summary["total_trials"] == 11_000_000
    assert summary["metric_intervals"] == 99
    assert summary["paired_intervals"] == 22
    assert summary["zero_event_rows"] == 9
    for name in ("run.json", "comparison.csv", "mask_counts.csv"):
        assert (
            summary["source_sha256"][name]
            == hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        )


def test_reference_values_and_intervals(result):
    directory = result / "first"
    metrics = read_rows(directory / "intervals.csv")
    pairs = read_rows(directory / "paired_differences.csv")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    original = {
        (row["physical_p"], row["metric"]): row
        for row in read_rows(SOURCE / "comparison.csv")
    }
    assert len(metrics) == len(original) == 99
    assert len(pairs) == 22
    for group, records in (("metrics", metrics), ("paired", pairs)):
        misses = []
        for record in records:
            p, name = record["physical_p"], record["metric"]
            lo, hi = float(record["lower"]), float(record["upper"])
            assert lo <= float(record["estimate"]) <= hi
            for field in ("estimate", "exact"):
                target = float(original[p, name][field])
                if group == "paired":
                    target -= float(original[p, record["control"]][field])
                assert float(record[field]) == pytest.approx(target, abs=1e-14)
            inside = lo <= float(record["exact"]) <= hi
            assert str(inside) == record["contains_exact"]
            if not inside:
                misses.append([float(p), name])
        assert summary["outside_interval"][group] == misses


def test_checkpoint_interpretation(result):
    rows = read_rows(result / "first" / "paired_differences.csv")
    effects = {(float(r["physical_p"]), r["metric"]): r["coded_error"] for r in rows}
    assert effects[0.1, "failure"] == "lower"
    assert effects[0.211, "data_ber"] == effects[0.212, "data_ber"] == "unresolved"
    assert effects[0.25, "data_ber"] == "higher"
    assert effects[0.25, "failure"] == "lower"


@pytest.mark.parametrize(
    "file,change",
    [
        ("mask_counts.csv", "duplicate"),
        ("mask_counts.csv", "missing"),
        ("mask_counts.csv", "negative"),
        ("mask_counts.csv", "mismatch"),
        ("comparison.csv", "duplicate"),
        ("comparison.csv", "missing"),
        ("comparison.csv", "nonfinite"),
        ("comparison.csv", "unexpected"),
        ("run.json", "wrong_total"),
    ],
)
def test_invalid_inputs_stop_before_export(tmp_path, file, change):
    src = tmp_path / "input"
    shutil.copytree(SOURCE, src)
    path = src / file
    if change == "wrong_total":
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["total_trials"] += 1
        path.write_text(json.dumps(meta), encoding="utf-8")
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        if change == "duplicate":
            lines.append(lines[1])
        elif change == "missing":
            lines.pop()
        elif change == "negative":
            lines[1] = "0.0,0000000,-1"
        elif change == "mismatch":
            lines[1] = "0.0,0000000,999999"
            lines[2] = "0.0,0000001,1"
        elif change == "nonfinite":
            lines[1] = "0.0,uncoded_message_failure,nan,0,0"
        else:
            lines.append("0.0,unexpected,0,0,0")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "result"
    with pytest.raises(ValueError):
        runpy.run_path(str(SCRIPT))["run"](src, out)
    assert not out.exists()


def test_preserve_input_directory(tmp_path):
    with pytest.raises(ValueError, match="separate directory"):
        runpy.run_path(str(SCRIPT))["run"](tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())
