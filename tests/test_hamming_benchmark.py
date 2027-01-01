"""Regression tests for the exact Hamming benchmark."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_hamming_exact.py"
)


def execute_benchmark(output):
    """Execute the benchmark using the active Python environment."""
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def benchmark_output(tmp_path_factory):
    """Generate an isolated benchmark dataset."""
    output = tmp_path_factory.mktemp("hamming_exact")

    execute_benchmark(output)

    return output


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_summary(output):
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def test_expected_artifacts(benchmark_output):
    files = {path.name for path in benchmark_output.iterdir()}

    assert files == {
        "error_weights.csv",
        "channel_metrics.csv",
        "summary.json",
    }


def test_benchmark_summary(benchmark_output):
    summary = load_summary(benchmark_output)

    assert summary["cases"] == 2048
    assert summary["probabilities"] == 503
    assert summary["max_absolute_error"] < 1e-12


def test_error_weight_statistics(benchmark_output):
    rows = load_csv(benchmark_output / "error_weights.csv")

    assert len(rows) == 8

    assert sum(int(r["cases"]) for r in rows) == 2048
    assert sum(int(r["recovered"]) for r in rows) == 128
    assert sum(int(r["miscorrected"]) for r in rows) == 1680
    assert sum(int(r["undetected"]) for r in rows) == 240


def test_probability_grid(benchmark_output):
    rows = load_csv(benchmark_output / "channel_metrics.csv")

    probabilities = [float(row["physical_p"]) for row in rows]

    expected = sorted({i / 1000 for i in range(501)} | {0.0001, 0.0005})

    assert probabilities == expected
    assert len(probabilities) == 503
    assert len(set(probabilities)) == 503


def test_probability_conservation(benchmark_output):
    rows = load_csv(benchmark_output / "channel_metrics.csv")

    for row in rows:
        success = float(row["success"])
        failure = float(row["failure"])

        miscorrected = float(row["miscorrected"])
        undetected = float(row["undetected"])

        assert success + failure == pytest.approx(
            1.0,
            rel=1e-12,
            abs=1e-15,
        )

        assert miscorrected + undetected == pytest.approx(
            failure,
            rel=1e-12,
            abs=1e-15,
        )


def test_low_probability_precision(benchmark_output):
    rows = load_csv(benchmark_output / "channel_metrics.csv")

    data = {float(row["physical_p"]): row for row in rows}

    undetected = float(data[0.0001]["undetected"])

    assert undetected == pytest.approx(
        6.997900209993e-12,
        rel=1e-12,
        abs=1e-24,
    )


def test_ber_crossover(benchmark_output):
    summary = load_summary(benchmark_output)

    numeric = summary["ber_crossover_numeric"]
    analytical = summary["ber_crossover_analytic"]

    assert abs(numeric - analytical) < 1e-12

    assert abs(analytical - 0.21132486540518713) < 1e-12


def test_reliability_tradeoff(benchmark_output):
    rows = load_csv(benchmark_output / "channel_metrics.csv")

    data = {float(row["physical_p"]): row for row in rows}

    assert float(data[0.20]["data_ber"]) < 0.20
    assert float(data[0.25]["data_ber"]) > 0.25

    assert float(data[0.25]["failure"]) < float(data[0.25]["uncoded_message_failure"])


def test_deterministic_exports(benchmark_output, tmp_path):
    execute_benchmark(tmp_path)

    for filename in (
        "error_weights.csv",
        "channel_metrics.csv",
        "summary.json",
    ):
        original = (benchmark_output / filename).read_bytes()
        repeated = (tmp_path / filename).read_bytes()

        assert original == repeated

        if filename.endswith(".csv"):
            assert b"\r" not in original
