"""Validate the sampled channel independently of its analytical reference."""

import csv
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from hqec.analysis.hamming import bsc_metrics
from hqec.analysis.hamming_monte_carlo import (
    MASKS,
    estimates,
    mask_outcomes,
    sample_masks,
)
from hqec.classical.hamming import correct, decode, encode, syndrome

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "benchmark_hamming_monte_carlo.py"


def test_mask_reduction_for_all_messages():
    """Compare every compressed outcome with full message transmission."""
    values = mask_outcomes()
    assert len(MASKS) == len(set(MASKS)) == 128
    for message in product((0, 1), repeat=4):
        sent = encode(message)
        for i, mask in enumerate(MASKS):
            received = sent ^ np.asarray(mask, dtype=np.uint8)
            corrected, _ = correct(received)
            flagged = bool(syndrome(received).any())
            errors = np.count_nonzero(decode(received) != message)
            raw = np.count_nonzero(received[[2, 4, 5, 6]] != message)
            assert values["failure"][i] == (errors > 0)
            assert values["success"][i] == (errors == 0)
            assert values["detected"][i] == flagged
            assert values["miscorrected"][i] == (errors > 0 and flagged)
            assert values["undetected"][i] == (errors > 0 and not flagged)
            assert values["data_ber"][i] == errors / 4
            assert values["residual_ber"][i] == np.count_nonzero(corrected != sent) / 7
            assert values["uncoded_ber"][i] == raw / 4
            assert values["uncoded_message_failure"][i] == (raw > 0)


def test_seven_independent_draws_in_codeword_order():
    """Replay the same RNG stream with a scalar reference."""
    rng = np.random.Generator(np.random.PCG64(102))
    expected = np.zeros(128, dtype=np.int64)
    for _ in range(997):
        bits = tuple(int(rng.random() < 0.21) for _ in range(7))
        expected[MASKS.index(bits)] += 1
    counts = sample_masks(0.21, 997, seed=102, batch_size=37)
    np.testing.assert_array_equal(counts, expected)


def test_replay_across_batch_sizes():
    original = sample_masks(0.4, 1027, seed=17, batch_size=1)
    repeated = sample_masks(0.4, 1027, seed=17)
    assert original.sum() == 1027
    np.testing.assert_array_equal(original, repeated)
    assert not np.array_equal(original, sample_masks(0.4, 1027, seed=18))


@pytest.mark.parametrize("p, index", [(0, 0), (1, 127)])
def test_extreme_channels(p, index):
    counts = sample_masks(p, 103, seed=0, batch_size=100)
    assert counts[index] == counts.sum() == 103
    row = estimates(counts)
    for key, value in bsc_metrics(p).items():
        assert row[key] == value
    assert row["uncoded_ber"] == row["uncoded_message_failure"] == p


def test_sampled_recovery_at_ten_percent():
    """A fixed-seed check against independent closed-form probabilities."""
    p = 0.1
    n = 250_000
    row = estimates(sample_masks(p, n, seed=131))
    # A message survives exactly zero or one flip.
    failure = 1 - (1 - p) ** 7 - 7 * p * (1 - p) ** 6
    # Generous sampling tolerance to catch gross implementation errors.
    tolerance = 6 * (failure * (1 - failure) / n) ** 0.5
    assert abs(row["failure"] - failure) < tolerance
    assert row["failure"] == pytest.approx(row["miscorrected"] + row["undetected"])
    assert row["failure"] + row["success"] == pytest.approx(1.0)
    assert row["data_ber"] < row["uncoded_ber"]
    assert row["failure"] < row["uncoded_message_failure"]


def test_uniform_histogram():
    # At p=1/2, every mask has the same probability.
    observed = estimates(np.ones(128, dtype=np.int64))
    for key, value in bsc_metrics(0.5).items():
        assert observed[key] == pytest.approx(value, abs=1e-14)
    assert observed["uncoded_message_failure"] == 15 / 16
    assert observed["uncoded_ber"] == 0.5


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_bad_probability(p):
    with pytest.raises(ValueError):
        sample_masks(p, 50, seed=42)


@pytest.mark.parametrize(
    "change",
    [
        {"trials": 0},
        {"trials": 1.5},
        {"trials": 2**63},
        {"batch_size": 0},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_configuration(change):
    settings = {"trials": 7, "seed": 42, "batch_size": 2}
    with pytest.raises(ValueError):
        sample_masks(0.2, **(settings | change))


@pytest.mark.parametrize(
    "counts",
    [[0] * 128, [1] * 127, [-1] + [1] * 127, [0.5] * 128, [2**62] * 128],
)
def test_bad_histogram(counts):
    with pytest.raises(ValueError):
        estimates(counts)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_exports_match_counts_and_exact_checkpoint(tmp_path):
    """Reconstruct every estimate from the CSV and compare all reference values."""
    outputs = [tmp_path / "first", tmp_path / "second"]
    for path in outputs:
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--trials",
                "10003",
                "--seed",
                "42",
                "--batch-size",
                "107",
                "--output-dir",
                str(path),
            ],
            check=True,
        )
    first, second = outputs
    for name in ("run.json", "comparison.csv", "mask_counts.csv"):
        content = (first / name).read_bytes()
        assert content == (second / name).read_bytes()
        assert b"\r" not in content

    run = json.loads((first / "run.json").read_text(encoding="utf-8"))
    grid = run["grid"]
    assert run["trials_per_probability"] == 10003
    assert run["seed"] == 42
    assert run["total_trials"] == len(grid) * 10003
    assert len(grid) == len(set(grid)) == 11
    reference = {
        float(r["physical_p"]): r
        for r in read_csv(ROOT / "benchmark_outputs/hamming/exact/channel_metrics.csv")
    }
    histograms = read_csv(first / "mask_counts.csv")
    comparisons = read_csv(first / "comparison.csv")
    assert len(histograms) == 128 * len(grid)
    assert len(comparisons) == 9 * len(grid)
    assert len(set(run["point_seeds"])) == len(grid)
    for p, seed in zip(grid, run["point_seeds"], strict=True):
        rows = [r for r in histograms if float(r["physical_p"]) == p]
        assert [r["mask"] for r in rows] == [f"{i:07b}" for i in range(128)]
        counts = [int(r["count"]) for r in rows]
        assert sum(counts) == 10003
        np.testing.assert_array_equal(counts, sample_masks(p, 10003, seed=seed))
        observed = estimates(counts)
        metrics = [r for r in comparisons if float(r["physical_p"]) == p]
        assert {r["metric"] for r in metrics} == observed.keys()
        for row in metrics:
            key = row["metric"]
            expected = p if key == "uncoded_ber" else float(reference[p][key])
            assert float(row["exact"]) == pytest.approx(expected, rel=1e-12, abs=1e-15)
            assert float(row["estimate"]) == observed[key]
            assert float(row["difference"]) == observed[key] - float(row["exact"])
