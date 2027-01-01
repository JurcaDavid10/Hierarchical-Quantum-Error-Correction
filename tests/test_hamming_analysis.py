"""Validate exhaustive Hamming analysis and analytical probabilities."""

from math import comb

import pytest

from hqec.analysis.hamming import analyze_by_weight, bsc_metrics


def test_exhaustive_counts():
    """Verify all 2048 message-error combinations."""
    rows = analyze_by_weight()

    assert [r.weight for r in rows] == list(range(8))

    assert [r.cases for r in rows] == [16 * comb(7, w) for w in range(8)]

    assert [r.recovered for r in rows] == [16, 112, 0, 0, 0, 0, 0, 0]

    assert [r.miscorrected for r in rows] == [0, 0, 336, 448, 448, 336, 112, 0]

    assert [r.undetected for r in rows] == [0, 0, 0, 112, 112, 0, 0, 16]

    assert [r.residual_bits for r in rows] == [0, 0, 1008, 2128, 1792, 1344, 784, 112]

    assert [r.data_bit_errors for r in rows] == [0, 0, 576, 1216, 1024, 768, 448, 64]

    for r in rows:
        assert r.recovered + r.miscorrected + r.undetected == r.cases

        assert r.detected == (r.cases - r.undetected if r.weight else 0)

    assert sum(r.cases for r in rows) == 2048
    assert sum(r.recovered for r in rows) == 128
    assert sum(r.miscorrected for r in rows) == 1680
    assert sum(r.undetected for r in rows) == 240


@pytest.mark.parametrize(
    "p",
    [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
)
def test_channel_probabilities(p):
    """Compare exhaustive probabilities against analytical predictions."""
    result = bsc_metrics(p)

    q = 1 - p

    success = q**7 + 7 * p * q**6

    undetected = 7 * p**3 * q**4 + 7 * p**4 * q**3 + p**7

    assert result["success"] == pytest.approx(success)

    assert result["failure"] == pytest.approx(1 - success)

    assert result["undetected"] == pytest.approx(undetected)

    assert result["detected"] == pytest.approx(1 - q**7 - undetected)

    assert result["miscorrected"] == pytest.approx(1 - success - undetected)

    assert result["data_ber"] == pytest.approx(result["residual_ber"])

    assert result["success"] + result["failure"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "p",
    [-0.01, 1.01, float("nan"), float("inf")],
)
def test_invalid_probability(p):
    """Reject invalid physical error probabilities."""
    with pytest.raises(ValueError):
        bsc_metrics(p)
