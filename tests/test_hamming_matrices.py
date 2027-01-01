"""Mathematical validation of the classical Hamming [7, 4, 3] code."""

from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest

from hqec.classical.hamming import (
    CODEWORD_LENGTH,
    CORRECTION_CAPABILITY,
    DATA_INDICES,
    GENERATOR_MATRIX,
    MESSAGE_LENGTH,
    MINIMUM_DISTANCE,
    PARITY_BITS,
    PARITY_CHECK_MATRIX,
    PARITY_INDICES,
)


def all_messages():
    """Generate all possible four-bit messages."""
    return np.array(
        list(product((0, 1), repeat=MESSAGE_LENGTH)),
        dtype=np.uint8,
    )


def all_codewords():
    """Generate all possible codewords using matrix multiplication."""
    return (all_messages() @ GENERATOR_MATRIX) % 2


def test_code_parameters():
    assert CODEWORD_LENGTH == 7
    assert MESSAGE_LENGTH == 4
    assert PARITY_BITS == 3
    assert MINIMUM_DISTANCE == 3
    assert CORRECTION_CAPABILITY == 1
    assert MESSAGE_LENGTH + PARITY_BITS == CODEWORD_LENGTH


def test_matrix_dimensions():
    assert GENERATOR_MATRIX.shape == (4, 7)
    assert PARITY_CHECK_MATRIX.shape == (3, 7)


@pytest.mark.parametrize(
    "matrix",
    [GENERATOR_MATRIX, PARITY_CHECK_MATRIX],
    ids=["generator", "parity_check"],
)
def test_binary_matrix_entries(matrix):
    assert matrix.dtype == np.uint8
    assert np.all((matrix == 0) | (matrix == 1))


@pytest.mark.parametrize(
    "matrix",
    [GENERATOR_MATRIX, PARITY_CHECK_MATRIX],
    ids=["generator", "parity_check"],
)
def test_matrix_write_protection(matrix):
    assert not matrix.flags.writeable

    with pytest.raises(ValueError):
        matrix[0, 0] = 0


def test_codeword_positions():
    assert DATA_INDICES == (2, 4, 5, 6)
    assert PARITY_INDICES == (0, 1, 3)

    assert set(DATA_INDICES).isdisjoint(PARITY_INDICES)

    assert set(DATA_INDICES) | set(PARITY_INDICES) == set(range(7))


def test_generator_systematic_structure():
    data_columns = GENERATOR_MATRIX[:, DATA_INDICES]

    np.testing.assert_array_equal(
        data_columns,
        np.eye(MESSAGE_LENGTH, dtype=np.uint8),
    )


def test_generator_parity_orthogonality():
    result = (GENERATOR_MATRIX @ PARITY_CHECK_MATRIX.T) % 2

    np.testing.assert_array_equal(
        result,
        np.zeros((4, 3), dtype=np.uint8),
    )


def test_parity_check_self_orthogonality():
    """Verify the orthogonality required by the Steane CSS construction."""
    result = (PARITY_CHECK_MATRIX @ PARITY_CHECK_MATRIX.T) % 2

    np.testing.assert_array_equal(
        result,
        np.zeros((3, 3), dtype=np.uint8),
    )


def test_parity_check_column_labels():
    weights = np.array([4, 2, 1], dtype=np.uint8)

    labels = PARITY_CHECK_MATRIX.T @ weights

    np.testing.assert_array_equal(
        labels,
        np.arange(1, 8, dtype=np.uint8),
    )


def test_all_codewords_are_distinct():
    codewords = all_codewords()

    assert codewords.shape == (16, 7)
    assert len(np.unique(codewords, axis=0)) == 16


def test_all_codewords_have_zero_syndrome():
    codewords = all_codewords()

    syndromes = (codewords @ PARITY_CHECK_MATRIX.T) % 2

    np.testing.assert_array_equal(
        syndromes,
        np.zeros((16, 3), dtype=np.uint8),
    )


def test_information_bits_are_preserved():
    messages = all_messages()
    codewords = all_codewords()

    np.testing.assert_array_equal(
        codewords[:, DATA_INDICES],
        messages,
    )


def test_minimum_hamming_distance():
    codewords = all_codewords()

    distances = [
        np.count_nonzero(first ^ second) for first, second in combinations(codewords, 2)
    ]

    assert len(distances) == 120
    assert min(distances) == MINIMUM_DISTANCE


def test_codeword_weight_distribution():
    weights = all_codewords().sum(axis=1)

    distribution = Counter(int(weight) for weight in weights)

    assert distribution == {
        0: 1,
        3: 7,
        4: 7,
        7: 1,
    }
