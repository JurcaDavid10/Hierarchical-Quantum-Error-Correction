"""Exhaustive validation of classical Hamming encoding and decoding."""

from itertools import product

import numpy as np
import pytest

from hqec.classical.hamming import correct, decode, encode, syndrome


def test_encoder_against_parity_equations():
    """Validate encoding using independently specified parity equations."""
    for message in product((0, 1), repeat=4):
        a, b, c, d = message

        expected = [
            a ^ b ^ d,
            a ^ c ^ d,
            a,
            b ^ c ^ d,
            b,
            c,
            d,
        ]

        np.testing.assert_array_equal(
            encode(message),
            expected,
        )


def test_known_encoding_example():
    message = [1, 0, 1, 1]
    expected = [0, 1, 1, 0, 0, 1, 1]

    np.testing.assert_array_equal(encode(message), expected)


def test_known_single_error_example():
    received = [0, 1, 1, 0, 1, 1, 1]

    candidate, position = correct(received)

    assert position == 5
    assert syndrome(received).tolist() == [1, 0, 1]
    assert candidate.tolist() == [0, 1, 1, 0, 0, 1, 1]
    assert decode(received).tolist() == [1, 0, 1, 1]


def test_all_messages_and_error_masks():
    """Validate every message against all 128 error patterns."""
    combinations_checked = 0

    for message in product((0, 1), repeat=4):
        word = encode(message)

        for mask in product((0, 1), repeat=7):
            received = word ^ np.array(mask, dtype=np.uint8)
            original = received.copy()

            label = f"message={message}, mask={mask}"

            # Independent reference using one-based error positions.
            index = 0

            for i, bit in enumerate(mask, start=1):
                if bit:
                    index ^= i

            expected = [int(bit) for bit in f"{index:03b}"]

            candidate, position = correct(received)
            data = decode(received)

            assert syndrome(received).tolist() == expected, label
            assert position == (index or None), label

            # Input must remain unchanged.
            assert np.array_equal(received, original), label

            # Every decoder output must be a valid codeword.
            assert not syndrome(candidate).any(), label

            # The decoder performs at most one bit flip.
            assert np.count_nonzero(candidate ^ received) == int(index != 0), label

            # Standard Hamming decoding succeeds exactly when
            # zero or one physical error is present.
            recovered = sum(mask) <= 1

            assert np.array_equal(candidate, word) == recovered, label
            assert np.array_equal(data, message) == recovered, label

            combinations_checked += 1

    assert combinations_checked == 2048


def test_two_flips_can_produce_a_wrong_valid_codeword():
    """Demonstrate miscorrection following a double-bit error."""
    received = [1, 1, 0, 0, 0, 0, 0]

    candidate, position = correct(received)

    assert position == 3
    assert candidate.tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert syndrome(candidate).tolist() == [0, 0, 0]
    assert decode(received).tolist() == [1, 0, 0, 0]


def test_undetected_three_bit_error():
    """Demonstrate an error pattern that is itself a codeword."""
    received = [1, 1, 1, 0, 0, 0, 0]

    candidate, position = correct(received)

    assert position is None
    assert syndrome(received).tolist() == [0, 0, 0]
    assert candidate.tolist() == received
    assert decode(received).tolist() == [1, 0, 0, 0]


@pytest.mark.parametrize(
    ("function", "values"),
    [
        (encode, [1, 0, 1]),
        (encode, [0, 0, 0, 256]),
        (encode, [0, 0, 0, 0.5]),
        (syndrome, [[0] * 7]),
        (correct, [0] * 6 + [-1]),
        (decode, [0] * 8),
    ],
)
def test_invalid_inputs(function, values):
    with pytest.raises(ValueError):
        function(values)
