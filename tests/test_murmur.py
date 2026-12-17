"""Differential test of the vectorized hash against RedisBloom's own C code.

The oracle binary links deps/murmur2/MurmurHash2.c straight out of the pinned
v2.4.3 tree, so this compares against the real implementation rather than a
second transcription of it.
"""

import os
import subprocess

import numpy as np
import pytest

from dataportraits.bfmmap.murmur import SEED, hash_pair, hash_pair_array, murmur64a

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "cref", "murmur_ref")


def c_hash_pair(keys):
    """Run the C oracle over ``keys``, returning ``(a, b)`` uint64 arrays."""
    payload = "".join(k.hex() + "\n" for k in keys)
    out = subprocess.run(
        [ORACLE], input=payload, capture_output=True, text=True, check=True
    ).stdout.split()
    values = [int(tok, 16) for tok in out]
    return (
        np.array(values[0::2], dtype=np.uint64),
        np.array(values[1::2], dtype=np.uint64),
    )


pytestmark = pytest.mark.skipif(
    not os.path.exists(ORACLE), reason="C oracle not built: gcc -O2 -o tests/cref/murmur_ref tests/cref/murmur_ref.c RedisBloom/deps/murmur2/MurmurHash2.c -IRedisBloom/deps/murmur2"
)


def test_known_vectors():
    a, b = hash_pair([b"hello world", b"abc"])
    assert a[0] == 0xBAE8FB35317ACDE1
    assert b[0] == 0xA5C3078260D44436
    assert a[1] == 0xCA52F3863690CD7B
    assert b[1] == 0x492E507DC7CE3D23


@pytest.mark.parametrize("length", list(range(0, 34)) + [50, 64, 100, 255])
def test_matches_c_for_every_length(length):
    """Every length mod 8 exercises a different tail path in the C switch."""
    rng = np.random.default_rng(length)
    keys = [rng.integers(0, 256, length, dtype=np.uint8).tobytes() for _ in range(64)]

    a, b = hash_pair(keys) if length else (None, None)
    if length == 0:
        # b"".join of empty keys cannot be reshaped; go through the array API.
        buf = np.empty((64, 0), dtype=np.uint8)
        a, b = hash_pair_array(buf)

    ca, cb = c_hash_pair(keys)
    assert np.array_equal(a, ca), f"hash a mismatch at length {length}"
    assert np.array_equal(b, cb), f"hash b mismatch at length {length}"


def test_mixed_lengths_grouped_correctly():
    """Ragged batches must group by length without scrambling the output order."""
    rng = np.random.default_rng(7)
    lengths = rng.integers(1, 40, 500)
    keys = [rng.integers(0, 256, n, dtype=np.uint8).tobytes() for n in lengths]

    a, b = hash_pair(keys)
    ca, cb = c_hash_pair(keys)
    assert np.array_equal(a, ca)
    assert np.array_equal(b, cb)


def test_ascii_ngrams_like_dataportraits():
    """The real workload: fixed-width ASCII character n-grams."""
    text = (
        "A Bloom filter is a space-efficient probabilistic data structure, "
        "conceived by Burton Howard Bloom in 1970."
    )
    for width in (25, 50):
        keys = [text[i : i + width].encode() for i in range(len(text) - width + 1)]
        a, b = hash_pair(keys)
        ca, cb = c_hash_pair(keys)
        assert np.array_equal(a, ca)
        assert np.array_equal(b, cb)


def test_array_and_list_apis_agree():
    rng = np.random.default_rng(11)
    buf = rng.integers(0, 256, (128, 25), dtype=np.uint8)
    keys = [row.tobytes() for row in buf]
    aa, ab = hash_pair_array(buf)
    la, lb = hash_pair(keys)
    assert np.array_equal(aa, la)
    assert np.array_equal(ab, lb)


def test_unaligned_rows_are_handled():
    """Rows of length 25 leave most rows 8-byte unaligned; the view must not lie."""
    rng = np.random.default_rng(13)
    buf = np.ascontiguousarray(rng.integers(0, 256, (100, 25), dtype=np.uint8))
    keys = [row.tobytes() for row in buf]
    a, b = hash_pair_array(buf)
    ca, cb = c_hash_pair(keys)
    assert np.array_equal(a, ca)
    assert np.array_equal(b, cb)


def test_seed_is_the_documented_constant():
    assert int(SEED) == 0xC6A4A7935BD1E995


def test_second_hash_seeds_from_the_first():
    rng = np.random.default_rng(3)
    buf = rng.integers(0, 256, (32, 17), dtype=np.uint8)
    a, b = hash_pair_array(buf)
    assert np.array_equal(a, murmur64a(buf, SEED))
    assert np.array_equal(b, murmur64a(buf, a))
