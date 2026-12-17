"""MmapBFSketch must be a drop-in for RedisBFSketch: the same reports, chains,
QUIP counts and stats, from the dump on disk instead of a server."""

import numpy as np
import pytest

import dataportraits
from conftest import SAMPLE_TEXT, WIDTH

pytestmark = pytest.mark.redis

# Quoted, partly quoted, and unquoted documents for the nonscaling fixture,
# which holds every width-25 n-gram of SAMPLE_TEXT.
DOCUMENTS = [
    SAMPLE_TEXT,
    "Preamble that is not in the filter. " + SAMPLE_TEXT[100:400] + " Trailer nobody inserted.",
    SAMPLE_TEXT[:200] + " ~~ interruption ~~ " + SAMPLE_TEXT[300:600],
    "".join(reversed(SAMPLE_TEXT)),
    "too short",
    "",
]


@pytest.fixture(scope="module")
def pair(dumps, redis_server):
    record = dumps["nonscaling"]
    redis_sketch = dataportraits.RedisBFSketch(redis_server.host, redis_server.port, record["key"], WIDTH)
    mmap_sketch = dataportraits.MmapBFSketch(record["path"])
    return redis_sketch, mmap_sketch, record


@pytest.mark.parametrize("stride", [0, 1, WIDTH])
def test_reports_identical(pair, stride):
    redis_sketch, mmap_sketch, _ = pair
    expected = redis_sketch.contains_from_text(DOCUMENTS, stride=stride, sort_chains_by_length=True)
    actual = mmap_sketch.contains_from_text(DOCUMENTS, stride=stride, sort_chains_by_length=True)
    assert actual == expected
    assert any(r["longest_chain"] > 1 for r in actual), "fixture should produce real chains"


def test_contains_pretty_identical(pair):
    redis_sketch, mmap_sketch, _ = pair
    for doc in DOCUMENTS:
        assert mmap_sketch.contains_pretty(doc) == redis_sketch.contains_pretty(doc)


def test_contains_all_matches_mexists(pair):
    redis_sketch, mmap_sketch, record = pair
    keys = record["members"][:3000] + record["nonmembers"][:3000]
    expected = [bool(v) for v in redis_sketch.contains_all(keys)]
    actual = mmap_sketch.contains_all(keys)
    assert actual == expected
    assert all(type(v) is bool for v in actual), "should be plain bools, not numpy scalars"
    assert mmap_sketch.contains(keys[0]) is True


def test_stats_and_metadata(pair):
    redis_sketch, mmap_sketch, record = pair
    assert mmap_sketch.stats() == redis_sketch.stats()
    assert mmap_sketch.width == WIDTH
    assert mmap_sketch.key == record["key"]
    assert record["key"] in repr(mmap_sketch)


def test_width_mismatch_is_rejected(pair):
    _, _, record = pair
    with pytest.raises(AssertionError, match="Width"):
        dataportraits.MmapBFSketch(record["path"], width=WIDTH + 1)


def test_legacy_dump_needs_width(redis_server, redis_client, tmp_path):
    key = "legacy.25-1.bf"
    redis_client.execute_command("BF.RESERVE", key, 0.01, 20_000, "NONSCALING")
    rng = np.random.default_rng(11)
    members = [r.tobytes() for r in rng.integers(32, 127, (15_000, WIDTH), dtype=np.uint8)]
    redis_client.bf().madd(key, *members)

    redis_sketch = dataportraits.RedisBFSketch(redis_server.host, redis_server.port, key, WIDTH)
    path = str(tmp_path / key)
    redis_sketch.to_file(path, legacy=True)

    with pytest.raises(AssertionError, match="width"):
        dataportraits.MmapBFSketch(path)

    mmap_sketch = dataportraits.MmapBFSketch(path, width=WIDTH)
    probe = members[:2000] + [r.tobytes() for r in rng.integers(32, 127, (20_000, WIDTH), dtype=np.uint8)]
    assert mmap_sketch.contains_all(probe) == [bool(v) for v in redis_sketch.contains_all(probe)]
