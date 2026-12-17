"""Unit tests for the segmented mmap and its readahead tuning."""

import numpy as np
import pytest

from dataportraits.bfmmap.store import (
    CACHED_PROBES_PER_S,
    PREFETCH_MIN,
    UNCACHED_PROBES_PER_S,
    SegmentedMmap,
)


@pytest.fixture
def three_parts(tmp_path):
    """Three files of known content, mapped as one flat 300-byte space."""
    segments = []
    for i in range(3):
        path = tmp_path / f"part{i}.bin"
        path.write_bytes(bytes((i * 100 + j) % 256 for j in range(100)))
        segments.append((str(path), 0, 100))
    store = SegmentedMmap(segments, advise_random=False)
    yield store
    store.close()


def test_flat_address_space(three_parts):
    assert three_parts.size == 300
    offsets = np.arange(300, dtype=np.int64)
    expected = np.array([(i // 100 * 100 + i % 100) % 256 for i in range(300)], np.uint8)
    assert np.array_equal(three_parts.gather(offsets, is_sorted=True), expected)


def test_sorted_and_unsorted_routing_agree(three_parts):
    rng = np.random.default_rng(0)
    offsets = rng.integers(0, 300, 500).astype(np.int64)
    unsorted = three_parts.gather(offsets, is_sorted=False)
    order = np.argsort(offsets)
    sorted_vals = three_parts.gather(offsets[order], is_sorted=True)
    assert np.array_equal(unsorted[order], sorted_vals)


def test_header_offset_is_skipped(tmp_path):
    """Part 0 starts past the header, so logical offset 0 is the first data byte."""
    path = tmp_path / "part0.bin"
    path.write_bytes(b"HEADER" + bytes(range(50)))
    store = SegmentedMmap([(str(path), 6, 50)], advise_random=False)
    try:
        assert store.size == 50
        assert store.gather(np.array([0, 1, 49], dtype=np.int64)).tolist() == [0, 1, 49]
    finally:
        store.close()


def test_short_segment_is_rejected(tmp_path):
    path = tmp_path / "short.bin"
    path.write_bytes(b"12345")
    with pytest.raises(ValueError, match="need 100 bytes"):
        SegmentedMmap([(str(path), 0, 100)], advise_random=False)


def test_prefetch_matches_plain_gather(three_parts):
    rng = np.random.default_rng(1)
    offsets = np.sort(rng.integers(0, 300, 2000).astype(np.int64))
    assert np.array_equal(
        three_parts.gather(offsets, is_sorted=True, prefetch=False),
        three_parts.gather(offsets, is_sorted=True, prefetch=True),
    )


def test_retune_stops_hinting_when_reads_are_fast(three_parts):
    """Resident pages make hinting pure syscall overhead; it should switch off."""
    three_parts.hint_pages = True
    three_parts._retune(PREFETCH_MIN, PREFETCH_MIN / (CACHED_PROBES_PER_S * 10))
    assert three_parts.hint_pages is False


def test_retune_resumes_hinting_when_reads_are_slow(three_parts):
    three_parts.hint_pages = False
    three_parts._retune(PREFETCH_MIN, PREFETCH_MIN / (UNCACHED_PROBES_PER_S / 100))
    assert three_parts.hint_pages is True


def test_retune_does_not_oscillate_between_thresholds(three_parts):
    """A rate inside the hysteresis band must leave the current choice alone."""
    middle = (CACHED_PROBES_PER_S + UNCACHED_PROBES_PER_S) / 2
    for initial in (True, False):
        three_parts.hint_pages = initial
        three_parts._retune(PREFETCH_MIN, PREFETCH_MIN / middle)
        assert three_parts.hint_pages is initial


def test_retune_ignores_samples_too_small_to_time(three_parts):
    three_parts.hint_pages = True
    three_parts._retune(PREFETCH_MIN - 1, 1e-9)
    assert three_parts.hint_pages is True
