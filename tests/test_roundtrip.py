"""End-to-end: build filters in Redis, dump them, query the dump, compare.

Agreement has to be exact, not statistical. A Bloom filter's false positives are
deterministic given the bit array, so any key Redis calls a member must come back
a member here -- including the false ones. A test that only checked true members
would pass even with the hash subtly wrong.
"""

import numpy as np
import pytest

import harness
from dataportraits.bfmmap import MmapBloomFilter, load_layout, open_filter
from dataportraits.bfmmap.header import BLOOM_OPT_FORCE64, BLOOM_OPT_NO_SCALING, BLOOM_OPT_NOROUND

pytestmark = pytest.mark.redis

NAMES = ["nonscaling", "scaling", "tiny", "loose"]


def _compare(bf, client, record, keys, sort):
    expected = harness.mexists(client, record["key"], keys)
    actual = bf.contains_all(keys, sort=sort)
    mismatches = np.nonzero(np.array(expected) != actual)[0]
    assert mismatches.size == 0, (
        f"{mismatches.size}/{len(keys)} disagree with BF.MEXISTS; "
        f"first at index {mismatches[:5].tolist()}, "
        f"key={keys[mismatches[0]]!r} redis={expected[mismatches[0]]} ours={actual[mismatches[0]]}"
    )
    return np.array(expected)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("sort", [False, True])
def test_members_and_nonmembers_match_redis(dumps, redis_client, name, sort):
    record = dumps[name]
    bf = open_filter(record["path"])

    member_hits = _compare(bf, redis_client, record, record["members"], sort)
    assert member_hits.all(), "Redis lost a member; the fixture is broken"

    _compare(bf, redis_client, record, record["nonmembers"], sort)


@pytest.mark.parametrize("name", NAMES)
def test_false_positives_agree(dumps, redis_client, name):
    """The interesting case: keys that were never inserted but hash into set bits."""
    record = dumps[name]
    bf = open_filter(record["path"])
    keys = record["nonmembers"]

    expected = np.array(harness.mexists(redis_client, record["key"], keys))
    actual = bf.contains_all(keys)
    assert np.array_equal(expected, actual)

    if record["spec"]["error"] >= 0.05:
        assert expected.sum() > 0, "expected some false positives at this error rate"


def test_scaling_filter_actually_has_multiple_links(dumps):
    """Guards the multi-link path -- worthless if the fixture only made one."""
    bf = open_filter(dumps["scaling"]["path"])
    assert bf.header.nfilters > 1, f"only {bf.header.nfilters} link(s)"
    assert len({link.bits for link in bf.header.links}) > 1


def test_header_matches_redis_stats(dumps, redis_server, name="nonscaling"):
    import dataportraits

    record = dumps[name]
    sketch = dataportraits.RedisBFSketch(
        redis_server.host, redis_server.port, record["key"], 25
    )
    stats = sketch.stats()
    bf = open_filter(record["path"])

    assert bf.header.nfilters == stats.chain_n_filters
    assert bf.header.size == stats.chain_size
    assert bf.header.options == stats.options
    assert bf.header.links[0].bytes == stats.bytes
    assert bf.header.links[0].bits == stats.bits
    assert bf.header.links[0].hashes == stats.hashes
    assert bf.header.links[0].n2 == stats.n2


def test_production_option_flags(dumps):
    """NONSCALING reserves carry options=13, matching the published portraits."""
    bf = open_filter(dumps["nonscaling"]["path"])
    assert bf.header.options == (
        BLOOM_OPT_NOROUND | BLOOM_OPT_FORCE64 | BLOOM_OPT_NO_SCALING
    )
    assert bf.header.links[0].n2 == 0, "NOROUND must leave n2 at 0"


def test_mapped_size_matches_header(dumps):
    for name in NAMES:
        bf = open_filter(dumps[name]["path"])
        assert bf.nbytes == sum(link.bytes for link in bf.header.links)


def test_set_bit_count_matches_redis(dumps, redis_server):
    """Every dumped byte must land where the reader thinks it does."""
    import dataportraits
    from dataportraits.bfmmap.store import SegmentedMmap  # noqa: F401

    record = dumps["nonscaling"]
    sketch = dataportraits.RedisBFSketch(
        redis_server.host, redis_server.port, record["key"], 25
    )
    expected = sketch.count_bits()

    bf = open_filter(record["path"])
    table = np.unpackbits(np.arange(256, dtype=np.uint8)).reshape(-1, 8).sum(axis=1)
    total = sum(int(table[np.asarray(m)].sum()) for m in bf.store.maps)
    assert total == expected


def test_sort_and_nosort_agree(dumps):
    record = dumps["nonscaling"]
    bf = open_filter(record["path"])
    keys = record["members"][:5000] + record["nonmembers"][:5000]
    assert np.array_equal(bf.contains_all(keys, sort=True), bf.contains_all(keys, sort=False))


@pytest.mark.parametrize("sort", [False, True])
def test_prefetch_does_not_change_answers(split_dump, redis_client, sort):
    """Kernel readahead is an I/O hint; results must be byte-identical without it."""
    bf = open_filter(split_dump["path"])
    keys = split_dump["members"] + split_dump["nonmembers"]

    plain = bf.contains_all(keys, sort=sort, prefetch=False)
    hinted = bf.contains_all(keys, sort=sort, prefetch=True)
    assert np.array_equal(plain, hinted)

    expected = np.array(harness.mexists(redis_client, split_dump["key"], keys))
    assert np.array_equal(expected, hinted)


def test_prefetch_covers_every_page_it_gathers(split_dump):
    """The pipelined path must not skip the tail chunk or a part boundary."""
    from dataportraits.bfmmap.store import PREFETCH_CHUNK

    bf = open_filter(split_dump["path"])
    rng = np.random.default_rng(5)
    offsets = np.sort(rng.integers(0, bf.nbytes, PREFETCH_CHUNK * 2 + 137).astype(np.int64))

    direct = bf.store.gather(offsets, is_sorted=True, prefetch=False)
    piped = bf.store.gather(offsets, is_sorted=True, prefetch=True)
    assert np.array_equal(direct, piped)


def test_array_api_matches_list_api(dumps):
    record = dumps["nonscaling"]
    bf = open_filter(record["path"])
    keys = [k for k in record["members"] if len(k) == 25][:5000]
    buf = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), 25)
    assert np.array_equal(bf.contains_array(buf), bf.contains_all(keys))


def test_ragged_and_unicode_keys(dumps, redis_client):
    """Variable-length and multi-byte keys go down the grouped-hash path."""
    record = dumps["nonscaling"]
    bf = open_filter(record["path"])
    keys = [k for k in record["members"] if len(k) != 25]
    assert len(keys) > 100, "fixture should contain ragged keys"
    _compare(bf, redis_client, record, keys, sort=True)


def test_single_key_and_empty_batch(dumps):
    record = dumps["nonscaling"]
    bf = open_filter(record["path"])
    assert bf.contains(record["members"][0]) is True
    assert bf.contains_all([]).shape == (0,)


def test_str_keys_are_encoded_like_redis_py(dumps, redis_client):
    record = dumps["nonscaling"]
    bf = open_filter(record["path"])
    text = "naïve café ☕ "
    keys = [text[i : i + 5] for i in range(len(text) - 4)]
    expected = harness.mexists(redis_client, record["key"], keys)
    assert np.array_equal(np.array(expected), bf.contains_all(keys))


def test_truncated_dump_is_rejected(dumps, tmp_path):
    """A short read should fail loudly rather than answer from the wrong offset."""
    record = dumps["tiny"]
    layout = load_layout(record["path"])
    path, size = layout.parts[0]
    clipped = tmp_path / "clipped.bin"
    with open(path, "rb") as src, open(clipped, "wb") as dst:
        dst.write(src.read(size - 64))

    from dataportraits.bfmmap.header import DumpLayout

    bad = DumpLayout(((str(clipped), size - 64),), {})
    with pytest.raises(ValueError, match="incomplete"):
        MmapBloomFilter.from_layout(bad)


@pytest.mark.parametrize("sort", [False, True])
def test_split_across_many_parts(split_dump, redis_client, sort):
    """Offsets must route to the right part, sorted or not."""
    bf = open_filter(split_dump["path"])
    assert len(bf.store.maps) > 10, f"only {len(bf.store.maps)} parts"

    for keys in (split_dump["members"], split_dump["nonmembers"]):
        expected = np.array(harness.mexists(redis_client, split_dump["key"], keys))
        assert np.array_equal(expected, bf.contains_all(keys, sort=sort))


@pytest.mark.slow
@pytest.mark.parametrize("sort", [False, True])
def test_multipart_dump(big_dump, redis_client, sort):
    """A >2 GiB dump splits across .part files; offsets must route correctly."""
    bf = open_filter(big_dump["path"])
    assert len(bf.store.maps) > 1, "fixture did not produce multiple parts"

    for keys in (big_dump["members"], big_dump["nonmembers"]):
        expected = np.array(harness.mexists(redis_client, big_dump["key"], keys))
        actual = bf.contains_all(keys, sort=sort)
        assert np.array_equal(expected, actual)
