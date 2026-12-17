"""Validate against the real production filter, over the network, byte by byte.

``mmarone/quip_20200301.25-1.bf`` is a 21.8 GiB Bloom filter built on x86 by the
data-portraits pipeline. This test computes probe offsets locally and pulls only
those individual bytes out of it with HTTP range requests, so the whole thing --
hash, modulus, bit addressing, part routing -- is checked against an artifact
this machine did not produce, without downloading 21.8 GiB.

That also settles the aarch64 question: if the unaligned 8-byte loads in
MurmurHash64A behaved differently on ARM than on the x86 box that built this
filter, the known quote below would not come back a member.

Ground truth comes from QUIP.md: the Bloom filter sentence scores QUIP 1.0
(every n-gram present), and the same sentence reversed scores 0.0.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from dataportraits.bfmmap import MmapBloomFilter
from dataportraits.code_proc import proc_code
from dataportraits.bfmmap.header import parse_header

pytestmark = [pytest.mark.network, pytest.mark.slow]

REPO = "mmarone/quip_20200301.25-1.bf"
INDEX = "quip_20200301.25-1.bf"
BASE = f"https://huggingface.co/{REPO}/resolve/main"
WIDTH = 25

QUOTED = (
    "A Bloom filter is a space-efficient probabilistic data structure, "
    "conceived by Burton Howard Bloom in 1970, that is used to test whether "
    "an element is a member of a set."
)
NOT_QUOTED = (
    ".tes eht ni stnemele fo rebmun ro ezis eht fo tnednepedni ,ytilibaborp "
    "evitisop eslaf %1 a rof deriuqer era tnemele rep stib 01 naht rewef ,yllareneg eroM"
)


class HttpRangeStore:
    """Reads single bytes of the filter out of HuggingFace with range requests.

    Presents the same ``size`` / ``gather`` surface as
    :class:`dataportraits.bfmmap.store.SegmentedMmap`, so the real query path can run against
    it unchanged. Offsets are deduplicated and fetched concurrently, since each
    one costs a round trip.
    """

    def __init__(self, blocks, header_bytes, workers=16):
        import httpx

        self.client = httpx.Client(timeout=60.0, follow_redirects=True)
        self.workers = workers
        self.requests = 0

        # Each block records the part it lives in and its size; walking them in
        # order recovers every part's byte range and each part's total length.
        self.part_names = []
        part_sizes = {}
        for block in blocks:
            name = block["part_file"]
            if name not in part_sizes:
                self.part_names.append(name)
                part_sizes[name] = 0
            part_sizes[name] += block["block_size"]

        # Offset 0 of the logical bit array is just past the header in part 0.
        starts = [0]
        self.part_offsets = []
        for i, name in enumerate(self.part_names):
            skip = header_bytes if i == 0 else 0
            self.part_offsets.append(skip)
            starts.append(starts[-1] + part_sizes[name] - skip)
        self.starts = np.array(starts, dtype=np.int64)
        self.size = int(self.starts[-1])

    def _fetch(self, offset):
        part = int(np.searchsorted(self.starts, offset, side="right") - 1)
        local = int(offset - self.starts[part]) + self.part_offsets[part]
        url = f"{BASE}/{self.part_names[part]}"
        response = self.client.get(url, headers={"Range": f"bytes={local}-{local}"})
        response.raise_for_status()
        assert len(response.content) == 1, f"expected 1 byte, got {len(response.content)}"
        return response.content[0]

    def gather(self, offsets, is_sorted=False, prefetch=False):
        # prefetch is a page-cache hint; meaningless over HTTP, so ignored.
        unique = np.unique(offsets)
        self.requests += len(unique)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            values = list(pool.map(self._fetch, unique.tolist()))
        lookup = dict(zip(unique.tolist(), values))
        return np.array([lookup[int(o)] for o in offsets], dtype=np.uint8)

    def close(self):
        self.client.close()


@pytest.fixture(scope="module")
def production_filter():
    httpx = pytest.importorskip("httpx")

    try:
        header_blob = httpx.get(
            f"{BASE}/{INDEX}.part0.bin",
            headers={"Range": "bytes=0-4095"},
            timeout=60.0,
            follow_redirects=True,
        ).content
        metadata = json.loads(
            httpx.get(f"{BASE}/{INDEX}", timeout=120.0, follow_redirects=True).text
        )
    except Exception as exc:  # noqa: BLE001 - network flake should skip, not fail
        pytest.skip(f"cannot reach HuggingFace: {exc}")

    header = parse_header(header_blob)
    store = HttpRangeStore(metadata["blocks"], header.header_bytes)
    bf = MmapBloomFilter(header, store, sort_probes=False)
    yield bf
    store.close()


def test_header_matches_published_values(production_filter):
    """The header this machine parses must match what data-portraits recorded."""
    header = production_filter.header
    assert header.nfilters == 1
    assert header.options == 13  # NOROUND | FORCE64 | NO_SCALING
    assert header.growth == 2
    assert header.size == 12693299532

    link = header.links[0]
    assert link.n2 == 0
    assert link.hashes == 10
    assert link.bits == 186908638400
    assert link.bytes == 23363579800
    assert link.bits == link.bytes * 8
    assert link.error == 0.001


def test_known_quote_is_a_member(production_filter):
    """QUIP.md documents this sentence as fully quoted -- every n-gram present."""
    text = proc_code(QUOTED)
    keys = [text[i : i + WIDTH].encode() for i in range(0, len(text) - WIDTH + 1, 12)]
    assert len(keys) >= 8

    result = production_filter.contains_all(keys)
    assert result.all(), (
        f"{(~result).sum()}/{len(keys)} n-grams of a known-quoted sentence missing; "
        "index math disagrees with the x86-built filter"
    )


def test_reversed_text_is_not_a_member(production_filter):
    """The same sentence reversed scores QUIP 0.0, so essentially nothing hits."""
    text = proc_code(NOT_QUOTED)
    keys = [text[i : i + WIDTH].encode() for i in range(0, len(text) - WIDTH + 1, 12)]
    assert len(keys) >= 8

    result = production_filter.contains_all(keys)
    assert not result.any(), f"{result.sum()}/{len(keys)} reversed n-grams matched"


def test_early_exit_keeps_the_request_count_down(production_filter):
    """Negatives should die after a probe or two rather than costing all 10."""
    text = proc_code(NOT_QUOTED)
    keys = [text[i : i + WIDTH].encode() for i in range(0, len(text) - WIDTH + 1, 12)]

    before = production_filter.store.requests
    production_filter.contains_all(keys)
    used = production_filter.store.requests - before

    # 1/(1-load) ~= 2 probes per negative at this filter's ~0.49 load factor.
    assert used < 4 * len(keys), f"{used} byte reads for {len(keys)} negative keys"


@pytest.mark.skipif(
    not os.environ.get("BFMMAP_HF_DEEP"), reason="set BFMMAP_HF_DEEP=1 for the long run"
)
def test_every_ngram_of_the_quote(production_filter):
    """Stride 1 over the full sentence: ~180 n-grams, ~1800 range requests."""
    text = proc_code(QUOTED)
    keys = [text[i : i + WIDTH].encode() for i in range(len(text) - WIDTH + 1)]
    assert production_filter.contains_all(keys).all()
