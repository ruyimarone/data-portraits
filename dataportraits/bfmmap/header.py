"""Parsing for RedisBloom 2.4.3 SCANDUMP headers and data-portraits .bf indexes.

The first chunk BF.SCANDUMP returns is a packed ``dumpedChainHeader`` followed
by one ``dumpedChainLink`` per filter in the chain (RedisBloom ``src/sb.c``).
Every later chunk is a raw slice of the bit array with no framing at all, and
the chunk iterator is just a 1-based byte offset into the concatenation of every
link's bits. So a dump on disk is: header, then bits, contiguous.
"""

import json
import os
import struct
from dataclasses import dataclass

# typedef struct __attribute__((packed)) {
#     uint64_t size; uint32_t nfilters; uint32_t options; uint32_t growth;
#     dumpedChainLink links[];
# } dumpedChainHeader;
CHAIN_HEADER_STRUCT = "=QLLL"
CHAIN_HEADER_SIZE = struct.calcsize(CHAIN_HEADER_STRUCT)  # 20

# typedef struct __attribute__((packed)) {
#     uint64_t bytes, bits, size; double error, bpe;
#     uint32_t hashes; uint64_t entries; uint8_t n2;
# } dumpedChainLink;
CHAIN_LINK_STRUCT = "=QQQddLQB"
CHAIN_LINK_SIZE = struct.calcsize(CHAIN_LINK_STRUCT)  # 53

# bloom.h option flags
BLOOM_OPT_NOROUND = 1
BLOOM_OPT_ENTS_IS_BITS = 2
BLOOM_OPT_FORCE64 = 4
BLOOM_OPT_NO_SCALING = 8


@dataclass(frozen=True)
class Link:
    """One filter in the chain, plus where its bits live in the data stream."""

    bytes: int
    bits: int
    size: int
    error: float
    bpe: float
    hashes: int
    entries: int
    n2: int
    data_start: int  # byte offset of this link's bits, relative to end of header

    @property
    def load_factor(self):
        """Fraction of bits expected to be set, from the recorded fill."""
        import math

        return 1.0 - math.exp(-self.hashes * self.size / self.bits)


@dataclass(frozen=True)
class ChainHeader:
    size: int  # total items added across the chain
    nfilters: int
    options: int
    growth: int
    links: tuple

    @property
    def header_bytes(self):
        return CHAIN_HEADER_SIZE + CHAIN_LINK_SIZE * self.nfilters

    @property
    def total_bytes(self):
        return sum(link.bytes for link in self.links)

    @property
    def force64(self):
        return bool(self.options & BLOOM_OPT_FORCE64)


def parse_header(blob):
    """Parse the first SCANDUMP chunk into a :class:`ChainHeader`."""
    if len(blob) < CHAIN_HEADER_SIZE:
        raise ValueError(f"header chunk is only {len(blob)} bytes")

    size, nfilters, options, growth = struct.unpack_from(CHAIN_HEADER_STRUCT, blob, 0)

    expected = CHAIN_HEADER_SIZE + CHAIN_LINK_SIZE * nfilters
    if len(blob) < expected:
        raise ValueError(
            f"header claims {nfilters} filters, needs {expected} bytes, got {len(blob)}"
        )

    links = []
    offset = CHAIN_HEADER_SIZE
    data_start = 0
    for _ in range(nfilters):
        fields = struct.unpack_from(CHAIN_LINK_STRUCT, blob, offset)
        link = Link(*fields, data_start=data_start)
        links.append(link)
        data_start += link.bytes
        offset += CHAIN_LINK_SIZE

    return ChainHeader(size, nfilters, options, growth, tuple(links))


@dataclass(frozen=True)
class DumpLayout:
    """Where the dumped bytes live: an ordered list of ``(path, size)``."""

    parts: tuple
    metadata: dict

    @property
    def total_bytes(self):
        return sum(size for _, size in self.parts)


def _sizes(paths):
    return tuple((p, os.path.getsize(p)) for p in paths)


def load_layout(path):
    """Locate the dump parts for ``path``, handling both data-portraits formats.

    The current format is a JSON index at ``<name>.bf`` naming sibling
    ``<name>.bf.part{N}.bin`` files. The legacy format is a single raw
    ``<name>.bf`` holding every chunk concatenated, with a ``<name>.bf.idx``
    JSON listing block sizes. A bare raw file with no sidecar also works.
    """
    directory = os.path.dirname(os.path.abspath(path))

    with open(path, "rb") as f:
        head = f.read(1)

    if head == b"{":
        with open(path) as f:
            metadata = json.load(f)
        seen = []
        for block in metadata["blocks"]:
            name = block["part_file"]
            if not seen or seen[-1] != name:
                seen.append(name)
        return DumpLayout(_sizes([os.path.join(directory, n) for n in seen]), metadata)

    metadata = {}
    idx_path = path + ".idx"
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            metadata = {"blocks": json.load(f)}
    return DumpLayout(_sizes([path]), metadata)
