"""Query serialized RedisBloom 2.4.3 Bloom filters from disk, without Redis.

Vendored from bfmmap. Reads the dumps ``RedisBFSketch.to_file`` writes, in
place, with answers bit-identical to ``BF.MEXISTS``.
"""

from .filter import MmapBloomFilter, open_filter
from .header import ChainHeader, Link, load_layout, parse_header
from .murmur import hash_pair, hash_pair_array, murmur64a
from .store import SegmentedMmap

__all__ = [
    "ChainHeader",
    "Link",
    "MmapBloomFilter",
    "SegmentedMmap",
    "hash_pair",
    "hash_pair_array",
    "load_layout",
    "murmur64a",
    "open_filter",
    "parse_header",
]
