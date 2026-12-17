"""Query a serialized RedisBloom 2.4.3 Bloom filter directly off disk.

Reads the dump produced by ``dataportraits.RedisBFSketch.to_file`` in place --
no conversion, no Redis server, no loading the bit array into RSS.

Membership is bit-identical to ``BF.MEXISTS``. From RedisBloom 2.4.3
``src/rebloom.c:102``, every chain the module creates carries
``BLOOM_OPT_FORCE64 | BLOOM_OPT_NOROUND``, so ``n2`` is always 0 and lookups
always take the ``bloom_check_add_compat`` path:

    a = MurmurHash64A(key, 0xc6a4a7935bd1e995)
    b = MurmurHash64A(key, a)
    x_i = (a + i*b) mod bits            for i in 0..hashes-1   (uint64 wrapping)
    hit  = bf[x_i >> 3] & (1 << (x_i % 8))

The power-of-two paths are implemented too, for filters built by other callers.

Two things make this competitive with an in-memory server:

*Staged probing.* RedisBloom returns as soon as one probe misses, so a negative
lookup costs about ``1/(1-load)`` probes -- roughly 2, not ``hashes``. Gathering
all ``hashes`` probes for every key would do ~5x the memory traffic. Instead one
probe index is evaluated across the whole batch at a time and only the survivors
continue, which keeps the vectorization and the early exit. The surviving set
shrinks geometrically, so total work is ~2N probes rather than 10N.

*Sorted probes.* Probe offsets within a batch are uncorrelated. Sorting them
before gathering turns scattered page faults into a forward sweep, which matters
once the filter no longer fits in page cache and costs little when it does.
"""

import os

import numpy as np

from .header import load_layout, parse_header
from .murmur import hash_pair, hash_pair_array
from .store import SegmentedMmap

_MASKS = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8)

# Above this, assume the filter will not sit in page cache and sort by default.
_SORT_THRESHOLD_FRACTION = 0.5


def _available_ram():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


class MmapBloomFilter:
    """A memory-mapped, read-only view of a dumped RedisBloom filter."""

    def __init__(self, header, store, sort_probes=None, prefetch=None):
        """
        :param header: the parsed :class:`ChainHeader`.
        :param store: anything exposing ``size`` and
            ``gather(offsets, is_sorted, prefetch)`` over the bit array, with
            offset 0 at the first byte *after* the header.
        :param sort_probes: sort offsets before gathering. Defaults on when the
            filter is large relative to free RAM.
        :param prefetch: queue kernel readahead for a chunk while gathering the
            previous one. Same default rule; only helps when reads miss cache.
        """
        self.header = header
        self.store = store

        if not header.force64:
            raise NotImplementedError(
                "filter was built without BLOOM_OPT_FORCE64, so it uses the "
                "32-bit murmurhash2 pair; only the 64-bit path is implemented"
            )

        expected = header.total_bytes
        if store.size != expected:
            raise ValueError(
                f"header declares {expected} bytes of filter data but the store "
                f"supplies {store.size}; dump looks incomplete"
            )

        avail = _available_ram()
        looks_bigger_than_ram = bool(
            avail is not None and store.size > _SORT_THRESHOLD_FRACTION * avail
        )
        self.sort_probes = looks_bigger_than_ram if sort_probes is None else sort_probes
        self.prefetch = looks_bigger_than_ram if prefetch is None else prefetch
        self._prefetch_now = self.prefetch
        self.layout = None

        # Diagnostics only: survivors entering each probe stage of the most
        # recent query. Summing it gives the byte reads that query actually did.
        self.last_probe_counts = []

    @classmethod
    def from_layout(cls, layout, advise_random=True, **kwargs):
        """Map the parts named by a :class:`DumpLayout`."""
        parts = layout.parts
        with open(parts[0][0], "rb") as f:
            header = parse_header(f.read(4096))

        segments = []
        for i, (path, size) in enumerate(parts):
            offset = header.header_bytes if i == 0 else 0
            segments.append((path, offset, size - offset))

        store = SegmentedMmap(segments, advise_random=advise_random)
        obj = cls(header, store, **kwargs)
        obj.layout = layout
        return obj

    def close(self):
        self.store.close()

    @classmethod
    def from_file(cls, path, **kwargs):
        """Open a dump from its ``.bf`` index (or a legacy raw ``.bf``)."""
        return cls.from_layout(load_layout(path), **kwargs)

    # -- introspection ----------------------------------------------------

    @property
    def bits(self):
        return sum(link.bits for link in self.header.links)

    @property
    def nbytes(self):
        return self.store.size

    def __repr__(self):
        gib = self.store.size / (1024**3)
        links = self.header.links
        return (
            f"<MmapBloomFilter {gib:.2f} GiB, {self.header.nfilters} link(s), "
            f"{self.header.size} items, hashes={links[0].hashes}, "
            f"sort_probes={self.sort_probes}>"
        )

    # -- querying ---------------------------------------------------------

    def contains_all(self, keys, sort=None, prefetch=None):
        """Membership for a sequence of ``bytes`` or ``str`` keys."""
        if len(keys) == 0:
            return np.zeros(0, dtype=bool)
        if isinstance(keys[0], str):
            keys = [k.encode() for k in keys]
        a, b = hash_pair(keys)
        return self._query(a, b, sort, prefetch)

    def contains_array(self, buf, sort=None, prefetch=None):
        """Membership for an ``(n, width)`` uint8 array, one fixed-width key per row."""
        if buf.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        a, b = hash_pair_array(buf)
        return self._query(a, b, sort, prefetch)

    def contains(self, key):
        """Membership for a single key."""
        return bool(self.contains_all([key])[0])

    def _query(self, a, b, sort, prefetch=None):
        if sort is None:
            sort = self.sort_probes
        if prefetch is None:
            prefetch = self.prefetch
        self._prefetch_now = prefetch

        n = a.shape[0]
        out = np.zeros(n, dtype=bool)
        links = self.header.links
        self.last_probe_counts = []

        if len(links) == 1:
            found = self._probe_link(links[0], a, b, np.arange(n, dtype=np.int64), sort)
            out[found] = True
            return out

        # SBChain_Check walks links newest-first and ORs the results.
        pending = np.arange(n, dtype=np.int64)
        for link in reversed(links):
            if pending.size == 0:
                break
            found = self._probe_link(link, a[pending], b[pending], pending, sort)
            out[found] = True
            pending = pending[~out[pending]]
        return out

    def _probe_link(self, link, a, b, alive, sort):
        """Indices of ``alive`` whose every probe in ``link`` finds a set bit.

        ``a``, ``b`` and ``alive`` are parallel arrays. Both the survivor set and
        its hash values are carried forward together so a key's state never has
        to be looked up by index.
        """
        if link.n2 > 0 and not (self.header.force64 or link.n2 > 31):
            dtype = np.uint32  # bloom_check_add32 truncates the pair to 32 bits
        else:
            dtype = np.uint64

        if link.n2 > 0:
            modulus = None
            mask = dtype((1 << link.n2) - 1)
        else:
            modulus = dtype(link.bits)
            mask = None

        three, seven = dtype(3), dtype(7)
        base = np.int64(link.data_start)

        aa = a.astype(dtype, copy=False)
        bb = b.astype(dtype, copy=False)

        for i in range(link.hashes):
            self.last_probe_counts.append(int(alive.size))
            x = aa + dtype(i) * bb  # wraps, exactly as the C does
            x = (x & mask) if mask is not None else (x % modulus)

            offsets = (x >> three).astype(np.int64)
            offsets += base
            bitsel = (x & seven).astype(np.intp)

            if sort:
                order = np.argsort(offsets, kind="stable")
                offsets = offsets[order]
                bitsel = bitsel[order]
                alive = alive[order]
                aa = aa[order]
                bb = bb[order]

            values = self.store.gather(
                offsets, is_sorted=sort, prefetch=self._prefetch_now
            )
            hit = (values & _MASKS[bitsel]) != 0

            if hit.all():
                continue
            alive = alive[hit]
            if alive.size == 0:
                return alive
            aa = aa[hit]
            bb = bb[hit]

        return alive


def open_filter(path, **kwargs):
    """Open a dumped filter by path to its ``.bf`` index."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return MmapBloomFilter.from_file(path, **kwargs)
