"""Vectorized MurmurHash64A, bit-compatible with RedisBloom 2.4.3.

Mirrors ``MurmurHash64A_Bloom`` in RedisBloom ``deps/murmur2/MurmurHash2.c`` and
``bloom_calc_hash64`` in ``deps/bloom/bloom.c``:

    a = MurmurHash64A(key, seed=0xc6a4a7935bd1e995)
    b = MurmurHash64A(key, seed=a)

Note this is Murmur*2*, not Murmur3 -- the ``mmh3`` package will not match.

Keys are processed a whole batch at a time. Everything is uint64 arithmetic,
which wraps in numpy exactly as it does in C.
"""

import numpy as np

M = np.uint64(0xC6A4A7935BD1E995)
R = np.uint64(47)
SEED = np.uint64(0xC6A4A7935BD1E995)

_MASK64 = (1 << 64) - 1
_U8 = np.uint64(8)


def _u64_blocks(buf, nblocks):
    """View the first ``nblocks * 8`` bytes of each row as little-endian uint64.

    C reads these with an unaligned ``*(const uint64_t *)`` load, so a plain
    reinterpretation is correct on any little-endian machine. numpy will only
    hand back a view when the region is contiguous and 8-byte aligned, which it
    is not when the row length is not a multiple of 8; copy in that case.
    """
    sub = buf[:, : nblocks * 8]
    if sub.flags["C_CONTIGUOUS"] and sub.ctypes.data % 8 == 0:
        return sub.view(np.uint64)
    return np.ascontiguousarray(sub).view(np.uint64)


def murmur64a(buf, seed):
    """Hash every row of ``buf``.

    :param buf: ``(n, length)`` uint8 array, one key per row.
    :param seed: uint64 scalar, or a ``(n,)`` uint64 array of per-key seeds.
    :returns: ``(n,)`` uint64 array.
    """
    n, length = buf.shape

    # h = seed ^ (len * m); `len` is a C int widened to uint64.
    h = np.empty(n, dtype=np.uint64)
    h[:] = seed
    h ^= np.uint64((length * int(M)) & _MASK64)

    nblocks, tail = divmod(length, 8)

    if nblocks:
        blocks = _u64_blocks(buf, nblocks)
        for j in range(nblocks):
            k = blocks[:, j] * M
            k ^= k >> R
            k *= M
            h ^= k
            h *= M

    if tail:
        # The C switch falls through from `case tail` down to `case 1`, xor-ing
        # each remaining byte into its own slot. Disjoint bits, so order is
        # irrelevant. The trailing `h *= m` runs only when there is a tail.
        base = nblocks * 8
        for t in range(tail):
            h ^= buf[:, base + t].astype(np.uint64) << np.uint64(8 * t)
        h *= M

    h ^= h >> R
    h *= M
    h ^= h >> R
    return h


def hash_pair_array(buf):
    """Compute the ``(a, b)`` hash pair for a ``(n, length)`` uint8 key array."""
    a = murmur64a(buf, SEED)
    b = murmur64a(buf, a)
    return a, b


def hash_pair(keys):
    """Compute the ``(a, b)`` hash pair for a sequence of ``bytes`` keys.

    Keys are grouped by length so each group can be hashed as one rectangular
    batch. The common case -- every key the same length, as with fixed-width
    ASCII n-grams -- takes a single pass with no grouping overhead.
    """
    n = len(keys)
    if n == 0:
        return np.empty(0, np.uint64), np.empty(0, np.uint64)

    lens = np.fromiter(map(len, keys), dtype=np.int64, count=n)
    first = lens[0]

    if bool((lens == first).all()):
        buf = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(n, int(first))
        return hash_pair_array(buf)

    a = np.empty(n, dtype=np.uint64)
    b = np.empty(n, dtype=np.uint64)
    for length in np.unique(lens):
        idx = np.nonzero(lens == length)[0]
        group = b"".join([keys[i] for i in idx])
        buf = np.frombuffer(group, dtype=np.uint8).reshape(len(idx), int(length))
        a[idx], b[idx] = hash_pair_array(buf)
    return a, b
