"""A read-only byte array mapped across one or more files.

data-portraits splits a dump into ``.part{N}.bin`` files of at most 2 GiB. Those
parts concatenate into one contiguous stream, so this presents them as a single
flat address space and routes gathers to the right mapping.

Gathers on a sorted offset array are the fast path: routing collapses to a
handful of ``searchsorted`` cuts instead of a mask per part.

Uncached probes are the expensive case, so the gather can also pipeline kernel
readahead -- see :meth:`SegmentedMmap.prefetch`.
"""

import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PAGE = mmap.PAGESIZE
PREFETCH_CHUNK = 65536  # offsets per pipeline stage; ~256 MiB of pages in flight
PREFETCH_MIN = 256  # below this the thread hop costs more than the overlap buys

# Hinting costs one syscall per page, which is free next to a device read but
# pure overhead against the page cache. Observed rates are ~10M probes/s when
# resident, ~0.5M when hinting is doing its job, ~5k when reads go serial to the
# device -- so these two thresholds sit either side of a wide, unambiguous gap.
CACHED_PROBES_PER_S = 3_000_000
UNCACHED_PROBES_PER_S = 1_000_000


class SegmentedMmap:
    """Maps ``(path, file_offset, length)`` segments into one flat byte space."""

    def __init__(self, segments, advise_random=True):
        self.maps = []
        self.fds = []
        self.file_offsets = []
        starts = [0]
        try:
            for path, file_offset, length in segments:
                m = np.memmap(path, dtype=np.uint8, mode="r", offset=file_offset)
                if len(m) < length:
                    raise ValueError(
                        f"{path}: need {length} bytes from offset {file_offset}, "
                        f"have {len(m)}"
                    )
                self.maps.append(m[:length])
                self.fds.append(os.open(path, os.O_RDONLY))
                self.file_offsets.append(file_offset)
                starts.append(starts[-1] + length)
        except Exception:
            for fd in self.fds:
                os.close(fd)
            raise

        self.starts = np.array(starts, dtype=np.int64)
        self.size = int(self.starts[-1])
        self._pool = None
        # Flipped by _retune as observed read rates reveal which regime we are in.
        self.hint_pages = True
        if advise_random:
            self.advise_random()

    def advise_random(self):
        """Tell the kernel not to read ahead -- probes are uncorrelated."""
        for m in self.maps:
            base = m.base
            while base is not None and not isinstance(base, mmap.mmap):
                base = getattr(base, "base", None)
            if isinstance(base, mmap.mmap):
                base.madvise(mmap.MADV_RANDOM)

    def _bounds(self, sorted_offsets):
        cuts = np.searchsorted(sorted_offsets, self.starts[1:-1])
        return [0, *cuts.tolist(), sorted_offsets.shape[0]]

    def prefetch(self, offsets, is_sorted=False):
        """Ask the kernel to start reading the pages these offsets land on.

        A page fault is synchronous: the thread stops until that one 4 KiB read
        comes back, so a batch of uncorrelated probes costs one device latency
        each, serially. ``POSIX_FADV_WILLNEED`` queues the reads without waiting,
        letting the drive work on hundreds at once. ``os.posix_fadvise`` releases
        the GIL, so this can run on a helper thread while the main thread is
        still gathering the previous chunk.
        """
        if not is_sorted:
            offsets = np.sort(offsets)
        bounds = self._bounds(offsets)
        fadvise = os.posix_fadvise
        willneed = os.POSIX_FADV_WILLNEED

        for j, fd in enumerate(self.fds):
            lo, hi = bounds[j], bounds[j + 1]
            if hi <= lo:
                continue
            shift = self.file_offsets[j] - int(self.starts[j])
            pages = np.unique((offsets[lo:hi] + shift) // PAGE) * PAGE
            for page_offset in pages.tolist():
                fadvise(fd, page_offset, PAGE, willneed)

    def gather(self, offsets, is_sorted=False, prefetch=False):
        """Read one byte at each offset. ``offsets`` must be int64."""
        # Worth it well below one full chunk: a single-chunk pipeline still
        # queues every read before blocking on the first. The later stages of a
        # staged query are small, and left serial they dominate a cold run.
        if prefetch and offsets.shape[0] >= PREFETCH_MIN:
            return self._gather_pipelined(offsets, is_sorted)
        return self._gather(offsets, is_sorted)

    def _gather(self, offsets, is_sorted):
        if len(self.maps) == 1:
            return self.maps[0][offsets]

        out = np.empty(offsets.shape, dtype=np.uint8)
        if is_sorted:
            bounds = self._bounds(offsets)
            for j, m in enumerate(self.maps):
                lo, hi = bounds[j], bounds[j + 1]
                if hi > lo:
                    out[lo:hi] = m[offsets[lo:hi] - self.starts[j]]
        else:
            part = np.searchsorted(self.starts, offsets, side="right") - 1
            for j, m in enumerate(self.maps):
                sel = part == j
                if sel.any():
                    out[sel] = m[offsets[sel] - self.starts[j]]
        return out

    def _gather_pipelined(self, offsets, is_sorted):
        """Gather chunk *i* while the kernel is already fetching chunk *i+1*."""
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1)

        n = offsets.shape[0]
        out = np.empty(n, dtype=np.uint8)
        pending = None
        if self.hint_pages:
            pending = self._pool.submit(self.prefetch, offsets[:PREFETCH_CHUNK], is_sorted)

        for start in range(0, n, PREFETCH_CHUNK):
            stop = min(start + PREFETCH_CHUNK, n)
            if pending is not None:
                pending.result()
                pending = None
            if stop < n and self.hint_pages:
                nxt = offsets[stop : stop + PREFETCH_CHUNK]
                pending = self._pool.submit(self.prefetch, nxt, is_sorted)

            started = time.perf_counter()
            out[start:stop] = self._gather(offsets[start:stop], is_sorted)
            self._retune(stop - start, time.perf_counter() - started)

        if pending is not None:
            pending.result()
        return out

    def _retune(self, count, elapsed):
        """Enable or disable hinting based on how fast reads are actually going.

        A filter that nearly fits in RAM drifts between the two regimes as the
        working set warms, and the wrong choice costs an order of magnitude in
        either direction. The gap between resident and device-bound rates is
        wide enough to just watch the throughput and follow it, with the two
        thresholds kept apart so it cannot oscillate.
        """
        if count < PREFETCH_MIN or elapsed <= 0:
            return
        rate = count / elapsed
        if self.hint_pages:
            if rate > CACHED_PROBES_PER_S:
                self.hint_pages = False
        elif rate < UNCACHED_PROBES_PER_S:
            self.hint_pages = True

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.maps = []
        for fd in self.fds:
            os.close(fd)
        self.fds = []
