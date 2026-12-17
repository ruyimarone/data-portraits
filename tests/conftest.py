"""Fixtures that build real filters in Redis and dump them with data-portraits.

Every dump goes through ``RedisBFSketch.to_file``, so the files under test are
produced by the same code path that produced the production artifacts.
"""

import os

import numpy as np
import pytest

import harness


def pytest_configure(config):
    for marker in (
        "redis: needs a local redis-server with RedisBloom loaded",
        "network: fetches byte ranges from HuggingFace",
        "slow: builds a multi-gigabyte filter",
    ):
        config.addinivalue_line("markers", marker)


SAMPLE_TEXT = (
    "A Bloom filter is a space-efficient probabilistic data structure, conceived "
    "by Burton Howard Bloom in 1970, that is used to test whether an element is a "
    "member of a set. False positive matches are possible, but false negatives are "
    "not. More generally, fewer than 10 bits per element are required for a 1% "
    "false positive probability, independent of the size or number of elements in "
    "the set. The scientist named the population, after their distinctive horn, "
    "Ovid's Unicorn. These four-horned, silver-white unicorns were previously "
    "unknown to science. def fibRec(n):\n if n < 2:\n  return n\n else:\n  return "
    "fibRec(n-1) + fibRec(n-2)\n"
)

# error rate, capacity, NONSCALING, how many items to insert.
# 'scaling' deliberately overshoots its capacity so the chain grows extra links.
FILTER_SPECS = {
    "nonscaling": dict(error=0.001, capacity=200_000, nonscaling=True, n_items=120_000),
    "scaling": dict(error=0.01, capacity=1_000, nonscaling=False, n_items=20_000),
    "tiny": dict(error=0.05, capacity=1_000, nonscaling=True, n_items=400),
    "loose": dict(error=0.2, capacity=50_000, nonscaling=True, n_items=45_000),
}

WIDTH = 25


def _random_keys(rng, count, width=WIDTH, alphabet=None):
    """Fixed-width printable-ASCII keys, standing in for character n-grams."""
    if alphabet is None:
        alphabet = np.frombuffer(
            b"abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,-",
            dtype=np.uint8,
        )
    idx = rng.integers(0, len(alphabet), (count, width))
    return [row.tobytes() for row in alphabet[idx].astype(np.uint8)]


def _ragged_keys(rng, count):
    """Variable-length keys, including multi-byte UTF-8 and embedded NULs."""
    out = []
    for i in range(count):
        n = int(rng.integers(0, 40))
        raw = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        if i % 7 == 0:
            raw = ("naïve café ☕ " * 3)[: n + 1].encode()
        out.append(raw)
    return out


def _insert(client, key, items, batch=50_000):
    bf = client.bf()
    for i in range(0, len(items), batch):
        bf.madd(key, *items[i : i + batch])


@pytest.fixture(scope="session")
def redis_server(tmp_path_factory):
    if not harness.available():
        pytest.skip("redis-server / redisbloom.so not built (run ./install_redis.sh)")
    workdir = tmp_path_factory.mktemp("redis")
    with harness.RedisBloomServer(workdir) as server:
        yield server


@pytest.fixture(scope="session")
def redis_client(redis_server):
    import redis

    return redis.Redis(host=redis_server.host, port=redis_server.port)


@pytest.fixture(scope="session")
def dumps(redis_server, redis_client, tmp_path_factory):
    """Build every filter variant, dump it, and return the sample key sets."""
    import dataportraits

    outdir = tmp_path_factory.mktemp("dumps")
    rng = np.random.default_rng(20260726)
    records = {}

    for name, spec in FILTER_SPECS.items():
        key = f"{name}.{WIDTH}-1.bf"
        args = [key, spec["error"], spec["capacity"]]
        if spec["nonscaling"]:
            args.append("NONSCALING")
        redis_client.execute_command("BF.RESERVE", *args)

        members = _random_keys(rng, spec["n_items"])
        if name == "nonscaling":
            # Mix in real n-grams and ragged/unicode keys so the dump covers the
            # variable-length hashing path too.
            text = dataportraits.datasketch.code_proc.proc_code(SAMPLE_TEXT)
            members += [
                text[i : i + WIDTH].encode() for i in range(len(text) - WIDTH + 1)
            ]
            members += _ragged_keys(rng, 2_000)

        _insert(redis_client, key, members)

        path = str(outdir / key)
        if spec["nonscaling"]:
            # Prefer data-portraits' own writer so the file under test comes from
            # the same code path as the production artifacts.
            sketch = dataportraits.RedisBFSketch(
                redis_server.host, redis_server.port, key, WIDTH
            )
            sketch.to_file(path, verbose=False)
        else:
            # to_file() cannot dump a grown chain: stats() unpacks the header
            # with a struct fixed at one link. Same layout, written directly.
            harness.dump_to_parts(redis_client, key, path)

        nonmembers = _random_keys(rng, max(5_000, spec["n_items"] // 4))
        records[name] = {
            "path": path,
            "key": key,
            "members": members,
            "nonmembers": nonmembers,
            "spec": spec,
        }

    return records


@pytest.fixture(scope="session")
def split_dump(redis_server, redis_client, dumps, tmp_path_factory):
    """The same filter re-dumped into many small parts.

    Exercises cross-part offset routing with the identical on-disk layout a
    >2 GiB dump produces, without needing gigabytes to do it.
    """
    outdir = tmp_path_factory.mktemp("split")
    record = dumps["nonscaling"]
    path = str(outdir / record["key"])
    harness.resplit_dump(record["path"], path, part_size=16 * 1024)
    return {**record, "path": path}


@pytest.fixture(scope="session")
def big_dump(redis_server, redis_client, tmp_path_factory):
    """A filter over 2 GiB, so data-portraits actually splits it into parts."""
    if os.environ.get("BFMMAP_SKIP_BIG"):
        pytest.skip("BFMMAP_SKIP_BIG set")

    import dataportraits

    outdir = tmp_path_factory.mktemp("big")
    key = f"big.{WIDTH}-1.bf"
    # 1.4e9 * 14.3776 bits / 8 ~= 2.5 GiB, which crosses the 2 GiB part boundary.
    redis_client.execute_command("BF.RESERVE", key, 0.001, 1_400_000_000, "NONSCALING")

    rng = np.random.default_rng(99)
    members = _random_keys(rng, 50_000)
    _insert(redis_client, key, members)

    path = str(outdir / key)
    sketch = dataportraits.RedisBFSketch(
        redis_server.host, redis_server.port, key, WIDTH
    )
    sketch.to_file(path, verbose=False)

    record = {
        "path": path,
        "key": key,
        "members": members,
        "nonmembers": _random_keys(rng, 50_000),
    }
    yield record

    redis_client.delete(key)
