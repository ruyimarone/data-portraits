"""Spin up a real redis-server with RedisBloom 2.4.3 to act as the oracle."""

import glob
import os
import socket
import subprocess
import sys
import time

PORTRAITS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PORTRAITS not in sys.path:
    sys.path.insert(0, PORTRAITS)


def redis_server_binary():
    path = os.path.join(PORTRAITS, "redis-stable", "bin", "redis-server")
    return path if os.path.exists(path) else None


def redisbloom_module():
    """Find redisbloom.so. RedisBloom names the build dir after the detected
    arch, so it is linux-x64-release on Intel and linux-arm64v8-release here."""
    hits = glob.glob(os.path.join(PORTRAITS, "RedisBloom", "bin", "*", "redisbloom.so"))
    return hits[0] if hits else None


def available():
    return bool(redis_server_binary() and redisbloom_module())


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RedisBloomServer:
    """A throwaway redis-server with the bloom module loaded."""

    def __init__(self, workdir):
        self.workdir = str(workdir)
        self.port = _free_port()
        self.host = "127.0.0.1"
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            [
                redis_server_binary(),
                "--port", str(self.port),
                "--bind", self.host,
                "--dir", self.workdir,
                "--save", "",
                "--appendonly", "no",
                "--daemonize", "no",
                "--loadmodule", redisbloom_module(),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        import redis

        client = redis.Redis(host=self.host, port=self.port)
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"redis-server exited: {self.proc.stdout.read()}")
            try:
                client.ping()
                return self
            except redis.exceptions.ConnectionError:
                time.sleep(0.05)
        raise RuntimeError("redis-server did not come up within 30s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def scandump(client, key, iterator):
    """BF.SCANDUMP without hiredis decoding, as data-portraits does it."""
    import redis

    return client.execute_command(
        "BF.SCANDUMP", key, iterator, **{redis.client.NEVER_DECODE: []}
    )


def dump_to_parts(client, key, path, max_bytes=2 * 1024**3):
    """Write the same on-disk layout as ``RedisBFSketch.to_file``.

    Needed because ``to_file`` calls ``stats()``, which unpacks the header with a
    struct hardcoded to exactly one chain link and raises on anything else. All
    the published portraits are NONSCALING and so single-link, but a grown
    scaling chain cannot be dumped by that code at all.

    ``max_bytes`` is exposed so tests can force a multi-part split cheaply.
    """
    import json
    import os

    blocks = []
    part_num = 0
    current = 0
    iterator = 0
    part_path = f"{path}.part{part_num}.bin"
    f = open(part_path, "wb")
    try:
        while True:
            iterator, data = scandump(client, key, iterator)
            if iterator == 0:
                break
            if current + len(data) > max_bytes:
                f.close()
                part_num += 1
                part_path = f"{path}.part{part_num}.bin"
                f = open(part_path, "wb")
                current = 0
            blocks.append(
                {
                    "iter": iterator,
                    "block_num": len(blocks),
                    "block_size": len(data),
                    "part_file": os.path.basename(part_path),
                }
            )
            f.write(data)
            current += len(data)
    finally:
        f.close()

    with open(path, "w") as meta:
        json.dump({"blocks": blocks, "key": key}, meta, indent=2)
    return path


def resplit_dump(src_path, dst_path, part_size):
    """Rewrite a dump into parts of ``part_size`` bytes.

    RedisBloom hands out 16 MiB SCANDUMP chunks, so a small filter can never be
    split into many parts at dump time. The layout is just a header followed by
    contiguous bits, so it can be recut at any byte boundary. Block iterators are
    recomputed the way RedisBloom numbers them: 1-based over the bit array, with
    the header block sitting at iterator 1.
    """
    import json
    import os

    from dataportraits.bfmmap.header import load_layout, parse_header

    layout = load_layout(src_path)
    with open(layout.parts[0][0], "rb") as f:
        header_blob = f.read(4096)
    header_len = parse_header(header_blob).header_bytes

    raw = bytearray()
    for i, (path, _) in enumerate(layout.parts):
        with open(path, "rb") as f:
            data = f.read()
        raw += data[header_len:] if i == 0 else data

    blocks = []
    part_num = 0
    written = 0

    def part_name(n):
        return f"{os.path.basename(dst_path)}.part{n}.bin"

    out = open(f"{dst_path}.part0.bin", "wb")
    out.write(header_blob[:header_len])
    blocks.append(
        {"iter": 1, "block_num": 0, "block_size": header_len, "part_file": part_name(0)}
    )
    current = header_len
    try:
        for start in range(0, len(raw), part_size):
            chunk = raw[start : start + part_size]
            if current + len(chunk) > part_size and current > 0:
                out.close()
                part_num += 1
                out = open(f"{dst_path}.part{part_num}.bin", "wb")
                current = 0
            out.write(chunk)
            written += len(chunk)
            current += len(chunk)
            blocks.append(
                {
                    "iter": 1 + written,
                    "block_num": len(blocks),
                    "block_size": len(chunk),
                    "part_file": part_name(part_num),
                }
            )
    finally:
        out.close()

    with open(dst_path, "w") as meta:
        json.dump({"blocks": blocks, "key": os.path.basename(dst_path)}, meta, indent=2)
    return dst_path


def mexists(client, key, keys, batch=10000):
    """BF.MEXISTS over a long key list, batched the way data-portraits does."""
    bf = client.bf()
    out = []
    for i in range(0, len(keys), batch):
        out.extend(bf.mexists(key, *keys[i : i + batch]))
    return [bool(v) for v in out]
