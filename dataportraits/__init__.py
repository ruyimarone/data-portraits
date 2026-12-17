from .datasketch import BFSketch, MmapBFSketch, RedisBFSketch


def from_hub(hf_hub_path, host="localhost", port="8899",
            key=None, overwrite=False, verbose=False, backend="redis"):
    # backend="mmap" queries the downloaded dump in place; no Redis server needed
    if backend == "mmap":
        return MmapBFSketch.from_hub(hf_hub_path=hf_hub_path, key=key, verbose=verbose)
    assert backend == "redis", f"Unknown backend `{backend}`, expected 'redis' or 'mmap'"
    return RedisBFSketch.from_hub(hf_hub_path=hf_hub_path, host=host, port=port,
                                   key=key, overwrite=overwrite, verbose=verbose)
