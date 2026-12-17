#!/usr/bin/env bash
# The Stack v2 portrait (107.1 GiB), served from disk.
cd "$(dirname "$0")/.." && DS_HUB=mmarone/portraits-sketch-stackv2.50-50.bf DS_WIDTH=50 DS_SERVER_PORT=${PORT:-8003} exec python server.py
