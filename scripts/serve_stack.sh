#!/usr/bin/env bash
# The Stack portrait (25.1 GiB), served from disk.
cd "$(dirname "$0")/.." && DS_HUB=mmarone/portraits-sketch-stack.50-50.bf DS_WIDTH=50 DS_SERVER_PORT=${PORT:-8002} exec python server.py
