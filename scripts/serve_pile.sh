#!/usr/bin/env bash
# The Pile portrait (26.8 GiB), served from disk. Gated repo: export HF_TOKEN for an account with access.
cd "$(dirname "$0")/.." && DS_HUB=mmarone/dataportraits-pile DS_WIDTH=50 DS_SERVER_PORT=${PORT:-8001} exec python server.py
