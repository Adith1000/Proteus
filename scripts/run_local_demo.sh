#!/usr/bin/env bash
# Runs the full local Proteus pipeline against TinyLlama, end to end:
# allocator -> shard -> verify -> control_plane -> 4 workers in a ring.
#
# This is executable documentation for README.md's "Quickstart" section
# -- if you want to understand each step (or change the topology), read
# that section; this script just automates it with fixed 4-node config.
#
# Usage: scripts/run_local_demo.sh ["prompt"] [n_predict]
#
# Assumes: build/ already built, and TinyLlama already downloaded (see
# README.md steps 1-3). Leaves control_plane and the 4 workers running
# in the background; nothing here blocks or tails their output for you.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL="llama.cpp/models/tinyllama/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
PROMPT="${1:-The capital of France is}"
N_PREDICT="${2:-24}"

if [ ! -f "$MODEL" ]; then
    echo "error: model not found at $MODEL -- see README.md step 2" >&2
    exit 1
fi
if [ ! -x build/control_plane ]; then
    echo "error: build/ not built yet -- see README.md step 3" >&2
    exit 1
fi

echo "== allocator =="
./build/allocator "$MODEL" deploy/candidates_4node.txt deploy/manifest_4node.txt

echo ""
echo "== shard =="
./build/gguf_shard "$MODEL" deploy/manifest_4node.txt deploy/shards_4node

echo ""
echo "== verify =="
./build/gguf_shard_check "$MODEL" deploy/manifest_4node.txt deploy/shards_4node

echo ""
echo "== control plane =="
pkill -f "build/control_plane" 2>/dev/null || true
sleep 0.3
./build/control_plane > /tmp/proteus_control_plane.log 2>&1 &
sleep 1
echo "control_plane running (pid $!) -- UI at http://localhost:8080"

echo ""
echo "== workers: edge-1 -> edge-2 -> edge-3 -> edge-4 -> edge-1 (ring) =="
pkill -f "build/worker" 2>/dev/null || true
sleep 0.3
./build/worker edge-1 240 deploy/shards_4node/edge-1.gguf 7001 127.0.0.1 7002 \
    --prompt "$PROMPT" --n-predict "$N_PREDICT" --max-ctx 128 > /tmp/proteus_edge-1.log 2>&1 &
./build/worker edge-2 240 deploy/shards_4node/edge-2.gguf 7002 127.0.0.1 7003 \
    --n-predict "$N_PREDICT" --max-ctx 128 > /tmp/proteus_edge-2.log 2>&1 &
./build/worker edge-3 240 deploy/shards_4node/edge-3.gguf 7003 127.0.0.1 7004 \
    --n-predict "$N_PREDICT" --max-ctx 128 > /tmp/proteus_edge-3.log 2>&1 &
./build/worker edge-4 240 deploy/shards_4node/edge-4.gguf 7004 127.0.0.1 7001 \
    --n-predict "$N_PREDICT" --max-ctx 128 > /tmp/proteus_edge-4.log 2>&1 &

echo ""
echo "workers launched with prompt: \"$PROMPT\" (n_predict=$N_PREDICT)"
echo "  watch generation:  tail -f /tmp/proteus_edge-4.log"
echo "  watch topology:    open http://localhost:8080"
echo "  control_plane keeps running after the workers finish -- stop it with:"
echo "    pkill -f 'build/control_plane'"
