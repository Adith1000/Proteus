# Proteus

A distributed LLM inference engine: a GGUF model is split by layer across
worker processes (pipeline parallelism), a 0/1-knapsack allocator decides
which nodes to use under strict RAM budgets, workers pass activations
over a ZMQ ring, and a control plane tracks liveness and serves a UI to
watch it all happen.

Everything below runs locally today, against TinyLlama-1.1B, on one
machine simulating several nodes as separate processes. A GCP + 30B+
model phase is designed but not yet executed — see [What's real right
now](#whats-real-right-now).

## Prerequisites

- macOS on Apple Silicon (paths below assume Homebrew at `/opt/homebrew`;
  adjust `CMAKE_PREFIX_PATH` in `CMakeLists.txt` for other platforms)
- `brew install cmake zeromq cppzmq msgpack-cxx`
- A C++17 compiler (Xcode command line tools)

## 1. Build llama.cpp (required — Proteus links against it)

Proteus does not reimplement transformer math or a tokenizer from
scratch: each worker's compute graph is hand-built with `ggml`, and
tokenization reuses llama.cpp's own vocab loader. Both come from a full
llama.cpp checkout that has to exist, built, at `llama.cpp/` in this
repo's root — it's gitignored, not part of this repo, and Proteus's own
`CMakeLists.txt` hardcodes paths into `llama.cpp/build/bin/`.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j8 --target llama-cli llama-completion
cd ../..
```

Building those two targets also builds the shared libraries Proteus
needs (`libggml*.dylib`, `libllama*.dylib`) as a byproduct, and gives you
`llama-cli` / `llama-completion` for reference — useful any time you want
to sanity-check Proteus's output against upstream llama.cpp directly.

## 2. Get a model

Any llama-architecture GGUF model works. TinyLlama-1.1B is small enough
to iterate on quickly:

```bash
mkdir -p llama.cpp/models/tinyllama
curl -L -o llama.cpp/models/tinyllama/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
```

## 3. Build Proteus

```bash
mkdir build && cd build
cmake ..
cmake --build . -j8
cd ..
```

This produces seven binaries in `build/`: `control_plane`, `worker`,
`allocator`, `gguf_shard`, `gguf_shard_check`, `single_shard_infer` (all
from `CMakeLists.txt`), plus the standalone learning tool
`experimental/gguf_inspect.cpp` if you compile it separately.

## Quickstart: run the full local pipeline

```bash
./scripts/run_local_demo.sh
```

This runs every step below against TinyLlama with a 4-node local ring,
then leaves `control_plane` and the 4 workers running in the background.
Open **http://localhost:8080** and watch the Topology panel go green,
then `tail -f /tmp/proteus_edge-4.log` to watch tokens stream out. Pass a
different prompt as the first argument:
`./scripts/run_local_demo.sh "The best way to learn C++ is"`.

The rest of this section explains what that script actually does, so you
can run it by hand, change the topology, or point it at your own model.

### a. Declare your candidate nodes

Edit `deploy/candidates.txt` (or `deploy/candidates_4node.txt`, used by
the quickstart script) — one `<id> <ram_mb>` pair per line:

```
edge-1     240
edge-2     240
edge-3     240
edge-4     240
edge-5     100
edge-6     150
```

You can also manage this list from the UI's **Resources** panel, which
adds two fields the plain-text format doesn't have — `type`
(`cloud`/`personal`/`lan`) and `network` (`wifi`/`ethernet`/`internet`/…)
— for your own bookkeeping and the Topology panel's hop labels. Saving
there writes `deploy/resources.json`; use the panel's "copy as
candidates.txt" button to feed the allocator below.

### b. Run the allocator

```bash
./build/allocator <model.gguf> deploy/candidates_4node.txt deploy/manifest_4node.txt
```

Picks the minimum-node subset (real 0/1 knapsack, not greedy) whose
combined RAM covers the model, then hands out contiguous layer ranges.
Prints exactly what it decided and why.

### c. Shard the model

```bash
./build/gguf_shard <model.gguf> deploy/manifest_4node.txt deploy/shards_4node
```

Writes one real, standalone GGUF file per worker into
`deploy/shards_4node/`. The shard holding layer 0 also gets
`token_embd.weight`; the shard holding the last layer also gets
`output_norm.weight` + `output.weight` — every shard is independently
loadable.

### d. Verify (cheap, worth doing every time)

```bash
./build/gguf_shard_check <model.gguf> deploy/manifest_4node.txt deploy/shards_4node
```

Independently re-derives the expected layer assignment from the
manifest and proves every shard's bytes exactly match the original —
not "the shard's metadata says it's fine."

### e. Launch the control plane

```bash
./build/control_plane
```

Starts the ZMQ control-plane (`tcp://*:5555`) and the UI + JSON API
(`http://localhost:8080`). Leave this running in its own terminal.

### f. Launch the workers, one per shard, in a ring

Each worker's "next hop" is the *next* worker in pipeline order, except
the last one, whose next hop wraps back to the first — that's what lets
a sampled token flow back around to keep decoding without a separate
client process. Only the layer-0 worker takes `--prompt`; every worker
needs the same `--n-predict`.

```bash
./build/worker edge-1 240 deploy/shards_4node/edge-1.gguf 7001 127.0.0.1 7002 \
  --prompt "The capital of France is" --n-predict 24 --max-ctx 128 &
./build/worker edge-2 240 deploy/shards_4node/edge-2.gguf 7002 127.0.0.1 7003 \
  --n-predict 24 --max-ctx 128 &
./build/worker edge-3 240 deploy/shards_4node/edge-3.gguf 7003 127.0.0.1 7004 \
  --n-predict 24 --max-ctx 128 &
./build/worker edge-4 240 deploy/shards_4node/edge-4.gguf 7004 127.0.0.1 7001 \
  --n-predict 24 --max-ctx 128 &
```

The worker holding the last layer (`edge-4` here) prints the generated
text to its own stdout as it goes.

## Watching it in the UI

Open `http://localhost:8080` while `control_plane` is running.

| panel | status | shows |
|---|---|---|
| **Topology** | real | live node list — layer range, RAM, alive/dead, inferred network per hop |
| **Resources** | real | editable candidate-node config (`deploy/resources.json`), persisted, feeds the allocator |
| **Console** | stub | will run a prompt end-to-end from the UI once remote process-launch exists |
| **Chaos** | stub | will kill a worker and time recovery once the control-plane reallocation step (Day 6) exists |
| **Metrics** | stub | will show real F16-vs-INT8 payload/latency numbers once the benchmark harness (Day 5) exists |

The stub panels say exactly what they're waiting on, in the UI itself —
they're not broken, they're not built yet.

## Debugging the compute engine in isolation

If output ever looks wrong after changing `src/compute/`, don't debug it
inside the 4-process pipeline first — isolate it:

```bash
./build/single_shard_infer <model.gguf> "<prompt>" [n_predict]
```

Runs the *entire* model in one process with no networking involved, so
any bug is either in the graph-building math or it isn't. Compare its
output against `llama.cpp/build/bin/llama-completion -m <model.gguf> -p
"<prompt>" -n <n> --temp 0 -no-cnv` (greedy, no chat template) — for the
same prompt they should match character-for-character.

## Project layout

```
include/network/protocol.hpp   wire messages shared by control_plane + worker
src/control/
  control_plane.cpp            heartbeat/liveness tracking + HTTP UI/API
  allocator.cpp                0/1 knapsack node selection + layer partition
src/worker/worker.cpp          loads a shard, runs its layers, ZMQ ring hop
src/sharding/
  gguf_common.hpp              from-scratch GGUF reader/writer (shared library)
  gguf_shard.cpp                splits a model into per-worker shard files
  gguf_shard_check.cpp          proves shards are byte-identical to the original
src/compute/
  model_weights.hpp             loads a shard's tensors into ggml, reads hparams
  forward.hpp                   the actual transformer graph + KV cache
  single_shard_infer.cpp        single-process reference/debug tool (see above)
ui/index.html                   the control-plane UI (single file, no build step)
deploy/                         candidate/resource configs + generated manifests+shards
experimental/gguf_inspect.cpp   standalone GGUF metadata inspector (learning tool)
scripts/run_local_demo.sh       automates the quickstart above
```

## What's real right now

- Local pipeline-parallel inference across N processes: **real**, verified
  byte-exact against a single-process reference.
- 0/1 knapsack allocation under RAM budgets: **real**.
- Byte-exact sharding + independent verification: **real**.
- Live liveness tracking + control UI: **real**.
- INT8 activation quantization, zero-copy transport, measured
  latency/payload numbers: **not yet** — the transport currently sends
  plain F32.
- Fault-tolerant recovery (kill a node, reroute, resume): **not yet** —
  `control_plane.cpp` detects a dropped node (500ms heartbeat, 1500ms
  timeout) but doesn't yet reallocate around it.
- A 30B+ model across real distributed (e.g. GCP) nodes: **not yet** —
  everything above has only run locally against TinyLlama-1.1B.

## Resurrecting deleted history

The control-plane/worker skeleton predates most of the above (see `git
log`) — if you ever find a piece of it missing on a fresh checkout, it's
usually just uncommitted-deleted in the working tree, recoverable with
`git checkout -- <path>`, not actually gone from history.
