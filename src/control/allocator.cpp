// allocator.cpp
//
// Decides which worker nodes run a model, and which contiguous layer range
// each one owns, under a hard per-node RAM budget.
//
// Two stages, deliberately kept separate:
//
//   1. NODE SELECTION -- a real 0/1 knapsack DP. Given more candidate edge
//      devices than the model strictly needs, pick the *smallest* subset
//      whose combined usable capacity covers the model's total layer
//      weight. This is genuine subset selection -- any combination of
//      nodes is a valid candidate cluster, there's no ordering constraint
//      here, so skipping a mid-sized node in favor of two smaller ones (or
//      vice versa) is a real decision a DP can get right that a greedy
//      scan over "candidates in file order" could get wrong.
//
//   2. LAYER PLACEMENT -- once the node set is fixed, layers must be handed
//      out as a contiguous range per node (a pipeline can't route around a
//      gap -- see the runbook for the worked example of why unconstrained
//      knapsack and pipeline contiguity don't mix). Under a fixed node
//      order, the optimal contiguous fill is a linear greedy scan: every
//      layer must go to *some* node in order, so there's no subset to
//      choose between -- the 0/1 decision per layer is just "does it still
//      fit in the current node," which greedy answers correctly for free.
//
// Build: part of the top-level CMake build (target: allocator)
// Run:   ./allocator <model.gguf> <candidates.txt> <manifest_out.txt> [--reserve-mb N]
//
// candidates.txt: one "<id> <ram_mb>" pair per line, '#' comments allowed.

#include "gguf_common.hpp"

#include <algorithm>
#include <climits>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gguf;

namespace {

struct Candidate {
    std::string id;
    int64_t ram_mb;
    int64_t usable_mb; // ram_mb minus the reserve, floored at 0
};

std::vector<Candidate> read_candidates(const std::string& path, int64_t reserve_mb) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("could not open candidates file " + path);
    std::vector<Candidate> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        Candidate c;
        if (!(iss >> c.id >> c.ram_mb)) continue;
        c.usable_mb = std::max<int64_t>(0, c.ram_mb - reserve_mb);
        out.push_back(c);
    }
    return out;
}

// Per-layer byte size = sum of every tensor named "blk.<N>.*" for that N,
// PLUS the boundary tensors whichever shard ends up owning layer 0 / the
// last layer will also have to carry (see gguf_shard.cpp): token_embd.weight
// folded into layer 0's cost, output_norm.weight + output.weight folded
// into the last layer's. Without this, the allocator would size the first
// and last nodes as if they only ever hold plain layers, and gguf_shard
// would then hand them a shard tens of MB bigger than planned -- a real
// gap in "strict RAM constraints", not just a cosmetic undercount.
std::vector<uint64_t> layer_byte_sizes(const GGUFFile& model, int num_layers) {
    std::vector<uint64_t> sizes(num_layers, 0);
    for (const auto& t : model.tensors) {
        auto idx = blk_index(t.name);
        if (idx && *idx >= 0 && *idx < num_layers) {
            sizes[*idx] += t.byte_size;
        } else if (!idx && t.name == "token_embd.weight" && num_layers > 0) {
            sizes[0] += t.byte_size;
        } else if (!idx && (t.name == "output_norm.weight" || t.name == "output.weight") && num_layers > 0) {
            sizes[num_layers - 1] += t.byte_size;
        }
    }
    return sizes;
}

// ---- stage 1: 0/1 knapsack -- minimum-count node subset covering target_mb ----

struct SelectionResult {
    bool feasible = false;
    std::vector<int> chosen; // indices into candidates, ascending (input order)
};

SelectionResult select_min_nodes(const std::vector<Candidate>& candidates, int64_t target_mb) {
    int n = static_cast<int>(candidates.size());
    int T = static_cast<int>(target_mb);
    const int INF = INT_MAX / 2;

    // dp[i][c] = min nodes from candidates[0..i-1] to reach usable capacity >= c.
    // Standard "at-least-target" 0/1 knapsack: taking item i-1 (capacity cap)
    // only needs the first i-1 items to cover (c - cap), clamped at 0 -- that
    // clamp is what keeps this O(n * T) instead of blowing up on a single
    // large-capacity node.
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(T + 1, INF));
    for (int i = 0; i <= n; ++i) dp[i][0] = 0;

    for (int i = 1; i <= n; ++i) {
        int64_t cap = candidates[i - 1].usable_mb;
        for (int c = 0; c <= T; ++c) {
            dp[i][c] = dp[i - 1][c]; // don't take candidate i-1
            int prev_c = static_cast<int>(std::max<int64_t>(0, c - cap));
            if (dp[i - 1][prev_c] + 1 < dp[i][c]) dp[i][c] = dp[i - 1][prev_c] + 1;
        }
    }

    SelectionResult result;
    result.feasible = dp[n][T] < INF;
    if (!result.feasible) return result;

    int c = T;
    for (int i = n; i >= 1; --i) {
        int64_t cap = candidates[i - 1].usable_mb;
        int prev_c = static_cast<int>(std::max<int64_t>(0, c - cap));
        if (dp[i][c] == dp[i - 1][c]) {
            continue; // skip was at least as good -- candidate i-1 not taken
        }
        result.chosen.push_back(i - 1); // take was strictly needed
        c = prev_c;
    }
    std::sort(result.chosen.begin(), result.chosen.end());
    return result;
}

// ---- stage 2: contiguous greedy fill, byte-exact, across the chosen nodes ----

struct PlacementResult {
    bool feasible = true;
    std::string failure_reason;
    std::vector<ManifestEntry> manifest;
};

PlacementResult place_layers(const std::vector<Candidate>& candidates,
                              const std::vector<int>& chosen,
                              const std::vector<uint64_t>& layer_bytes) {
    PlacementResult result;
    int num_layers = static_cast<int>(layer_bytes.size());
    int layer = 0;

    for (size_t k = 0; k < chosen.size() && layer < num_layers; ++k) {
        const Candidate& node = candidates[chosen[k]];
        uint64_t budget = static_cast<uint64_t>(node.usable_mb) * 1024ULL * 1024ULL;
        uint64_t used = 0;
        int start = layer;

        while (layer < num_layers && used + layer_bytes[layer] <= budget) {
            used += layer_bytes[layer];
            ++layer;
        }
        if (layer > start) result.manifest.push_back({node.id, start, layer - 1});
    }

    if (layer < num_layers) {
        result.feasible = false;
        std::ostringstream oss;
        oss << "ran out of node capacity with " << (num_layers - layer)
            << " layer(s) unplaced, starting at layer " << layer << " ("
            << human_size(layer_bytes[layer]) << ") -- add another candidate "
            << "or check for an oversized single layer";
        result.failure_reason = oss.str();
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <candidates.txt> <manifest_out.txt> [--reserve-mb N]\n";
        return 1;
    }
    std::string model_path = argv[1];
    std::string candidates_path = argv[2];
    std::string manifest_path = argv[3];
    int64_t reserve_mb = 64; // placeholder OS+runtime margin -- Day 3-4's compute engine
                              // will replace this with a real per-node KV-cache formula
    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--reserve-mb" && i + 1 < argc) reserve_mb = std::stoll(argv[++i]);
    }

    try {
        GGUFFile model = parse_gguf(model_path);
        if (!model.have_block_count) throw std::runtime_error("model has no <arch>.block_count key");
        int num_layers = static_cast<int>(model.block_count);

        std::vector<uint64_t> layer_bytes = layer_byte_sizes(model, num_layers);
        uint64_t total_bytes = 0;
        for (auto b : layer_bytes) total_bytes += b;
        int64_t target_mb = static_cast<int64_t>((total_bytes + (1024 * 1024 - 1)) / (1024 * 1024));

        std::vector<Candidate> candidates = read_candidates(candidates_path, reserve_mb);

        std::cout << "model: " << model_path << "  (" << num_layers << " layers, "
                  << human_size(total_bytes) << " total)\n";
        std::cout << "reserve per node: " << reserve_mb << " MB (OS + runtime + placeholder KV margin)\n\n";
        std::cout << "candidates:\n";
        for (auto& c : candidates)
            std::cout << "  " << c.id << "  ram=" << c.ram_mb << "MB  usable=" << c.usable_mb << "MB\n";
        std::cout << "\nneed >= " << target_mb << " MB combined usable capacity\n\n";

        SelectionResult sel = select_min_nodes(candidates, target_mb);
        if (!sel.feasible) {
            std::cerr << "INFEASIBLE: even using every candidate node, usable capacity falls short of "
                      << target_mb << " MB. Add more/bigger candidates.\n";
            return 1;
        }

        std::cout << "stage 1 (0/1 knapsack) selected " << sel.chosen.size() << " of "
                  << candidates.size() << " candidates:\n";
        int64_t selected_total = 0;
        for (int idx : sel.chosen) {
            std::cout << "  + " << candidates[idx].id << "  (" << candidates[idx].usable_mb << "MB usable)\n";
            selected_total += candidates[idx].usable_mb;
        }
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (std::find(sel.chosen.begin(), sel.chosen.end(), static_cast<int>(i)) == sel.chosen.end())
                std::cout << "  - " << candidates[i].id << "  (not needed)\n";
        }
        std::cout << "  combined usable: " << selected_total << " MB (target " << target_mb << " MB)\n\n";

        PlacementResult place = place_layers(candidates, sel.chosen, layer_bytes);
        if (!place.feasible) {
            std::cerr << "INFEASIBLE at placement stage: " << place.failure_reason << "\n";
            return 1;
        }

        std::cout << "stage 2 (contiguous fill) layer placement:\n";
        for (auto& e : place.manifest) {
            uint64_t bytes = 0;
            for (int l = e.layer_start; l <= e.layer_end; ++l) bytes += layer_bytes[l];
            std::cout << "  " << e.worker_id << "  layers " << e.layer_start << "-" << e.layer_end << "  ("
                      << (e.layer_end - e.layer_start + 1) << " layers, " << human_size(bytes) << ")\n";
        }

        write_manifest(manifest_path, place.manifest);
        std::cout << "\nmanifest written to " << manifest_path << "\n";

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
