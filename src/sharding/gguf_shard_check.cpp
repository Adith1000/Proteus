// gguf_shard_check.cpp
//
// Proves that the shard files named in a manifest (as produced by
// gguf_shard, from src/control/allocator.cpp's output) contain exactly the
// same bytes as the corresponding tensors in the original model -- not
// "the shard's metadata says it's fine", but an independent re-derivation
// and a byte-for-byte comparison.
//
// It does three separate checks:
//   1. completeness  - every per-layer tensor, plus the three global
//                       tensors (token_embd, output_norm, output), appears
//                       in exactly one shard (no tensor missing, none
//                       duplicated)
//   2. placement      - each layer tensor landed in the shard the
//                       *manifest* says it should have, and each global
//                       tensor landed only in the shard that's actually
//                       allowed to have it (token_embd in the layer-0
//                       shard, output_norm/output in the last-layer
//                       shard) -- read fresh from the manifest here,
//                       independent of each shard's own self-reported
//                       sharding.* metadata
//   3. byte equality  - the tensor's raw bytes in the shard file match its
//                       raw bytes in the original file, exactly
//
// Build: part of the top-level CMake build, or standalone:
//        g++ -std=c++17 -O2 -o gguf_shard_check gguf_shard_check.cpp
// Run:   ./gguf_shard_check model.gguf manifest.txt shard_dir/

#include "gguf_common.hpp"

#include <iostream>

using namespace gguf;

namespace {
bool is_boundary_tensor(const std::string& name) {
    return name == "token_embd.weight" || name == "output_norm.weight" || name == "output.weight";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <original.gguf> <manifest.txt> <shard_dir>\n";
        return 1;
    }
    std::string original_path = argv[1];
    std::string manifest_path = argv[2];
    std::string shard_dir = argv[3];

    try {
        GGUFFile original = parse_gguf(original_path);
        if (!original.have_block_count) throw std::runtime_error("original file has no <architecture>.block_count key");
        int num_layers = static_cast<int>(original.block_count);

        std::vector<ManifestEntry> manifest = read_manifest(manifest_path);
        if (manifest.empty()) throw std::runtime_error("manifest " + manifest_path + " has no entries");

        std::ifstream original_in(original_path, std::ios::binary);
        if (!original_in) throw std::runtime_error("could not reopen " + original_path);

        std::map<std::string, const TensorInfo*> original_by_name;
        std::map<std::string, int> match_count;
        int total_expected = 0;
        for (auto& t : original.tensors) {
            if (blk_index(t.name) || is_boundary_tensor(t.name)) {
                original_by_name[t.name] = &t;
                match_count[t.name] = 0;
                ++total_expected;
            }
        }

        uint64_t total_bytes_checked = 0;
        int total_tensors_checked = 0;
        int problems = 0;

        for (const auto& m : manifest) {
            int lo = m.layer_start, hi = m.layer_end;
            bool is_first_shard = (lo == 0);
            bool is_last_shard = (hi == num_layers - 1);

            std::string shard_path = (std::filesystem::path(shard_dir) / (m.worker_id + ".gguf")).string();
            GGUFFile shard = parse_gguf(shard_path);
            std::ifstream shard_in(shard_path, std::ios::binary);
            if (!shard_in) throw std::runtime_error("could not open " + shard_path);

            std::cout << m.worker_id << " (manifest says layers " << lo << "-" << hi << "): "
                      << shard.tensors.size() << " tensors in " << shard_path << "\n";

            for (auto& st : shard.tensors) {
                auto idx = blk_index(st.name);
                if (idx) {
                    if (*idx < lo || *idx > hi) {
                        std::cout << "  ! " << st.name << " (layer " << *idx << ") is outside " << m.worker_id
                                  << "'s manifest range " << lo << "-" << hi << "\n";
                        ++problems;
                    }
                } else if (st.name == "token_embd.weight") {
                    if (!is_first_shard) {
                        std::cout << "  ! token_embd.weight in " << m.worker_id
                                  << ", which doesn't own layer 0\n";
                        ++problems;
                    }
                } else if (st.name == "output_norm.weight" || st.name == "output.weight") {
                    if (!is_last_shard) {
                        std::cout << "  ! " << st.name << " in " << m.worker_id
                                  << ", which doesn't own the last layer (" << (num_layers - 1) << ")\n";
                        ++problems;
                    }
                } else {
                    std::cout << "  ! unexpected tensor in shard: " << st.name << "\n";
                    ++problems;
                    continue;
                }

                auto it = original_by_name.find(st.name);
                if (it == original_by_name.end()) {
                    std::cout << "  ! " << st.name << " does not exist in the original file\n";
                    ++problems;
                    continue;
                }
                const TensorInfo& ot = *it->second;

                if (ot.dims != st.dims || ot.type_id != st.type_id || ot.byte_size != st.byte_size) {
                    std::cout << "  ! " << st.name << ": shape/type/size differs from the original\n";
                    ++problems;
                    continue;
                }

                std::vector<uint8_t> original_bytes = read_tensor_bytes(original_in, original.data_start, ot);
                std::vector<uint8_t> shard_bytes = read_tensor_bytes(shard_in, shard.data_start, st);

                if (original_bytes != shard_bytes) {
                    std::cout << "  ! " << st.name << ": " << st.byte_size << " bytes DO NOT MATCH the original\n";
                    ++problems;
                    continue;
                }

                total_bytes_checked += st.byte_size;
                ++total_tensors_checked;
                ++match_count[st.name];
            }
        }

        int missing = 0, duplicated = 0;
        for (auto& [name, count] : match_count) {
            if (count == 0) {
                std::cout << "  ! MISSING from every shard: " << name << "\n";
                ++missing;
            } else if (count > 1) {
                std::cout << "  ! DUPLICATED across shards (" << count << "x): " << name << "\n";
                ++duplicated;
            }
        }

        std::cout << "\n" << total_tensors_checked << " / " << total_expected
                  << " tensors verified byte-identical (" << human_size(total_bytes_checked) << ")\n";

        bool ok = (problems == 0 && missing == 0 && duplicated == 0 && total_tensors_checked == total_expected);
        std::cout << (ok ? "PASS: every shard's bytes exactly match the corresponding part of the original.\n"
                          : "FAIL: see issues listed above.\n");
        return ok ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
