// gguf_shard.cpp
//
// Splits a GGUF model into one shard file per line of a manifest (produced
// by src/control/allocator.cpp), each holding that worker's contiguous
// layer range plus its own valid GGUF header (magic, version, metadata,
// tensor descriptors) describing exactly what's in it. Every shard is a
// real, standalone GGUF file -- not a custom container -- which is what
// makes gguf_shard_check.cpp able to read them with the very same parser
// used on the original.
//
// Per-layer tensors ("blk.<N>.*") go to whichever shard owns that layer.
// The three global tensors are NOT layer tensors, but a pipeline can't
// actually run without them: whichever shard owns layer 0 also needs
// token_embd.weight (nothing upstream of it to hand it an activation --
// it has to turn token ids into one itself), and whichever shard owns the
// last layer also needs output_norm.weight + output.weight (nothing
// downstream to turn its activation into logits). Every other shard gets
// neither -- they only ever see and produce activations.
//
// Build: part of the top-level CMake build, or standalone:
//        g++ -std=c++17 -O2 -o gguf_shard gguf_shard.cpp
// Run:   ./gguf_shard model.gguf manifest.txt out_dir/
//
// manifest.txt: one "<worker_id> <layer_start> <layer_end>" line per
// shard (inclusive range), as written by allocator.cpp.

#include "gguf_common.hpp"

#include <iostream>

using namespace gguf;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> <manifest.txt> <output_dir>\n";
        return 1;
    }
    std::string input_path = argv[1];
    std::string manifest_path = argv[2];
    std::string output_dir = argv[3];

    try {
        GGUFFile src = parse_gguf(input_path);
        if (!src.have_block_count) {
            throw std::runtime_error("could not find a <architecture>.block_count key -- don't know the layer count");
        }
        int num_layers = static_cast<int>(src.block_count);
        std::vector<ManifestEntry> manifest = read_manifest(manifest_path);
        if (manifest.empty()) throw std::runtime_error("manifest " + manifest_path + " has no entries");

        std::filesystem::create_directories(output_dir);
        std::ifstream src_in(input_path, std::ios::binary);
        if (!src_in) throw std::runtime_error("could not reopen " + input_path);

        int total_blk_tensors = 0;
        for (auto& t : src.tensors) if (blk_index(t.name)) ++total_blk_tensors;
        int global_tensors = static_cast<int>(src.tensors.size()) - total_blk_tensors;

        std::cout << "source: " << input_path << "\n"
                  << "  architecture=" << src.architecture
                  << "  layers=" << src.block_count
                  << "  tensors=" << src.tensors.size()
                  << " (" << total_blk_tensors << " per-layer, " << global_tensors << " global)\n"
                  << "manifest: " << manifest_path << "  (" << manifest.size() << " shards)\n\n";

        int tensors_written = 0;
        int globals_written = 0;
        for (size_t s = 0; s < manifest.size(); ++s) {
            const ManifestEntry& m = manifest[s];
            int lo = m.layer_start, hi = m.layer_end;
            bool is_first_shard = (lo == 0);
            bool is_last_shard = (hi == num_layers - 1);

            std::vector<TensorInfo> shard_tensors;
            for (const auto& t : src.tensors) {
                auto idx = blk_index(t.name);
                if (idx) {
                    if (*idx >= lo && *idx <= hi) shard_tensors.push_back(t);
                    continue;
                }
                // global tensor -- only at the pipeline boundary that needs it
                if (is_first_shard && t.name == "token_embd.weight") {
                    shard_tensors.push_back(t);
                } else if (is_last_shard && (t.name == "output_norm.weight" || t.name == "output.weight")) {
                    shard_tensors.push_back(t);
                }
            }

            // Copy every original metadata entry verbatim (architecture,
            // tokenizer config, etc. -- a shard describes the same model,
            // just a slice of its weights), then append a few keys that
            // record exactly which slice this file is.
            std::vector<MetadataEntry> shard_meta = src.metadata;
            shard_meta.push_back(make_string_entry("sharding.worker_id", m.worker_id));
            shard_meta.push_back(make_u32_entry("sharding.shard_index", static_cast<uint32_t>(s)));
            shard_meta.push_back(make_u32_entry("sharding.shard_count", static_cast<uint32_t>(manifest.size())));
            shard_meta.push_back(make_u32_entry("sharding.layer_start", static_cast<uint32_t>(lo)));
            shard_meta.push_back(make_u32_entry("sharding.layer_end", static_cast<uint32_t>(hi)));
            shard_meta.push_back(make_string_entry(
                "sharding.source_file", std::filesystem::path(input_path).filename().string()));

            std::string out_path = (std::filesystem::path(output_dir) / (m.worker_id + ".gguf")).string();

            write_gguf_file(out_path, src.version, src.alignment, shard_meta, shard_tensors,
                             [&](const TensorInfo& t) { return read_tensor_bytes(src_in, src.data_start, t); });

            uint64_t bytes = 0;
            int blk_count = 0, global_count = 0;
            for (auto& t : shard_tensors) {
                bytes += t.byte_size;
                if (blk_index(t.name)) ++blk_count; else ++global_count;
            }

            std::cout << m.worker_id << ": layers " << lo << "-" << hi << "  tensors=" << shard_tensors.size()
                      << " (" << blk_count << " layer";
            if (global_count > 0) std::cout << " + " << global_count << " global";
            std::cout << ")  data=" << human_size(bytes) << "  -> " << out_path << "\n";

            tensors_written += blk_count;
            globals_written += global_count;
        }

        std::cout << "\n" << tensors_written << " of " << total_blk_tensors << " layer tensors written across "
                  << manifest.size() << " shards"
                  << (tensors_written == total_blk_tensors ? " (all accounted for)\n" : "  *** MISMATCH ***\n");
        std::cout << globals_written << " of " << global_tensors << " global tensors written"
                  << (globals_written == global_tensors ? " (all accounted for)\n" : "  *** MISMATCH ***\n");

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
