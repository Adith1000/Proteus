// model_weights.hpp
//
// Loads a GGUF file's tensors straight into compute-ready ggml_tensors
// (via ggml's own gguf.h loader -- this is a different concern from
// src/sharding/gguf_common.hpp, which reads structure for inspection and
// splitting, not for compute) and reads the "llama" architecture's
// hyperparameters off its metadata.
//
// Works on a *subset* of layers -- whatever "blk.N.*" tensors are
// actually present in the file -- which is exactly what a shard
// produced by gguf_shard looks like. The full, unsharded model is just
// the special case where every layer happens to be present.

#pragma once

#include "ggml.h"
#include "gguf.h"
#include "gguf_common.hpp" // reused only for gguf::blk_index()'s name parsing

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct LayerWeights {
    int index = -1; // the ORIGINAL model's layer index (not a local 0-based one)
    ggml_tensor* attn_norm = nullptr;
    ggml_tensor* wq = nullptr;
    ggml_tensor* wk = nullptr;
    ggml_tensor* wv = nullptr;
    ggml_tensor* wo = nullptr;
    ggml_tensor* ffn_norm = nullptr;
    ggml_tensor* ffn_gate = nullptr;
    ggml_tensor* ffn_up = nullptr;
    ggml_tensor* ffn_down = nullptr;
};

struct ModelWeights {
    ggml_context* ctx = nullptr; // owns every tensor's data for this file's lifetime

    // llama-architecture hyperparameters (see llama.cpp/src/llama-model.cpp's
    // load_hparams for the ground truth this mirrors)
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_ff = 0;
    int n_ctx_train = 0;
    int n_ctx_orig = 0;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.0f;

    std::vector<LayerWeights> layers; // present layers, sorted ascending by index

    // present only if this file is the pipeline's first/last shard
    ggml_tensor* tok_embd = nullptr;
    ggml_tensor* output_norm = nullptr;
    ggml_tensor* output = nullptr;

    bool has_embedding() const { return tok_embd != nullptr; }
    bool has_head() const { return output_norm != nullptr && output != nullptr; }
};

namespace detail {

inline uint32_t gguf_req_u32(gguf_context* g, const char* key, uint32_t def, bool required = false) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        if (required) throw std::runtime_error(std::string("missing required GGUF key: ") + key);
        return def;
    }
    return gguf_get_val_u32(g, id);
}

inline float gguf_req_f32(gguf_context* g, const char* key, float def) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    return gguf_get_val_f32(g, id);
}

} // namespace detail

inline ModelWeights load_model_weights(const std::string& path) {
    ModelWeights m;

    gguf_init_params params;
    params.no_alloc = false; // read tensor data straight into m.ctx's arena
    params.ctx = &m.ctx;
    gguf_context* g = gguf_init_from_file(path.c_str(), params);
    if (!g) throw std::runtime_error("failed to load GGUF weights from " + path);

    using namespace detail;
    m.n_embd      = gguf_req_u32(g, "llama.embedding_length", 0, true);
    m.n_head      = gguf_req_u32(g, "llama.attention.head_count", 0, true);
    m.n_head_kv   = gguf_req_u32(g, "llama.attention.head_count_kv", static_cast<uint32_t>(m.n_head));
    m.n_ff        = gguf_req_u32(g, "llama.feed_forward_length", 0, true);
    m.n_ctx_train = static_cast<int>(gguf_req_u32(g, "llama.context_length", 2048));
    m.n_ctx_orig  = static_cast<int>(gguf_req_u32(g, "llama.rope.scaling.original_context_length",
                                                   static_cast<uint32_t>(m.n_ctx_train)));
    m.rms_eps        = gguf_req_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    m.rope_freq_base = gguf_req_f32(g, "llama.rope.freq_base", 10000.0f);
    uint32_t default_head_dim = m.n_head > 0 ? static_cast<uint32_t>(m.n_embd / m.n_head) : 0;
    m.head_dim = static_cast<int>(gguf_req_u32(g, "llama.attention.key_length", default_head_dim));

    // Discover which layer indices are actually present (a shard only has some).
    std::map<int, LayerWeights> by_idx;
    int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_tensors; ++i) {
        std::string name = gguf_get_tensor_name(g, i);
        auto idx = gguf::blk_index(name);
        if (idx) by_idx[*idx]; // default-construct an entry
    }

    for (auto& entry : by_idx) {
        const int idx = entry.first;
        LayerWeights& lw = entry.second;
        lw.index = idx;
        auto get = [&](const char* suffix) -> ggml_tensor* {
            std::string full = "blk." + std::to_string(idx) + "." + suffix;
            return ggml_get_tensor(m.ctx, full.c_str());
        };
        lw.attn_norm = get("attn_norm.weight");
        lw.wq        = get("attn_q.weight");
        lw.wk        = get("attn_k.weight");
        lw.wv        = get("attn_v.weight");
        lw.wo        = get("attn_output.weight");
        lw.ffn_norm  = get("ffn_norm.weight");
        lw.ffn_gate  = get("ffn_gate.weight");
        lw.ffn_up    = get("ffn_up.weight");
        lw.ffn_down  = get("ffn_down.weight");
        if (!lw.attn_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo ||
            !lw.ffn_norm || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) {
            throw std::runtime_error("layer " + std::to_string(idx) + " in " + path + " is missing a tensor");
        }
        m.layers.push_back(lw);
    }
    std::sort(m.layers.begin(), m.layers.end(), [](const LayerWeights& a, const LayerWeights& b) {
        return a.index < b.index;
    });

    m.tok_embd     = ggml_get_tensor(m.ctx, "token_embd.weight");
    m.output_norm  = ggml_get_tensor(m.ctx, "output_norm.weight");
    m.output       = ggml_get_tensor(m.ctx, "output.weight");
    if (!m.output && m.tok_embd) m.output = m.tok_embd; // tied-embedding fallback

    // Deliberately not calling gguf_free(g): metadata lookups are done, and
    // we don't want any ambiguity about whether it aliases m.ctx's tensor
    // data. The leak is a few KB for a short-lived process.

    if (m.layers.empty()) throw std::runtime_error(path + " contains no blk.N layer tensors");

    return m;
}
