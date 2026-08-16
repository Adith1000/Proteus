// forward.hpp
//
// Builds and runs the ggml compute graph for whatever layer range a
// ModelWeights holds -- one RMSNorm -> QKV -> RoPE -> causal-GQA-attention
// -> residual -> RMSNorm -> SwiGLU-FFN -> residual block per owned layer,
// mirroring llama.cpp/src/models/llama.cpp + src/llama-graph.cpp's
// build_attn_mha exactly (see the session notes this was built from --
// every op sequence and shape here was copied from that source, not
// re-derived from memory).
//
// Deliberately NOT using llama_kv_cache's paged/multi-sequence machinery:
// this is one sequence, append-only, so two plain per-layer tensors
// (grown by writing into a view at the current position) are enough.
//
// No ggml-backend / gallocr here either -- gguf_init_from_file and
// ggml_init both hand back plain host-memory tensors with a real ->data
// pointer, and ggml_graph_compute_with_ctx computes directly against a
// ggml_context, so the whole backend-scheduler layer is unnecessary for a
// CPU-only, correctness-first implementation.

#pragma once

#include "ggml-cpu.h"
#include "ggml.h"
#include "model_weights.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace detail {
struct GgmlCtxDeleter { void operator()(ggml_context* c) const { if (c) ggml_free(c); } };
using GgmlCtxPtr = std::unique_ptr<ggml_context, GgmlCtxDeleter>;
} // namespace detail

// LLAMA_ROPE_TYPE_NORM (mode 0) -- TinyLlama uses the original interleaved-pair
// RoPE, not the NeoX-style split-half variant (see include/llama.h + how
// llama_model_rope_type resolves LLM_ARCH_LLAMA).
constexpr int kRopeTypeNorm = 0;

class ShardRunner {
public:
    ShardRunner(ModelWeights& model, int max_ctx, int n_threads = 4)
        : model_(model), max_ctx_(max_ctx), n_threads_(n_threads) {
        size_t n_layers = model_.layers.size();
        // Each K/V tensor is [head_dim, n_head_kv, max_ctx] floats, times two
        // (K and V) times n_layers, plus a little metadata overhead.
        size_t kv_bytes = 2ull * n_layers * static_cast<size_t>(model_.head_dim) *
                           static_cast<size_t>(model_.n_head_kv) * static_cast<size_t>(max_ctx_) * sizeof(float);
        ggml_init_params kp{};
        kp.mem_size = kv_bytes + n_layers * 2 * ggml_tensor_overhead() + 4096;
        kp.mem_buffer = nullptr;
        kp.no_alloc = false;
        kv_ctx_ = detail::GgmlCtxPtr(ggml_init(kp));
        if (!kv_ctx_) throw std::runtime_error("failed to allocate KV cache context");

        k_cache_.resize(n_layers);
        v_cache_.resize(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            k_cache_[i] = ggml_new_tensor_3d(kv_ctx_.get(), GGML_TYPE_F32, model_.head_dim, model_.n_head_kv, max_ctx_);
            v_cache_[i] = ggml_new_tensor_3d(kv_ctx_.get(), GGML_TYPE_F32, model_.head_dim, model_.n_head_kv, max_ctx_);
        }
    }

    int current_position() const { return cur_pos_; }

    // Exactly one of `tokens` / `input_activation` must be non-null, matching
    // whether this shard owns the embedding (model_.has_embedding()).
    // Returns: logits for the LAST token only [n_vocab] if model_.has_head(),
    // otherwise the full activation for every token just processed
    // [n_embd * n_tokens], flattened row-major (token-major, i.e. token t's
    // n_embd values are contiguous).
    std::vector<float> forward(const std::vector<int32_t>* tokens, const std::vector<float>* input_activation) {
        int n_tokens = tokens ? static_cast<int>(tokens->size())
                               : static_cast<int>(input_activation->size() / model_.n_embd);
        if (n_tokens <= 0) throw std::runtime_error("forward() called with zero tokens");
        if (cur_pos_ + n_tokens > max_ctx_) throw std::runtime_error("exceeded max_ctx in ShardRunner::forward");

        const int n_kv = cur_pos_ + n_tokens;

        // Rough per-call budget: every intermediate tensor's data, generously
        // over-provisioned. Fine at TinyLlama's scale (n_embd=2048-ish); would
        // need to scale with n_embd/n_ff for a much bigger model.
        size_t mem_size = 64ull * 1024 * 1024 + static_cast<size_t>(n_tokens) * static_cast<size_t>(n_kv) *
                                                     static_cast<size_t>(model_.n_head) * sizeof(float) * 4;
        ggml_init_params gp{};
        gp.mem_size = mem_size;
        gp.mem_buffer = nullptr;
        gp.no_alloc = false;
        detail::GgmlCtxPtr gctx(ggml_init(gp));
        if (!gctx) throw std::runtime_error("failed to allocate per-call graph context");
        ggml_context* ctx = gctx.get();

        // ---- inputs ----
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        for (int t = 0; t < n_tokens; ++t) reinterpret_cast<int32_t*>(inp_pos->data)[t] = cur_pos_ + t;

        ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
        {
            float* md = reinterpret_cast<float*>(mask->data);
            for (int t = 0; t < n_tokens; ++t) {
                int query_pos = cur_pos_ + t;
                for (int k = 0; k < n_kv; ++k) {
                    md[static_cast<size_t>(t) * n_kv + k] = (k <= query_pos) ? 0.0f : -std::numeric_limits<float>::infinity();
                }
            }
        }

        ggml_tensor* inpL;
        if (tokens) {
            if (!model_.has_embedding()) throw std::runtime_error("token input given but this shard has no token_embd");
            ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            for (int t = 0; t < n_tokens; ++t) reinterpret_cast<int32_t*>(tok_ids->data)[t] = (*tokens)[t];
            inpL = ggml_get_rows(ctx, model_.tok_embd, tok_ids); // [n_embd, n_tokens]
        } else {
            if (!input_activation) throw std::runtime_error("neither tokens nor input_activation given");
            inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model_.n_embd, n_tokens);
            std::memcpy(inpL->data, input_activation->data(), input_activation->size() * sizeof(float));
        }

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(model_.head_dim));
        ggml_cgraph* gf = ggml_new_graph(ctx);

        for (size_t li = 0; li < model_.layers.size(); ++li) {
            const LayerWeights& L = model_.layers[li];
            ggml_tensor* inpSA = inpL;

            // -- pre-attention RMSNorm --
            ggml_tensor* cur = ggml_rms_norm(ctx, inpL, model_.rms_eps);
            cur = ggml_mul(ctx, cur, L.attn_norm);

            // -- QKV projections --
            ggml_tensor* Qcur = ggml_mul_mat(ctx, L.wq, cur); // [n_embd, n_tokens]
            ggml_tensor* Kcur = ggml_mul_mat(ctx, L.wk, cur); // [n_head_kv*head_dim, n_tokens]
            ggml_tensor* Vcur = ggml_mul_mat(ctx, L.wv, cur); // [n_head_kv*head_dim, n_tokens]

            Qcur = ggml_reshape_3d(ctx, Qcur, model_.head_dim, model_.n_head, n_tokens);
            Kcur = ggml_reshape_3d(ctx, Kcur, model_.head_dim, model_.n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx, Vcur, model_.head_dim, model_.n_head_kv, n_tokens);

            // -- RoPE on Q and K --
            Qcur = ggml_rope_ext(ctx, Qcur, inp_pos, nullptr, model_.head_dim, kRopeTypeNorm, model_.n_ctx_orig,
                                  model_.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            Kcur = ggml_rope_ext(ctx, Kcur, inp_pos, nullptr, model_.head_dim, kRopeTypeNorm, model_.n_ctx_orig,
                                  model_.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

            // -- write this step's K/V into the persistent per-layer cache --
            ggml_tensor* k_dst = ggml_view_3d(ctx, k_cache_[li], model_.head_dim, model_.n_head_kv, n_tokens,
                                               k_cache_[li]->nb[1], k_cache_[li]->nb[2],
                                               static_cast<size_t>(cur_pos_) * k_cache_[li]->nb[2]);
            ggml_tensor* v_dst = ggml_view_3d(ctx, v_cache_[li], model_.head_dim, model_.n_head_kv, n_tokens,
                                               v_cache_[li]->nb[1], v_cache_[li]->nb[2],
                                               static_cast<size_t>(cur_pos_) * v_cache_[li]->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, Kcur, k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, Vcur, v_dst));

            // -- read the full valid KV range back for attention --
            ggml_tensor* k_full = ggml_view_3d(ctx, k_cache_[li], model_.head_dim, model_.n_head_kv, n_kv,
                                                k_cache_[li]->nb[1], k_cache_[li]->nb[2], 0);
            ggml_tensor* v_full = ggml_view_3d(ctx, v_cache_[li], model_.head_dim, model_.n_head_kv, n_kv,
                                                v_cache_[li]->nb[1], v_cache_[li]->nb[2], 0);

            // -- attention (mirrors llm_graph_context::build_attn_mha's non-flash path exactly) --
            ggml_tensor* q = ggml_permute(ctx, Qcur, 0, 2, 1, 3);   // [head_dim, n_tokens, n_head]
            ggml_tensor* k = ggml_permute(ctx, k_full, 0, 2, 1, 3); // [head_dim, n_kv, n_head_kv]
            ggml_tensor* v = ggml_permute(ctx, v_full, 0, 2, 1, 3); // [head_dim, n_kv, n_head_kv]

            ggml_tensor* kq = ggml_mul_mat(ctx, k, q); // [n_kv, n_tokens, n_head] (GQA-broadcast over n_head_kv)
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);

            ggml_tensor* v_t = ggml_cont(ctx, ggml_transpose(ctx, v)); // [n_kv, head_dim, n_head_kv]
            ggml_tensor* kqv = ggml_mul_mat(ctx, v_t, kq);             // [head_dim, n_tokens, n_head]

            cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);                          // [head_dim, n_head, n_tokens]
            cur = ggml_cont_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2]); // [n_embd, n_tokens]
            cur = ggml_mul_mat(ctx, L.wo, cur);                                // [n_embd, n_tokens]

            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA); // residual

            // -- post-attention RMSNorm --
            cur = ggml_rms_norm(ctx, ffn_inp, model_.rms_eps);
            cur = ggml_mul(ctx, cur, L.ffn_norm);

            // -- SwiGLU FFN: down( silu(gate(x)) * up(x) ) --
            ggml_tensor* gate = ggml_mul_mat(ctx, L.ffn_gate, cur);
            ggml_tensor* up = ggml_mul_mat(ctx, L.ffn_up, cur);
            gate = ggml_silu(ctx, gate);
            cur = ggml_mul(ctx, gate, up);
            cur = ggml_mul_mat(ctx, L.ffn_down, cur);

            cur = ggml_add(ctx, cur, ffn_inp); // residual
            inpL = cur;
        }

        ggml_tensor* result;
        if (model_.has_head()) {
            ggml_tensor* cur = ggml_rms_norm(ctx, inpL, model_.rms_eps);
            cur = ggml_mul(ctx, cur, model_.output_norm);
            result = ggml_mul_mat(ctx, model_.output, cur); // [n_vocab, n_tokens]
        } else {
            result = inpL; // [n_embd, n_tokens] -- handed to the next worker
        }

        ggml_build_forward_expand(gf, result);
        ggml_status status = ggml_graph_compute_with_ctx(ctx, gf, n_threads_);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml_graph_compute_with_ctx failed");

        std::vector<float> out;
        if (model_.has_head()) {
            // only the last token's row -- that's the only one generation needs
            int n_vocab = static_cast<int>(result->ne[0]);
            out.resize(n_vocab);
            const float* row = reinterpret_cast<const float*>(result->data) +
                                static_cast<size_t>(n_tokens - 1) * n_vocab;
            std::memcpy(out.data(), row, n_vocab * sizeof(float));
        } else {
            size_t total = static_cast<size_t>(model_.n_embd) * n_tokens;
            out.resize(total);
            std::memcpy(out.data(), result->data, total * sizeof(float));
        }

        cur_pos_ += n_tokens;
        return out;
    }

private:
    ModelWeights& model_;
    int max_ctx_;
    int n_threads_;
    int cur_pos_ = 0;
    detail::GgmlCtxPtr kv_ctx_;
    std::vector<ggml_tensor*> k_cache_;
    std::vector<ggml_tensor*> v_cache_;
};
