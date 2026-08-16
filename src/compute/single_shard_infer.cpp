// single_shard_infer.cpp
//
// Day 3: one process, holding every layer of the model, running our own
// hand-built ggml compute graph (forward.hpp) rather than llama.cpp's
// llama_decode. The only piece of llama.cpp actually reused here is the
// tokenizer, loaded vocab-only (no weights) -- tokenization is orthogonal
// infrastructure, not part of what this project is proving.
//
// This exists to prove the compute engine is correct in isolation, on a
// single process, before Day 4 splits it across four.
//
// Build: part of the top-level CMake build (target: single_shard_infer)
// Run:   ./single_shard_infer <model.gguf> "<prompt>" [n_predict]

#include "forward.hpp"
#include "model_weights.hpp"

#include "llama.h"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> \"<prompt>\" [n_predict]\n";
        return 1;
    }
    std::string model_path = argv[1];
    std::string prompt = argv[2];
    int n_predict = argc > 3 ? std::atoi(argv[3]) : 32;

    try {
        // ---- tokenizer: llama.cpp's public API, vocab only, no weights loaded ----
        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model* vocab_model = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!vocab_model) throw std::runtime_error("failed to load vocab from " + model_path);
        const llama_vocab* vocab = llama_model_get_vocab(vocab_model);

        std::vector<llama_token> prompt_tokens(prompt.size() + 16);
        int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), prompt_tokens.data(),
                                    static_cast<int32_t>(prompt_tokens.size()), /*add_special=*/true,
                                    /*parse_special=*/true);
        if (n_tok < 0) throw std::runtime_error("tokenize buffer too small");
        prompt_tokens.resize(n_tok);

        std::cout << "prompt: \"" << prompt << "\"  (" << n_tok << " tokens)\n";

        // ---- our own compute engine: load weights + build graph ourselves ----
        ModelWeights model = load_model_weights(model_path);
        std::cout << "model: n_embd=" << model.n_embd << " n_head=" << model.n_head
                  << " n_head_kv=" << model.n_head_kv << " head_dim=" << model.head_dim << " n_ff=" << model.n_ff
                  << " n_layers=" << model.layers.size() << " rms_eps=" << model.rms_eps
                  << " rope_freq_base=" << model.rope_freq_base << "\n";
        if (!model.has_embedding() || !model.has_head()) {
            throw std::runtime_error("this file doesn't have both embedding and output tensors -- not a full model");
        }

        int max_ctx = n_tok + n_predict + 8;
        ShardRunner runner(model, max_ctx);

        // ---- prefill ----
        std::vector<int32_t> tok32(prompt_tokens.begin(), prompt_tokens.end());
        std::vector<float> logits = runner.forward(&tok32, nullptr);

        auto argmax = [](const std::vector<float>& v) {
            int best = 0;
            for (size_t i = 1; i < v.size(); ++i)
                if (v[i] > v[best]) best = static_cast<int>(i);
            return best;
        };

        std::cout << "\ngenerated: " << prompt;
        std::cout.flush();

        std::string full_output = prompt;
        for (int step = 0; step < n_predict; ++step) {
            int32_t next = argmax(logits);
            if (llama_vocab_is_eog(vocab, next)) {
                std::cout << "\n[eog]\n";
                break;
            }

            char piece[256];
            int n = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, true);
            if (n > 0) {
                std::string s(piece, n);
                std::cout << s;
                std::cout.flush();
                full_output += s;
            }

            std::vector<int32_t> next_tok = {next};
            logits = runner.forward(&next_tok, nullptr);
        }
        std::cout << "\n";

        llama_model_free(vocab_model);

    } catch (const std::exception& e) {
        std::cerr << "\nerror: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
