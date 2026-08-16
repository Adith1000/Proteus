// worker.cpp
//
// Day 1's registration/heartbeat handshake with control_plane, extended
// with the actual thing a worker is for: loading its assigned shard,
// running its layer range via ShardRunner (src/compute/forward.hpp), and
// passing activations to the next worker over a ZMQ PUSH/PULL data-plane
// link -- kept deliberately separate from the ROUTER/DEALER control-plane
// link (see the runbook: a slow control message must never stall
// inference, and a large activation payload must never delay a
// heartbeat).
//
// The four workers in a run form a ring: worker N's "next hop" is worker
// 1, so a token sampled by the last (has_head) worker flows back around
// to the first (has_embedding) worker to start the next decode step,
// without needing a separate client process to shuttle it.
//
// Heartbeats run on their own thread against the control-plane `dealer`
// socket, independent of the compute+data-plane loop on the main thread
// -- so the UI's topology view shows a worker as alive for as long as
// the process is, not just until it starts computing. The two threads
// never touch the same socket: `dealer` belongs to the heartbeat thread
// only, `pull`/`push` belong to the main thread only, both drawn from
// the same thread-safe zmq::context_t. This is deliberately still not
// full fault-tolerance (nothing here reacts to control_plane detecting a
// dead peer) -- that's Day 6; this just keeps the liveness signal honest.
//
// Usage:
//   ./worker <node_id> <ram_mb> <shard.gguf> <listen_port> <next_ip> <next_port>
//            [--prompt "text"] [--n-predict N] [--max-ctx N]
//
// --prompt is only meaningful for the shard holding layer 0 (it owns
// token_embd.weight); every worker needs --n-predict to agree on how many
// rounds the ring runs for.

#include <zmq.hpp>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "network/protocol.hpp"

#include "forward.hpp"
#include "model_weights.hpp"
#include "llama.h"

using clock_type = std::chrono::steady_clock;

namespace {

enum class WireMsg : uint8_t { ACTIVATION = 0, TOKEN_ID = 1 };

void send_activation(zmq::socket_t& sock, const std::vector<float>& act, int n_tokens, int n_embd) {
    std::vector<uint8_t> buf(1 + 4 + 4 + act.size() * sizeof(float));
    uint8_t* p = buf.data();
    *p = static_cast<uint8_t>(WireMsg::ACTIVATION);
    p += 1;
    std::memcpy(p, &n_tokens, 4);
    p += 4;
    std::memcpy(p, &n_embd, 4);
    p += 4;
    std::memcpy(p, act.data(), act.size() * sizeof(float));
    zmq::message_t msg(buf.data(), buf.size());
    sock.send(msg, zmq::send_flags::none);
}

void send_token(zmq::socket_t& sock, int32_t token) {
    std::vector<uint8_t> buf(1 + 4);
    buf[0] = static_cast<uint8_t>(WireMsg::TOKEN_ID);
    std::memcpy(buf.data() + 1, &token, 4);
    zmq::message_t msg(buf.data(), buf.size());
    sock.send(msg, zmq::send_flags::none);
}

// Blocks until a message arrives, then decodes it. Exactly one of the two
// output pointers gets filled in depending on the wire tag.
void recv_message(zmq::socket_t& sock, std::vector<float>* out_activation, int* out_n_tokens,
                   int32_t* out_token) {
    zmq::message_t msg;
    auto res = sock.recv(msg, zmq::recv_flags::none);
    (void)res;
    const uint8_t* p = static_cast<const uint8_t*>(msg.data());
    WireMsg tag = static_cast<WireMsg>(p[0]);
    p += 1;
    if (tag == WireMsg::ACTIVATION) {
        int32_t n_tokens, n_embd;
        std::memcpy(&n_tokens, p, 4);
        p += 4;
        std::memcpy(&n_embd, p, 4);
        p += 4;
        out_activation->resize(static_cast<size_t>(n_tokens) * n_embd);
        std::memcpy(out_activation->data(), p, out_activation->size() * sizeof(float));
        *out_n_tokens = n_tokens;
    } else {
        std::memcpy(out_token, p, 4);
    }
}

// Registers once, then sends a HEARTBEAT every 500ms until told to stop.
// Owns `dealer` exclusively -- nothing else on any other thread may touch
// this socket, ZMQ sockets aren't safe to share across threads.
void run_heartbeat(zmq::socket_t& dealer, const std::string& node_id, size_t ram_mb, int listen_port,
                    std::atomic<bool>& stop) {
    RegisterPayload reg{static_cast<uint8_t>(MessageType::REGISTER), ram_mb, listen_port};
    msgpack::sbuffer sbuf;
    msgpack::pack(sbuf, reg);
    zmq::message_t empty_msg, payload_msg(sbuf.data(), sbuf.size());
    dealer.send(empty_msg, zmq::send_flags::sndmore);
    dealer.send(payload_msg, zmq::send_flags::none);
    std::cout << "[" << node_id << "] registered with control_plane (" << ram_mb << " MB)\n";

    while (!stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (stop.load()) break;

        HeartbeatPayload hb{static_cast<uint8_t>(MessageType::HEARTBEAT)};
        msgpack::sbuffer hb_buf;
        msgpack::pack(hb_buf, hb);
        zmq::message_t hb_empty, hb_payload(hb_buf.data(), hb_buf.size());
        dealer.send(hb_empty, zmq::send_flags::sndmore);
        dealer.send(hb_payload, zmq::send_flags::none);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: " << argv[0]
                  << " <node_id> <ram_mb> <shard.gguf> <listen_port> <next_ip> <next_port>"
                  << " [--prompt \"text\"] [--n-predict N] [--max-ctx N]\n";
        return 1;
    }
    std::string node_id = argv[1];
    size_t ram_mb = std::stoull(argv[2]);
    std::string shard_path = argv[3];
    std::string listen_port = argv[4];
    std::string next_ip = argv[5];
    std::string next_port = argv[6];

    std::string prompt;
    int n_predict = 24;
    int max_ctx = 128;
    for (int i = 7; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--n-predict" && i + 1 < argc) n_predict = std::stoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
    }

    std::cout.setf(std::ios::unitbuf);

    zmq::context_t zctx(1);
    zmq::socket_t dealer(zctx, zmq::socket_type::dealer);
    dealer.set(zmq::sockopt::routing_id, node_id);
    dealer.connect("tcp://localhost:5555");

    std::atomic<bool> stop_heartbeat{false};
    std::thread heartbeat_thread(run_heartbeat, std::ref(dealer), node_id, ram_mb, std::stoi(listen_port),
                                  std::ref(stop_heartbeat));

    try {
        // ---- load this worker's shard and build its layer-range runner ----
        ModelWeights model = load_model_weights(shard_path);
        std::cout << "[" << node_id << "] loaded " << shard_path << "  layers=" << model.layers.size()
                  << "  embed=" << model.has_embedding() << "  head=" << model.has_head() << "\n";
        ShardRunner runner(model, max_ctx);

        // ---- data plane: bind to receive, connect to send onward ----
        zmq::socket_t pull(zctx, zmq::socket_type::pull);
        pull.bind("tcp://*:" + listen_port);
        zmq::socket_t push(zctx, zmq::socket_type::push);
        push.connect("tcp://" + next_ip + ":" + next_port);

        // ---- tokenizer, loaded vocab-only, only if this worker needs it ----
        llama_model* vocab_model = nullptr;
        const llama_vocab* vocab = nullptr;
        if (model.has_embedding() || model.has_head()) {
            llama_backend_init();
            llama_model_params mp = llama_model_default_params();
            mp.vocab_only = true;
            vocab_model = llama_model_load_from_file(shard_path.c_str(), mp);
            if (!vocab_model) throw std::runtime_error("failed to load vocab from " + shard_path);
            vocab = llama_model_get_vocab(vocab_model);
        }

        auto argmax = [](const std::vector<float>& v) {
            int best = 0;
            for (size_t i = 1; i < v.size(); ++i)
                if (v[i] > v[best]) best = static_cast<int>(i);
            return best;
        };

        // ---- round 0 ----
        std::vector<float> activation;
        int n_tokens = 0;

        if (model.has_embedding()) {
            std::vector<llama_token> buf(prompt.size() + 16);
            int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), buf.data(),
                                        static_cast<int32_t>(buf.size()), true, true);
            if (n_tok < 0) throw std::runtime_error("tokenize buffer too small");
            std::vector<int32_t> tok32(buf.begin(), buf.begin() + n_tok);
            std::cout << "[" << node_id << "] prompt \"" << prompt << "\" (" << n_tok << " tokens)\n";
            activation = runner.forward(&tok32, nullptr);
            n_tokens = n_tok;
        } else {
            recv_message(pull, &activation, &n_tokens, nullptr);
            activation = runner.forward(nullptr, &activation);
        }

        if (model.has_head()) {
            int next_tok = argmax(activation);
            std::cout << "[" << node_id << "] generated: ";
            std::cout.flush();
            char piece[256];
            int n = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece), 0, true);
            if (n > 0) std::cout << std::string(piece, n);
            std::cout.flush();
            if (n_predict > 0) send_token(push, next_tok);
        } else {
            send_activation(push, activation, n_tokens, model.n_embd);
        }

        // ---- rounds 1..n_predict ----
        for (int round = 1; round <= n_predict; ++round) {
            if (model.has_embedding()) {
                int32_t tok;
                recv_message(pull, nullptr, nullptr, &tok);
                std::vector<int32_t> one = {tok};
                activation = runner.forward(&one, nullptr);
                n_tokens = 1; // stale from round 0's 6-token prefill otherwise -- lies in the outgoing header
            } else {
                recv_message(pull, &activation, &n_tokens, nullptr);
                activation = runner.forward(nullptr, &activation);
            }

            if (model.has_head()) {
                int next_tok = argmax(activation);
                bool is_final_round = (round == n_predict);
                if (!is_final_round) {
                    char piece[256];
                    int n = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece), 0, true);
                    if (n > 0) std::cout << std::string(piece, n);
                    std::cout.flush();
                    send_token(push, next_tok);
                }
            } else {
                send_activation(push, activation, n_tokens, model.n_embd);
            }
        }

        if (model.has_head()) std::cout << "\n[" << node_id << "] done\n";
        if (vocab_model) llama_model_free(vocab_model);

    } catch (const std::exception& e) {
        std::cerr << "[worker] error: " << e.what() << "\n";
        stop_heartbeat = true;
        heartbeat_thread.join();
        return 1;
    }

    stop_heartbeat = true;
    heartbeat_thread.join();
    return 0;
}
