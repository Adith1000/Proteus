// bench_transport.cpp
//
// Measures real wall-clock send-to-receive latency for an activation
// message under each transport mode (f32 / f16 / int8), using the exact
// same wire::send_activation / wire::recv_message code a real worker
// calls -- not a reimplementation.
//
// Single process: a PUSH socket connects to 127.0.0.1:<port>, a PULL
// socket binds that same port, so traffic genuinely goes out through the
// OS network stack over TCP loopback and back in -- which means a
// pf/dnctl traffic-shaping rule bound to that port actually applies, the
// same way it would to real cross-machine traffic. No shaping is applied
// by this program itself; that's set up externally (see README).
//
// Usage: ./bench_transport <port> <n_embd> <n_trials>

#include <zmq.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "wire_protocol.hpp"

using clock_type = std::chrono::steady_clock;

namespace {

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
    return v[idx];
}

const char* mode_name(wire::Transport t) {
    switch (t) {
        case wire::Transport::F32: return "f32";
        case wire::Transport::F16: return "f16";
        case wire::Transport::INT8: return "int8";
    }
    return "?";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <port> <n_embd> <n_trials>\n";
        return 1;
    }
    int port = std::stoi(argv[1]);
    int n_embd = std::stoi(argv[2]);
    int n_trials = std::stoi(argv[3]);

    zmq::context_t ctx(1);
    zmq::socket_t pull(ctx, zmq::socket_type::pull);
    pull.bind("tcp://127.0.0.1:" + std::to_string(port));
    zmq::socket_t push(ctx, zmq::socket_type::push);
    push.connect("tcp://127.0.0.1:" + std::to_string(port));
    std::this_thread::sleep_for(std::chrono::milliseconds(200)); // let the loopback connection establish

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> act(n_embd);
    for (auto& v : act) v = dist(rng);

    std::cout << "port=" << port << "  n_embd=" << n_embd << "  n_trials=" << n_trials << "\n";

    for (auto mode : {wire::Transport::F32, wire::Transport::F16, wire::Transport::INT8}) {
        // warmup -- exclude connection/TLB/cache warmup effects from the timed trials
        for (int i = 0; i < 5; ++i) {
            wire::send_activation(push, act, 1, n_embd, mode);
            std::vector<float> recv_act;
            int nt;
            wire::recv_message(pull, &recv_act, &nt, nullptr);
        }

        std::vector<double> times_ms;
        times_ms.reserve(n_trials);
        for (int i = 0; i < n_trials; ++i) {
            auto t0 = clock_type::now();
            wire::send_activation(push, act, 1, n_embd, mode);
            std::vector<float> recv_act;
            int nt;
            wire::recv_message(pull, &recv_act, &nt, nullptr);
            auto t1 = clock_type::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        size_t bytes = wire::wire_size(static_cast<size_t>(n_embd), mode);
        double med = percentile(times_ms, 0.5);
        double p95 = percentile(times_ms, 0.95);
        std::printf("  %-5s  wire=%6zu bytes  median=%9.3f ms  p95=%9.3f ms\n", mode_name(mode), bytes, med, p95);
    }

    return 0;
}
