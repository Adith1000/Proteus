// wire_protocol.hpp
//
// The data-plane wire format for activation/token messages passed
// between adjacent workers -- extracted out of worker.cpp so
// bench_transport.cpp can measure the *exact* send/receive code path a
// real worker uses, not a reimplementation that could silently drift
// from it.
//
// --transport controls what an activation tensor looks like on the wire
// between two workers, independent of the compute engine (which always
// works in F32 -- quantization is purely a transport-layer squeeze,
// applied on send and undone on receive):
//   f32   4 bytes/element, lossless (the default -- this is what Day 3/4's
//         byte-exact verification ran against, so it stays untouched)
//   f16   2 bytes/element, lossless-ish (IEEE 754 half precision, via
//         ggml's own ggml_fp32_to_fp16 -- not hand-rolled)
//   int8  1 byte/element + a 4-byte per-message scale, lossy (symmetric
//         absmax quantization) -- this is the one that actually claims a
//         50% cut over f16, honestly, by construction (see README)

#pragma once

#include <zmq.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"

namespace wire {

enum class WireMsg : uint8_t { ACTIVATION = 0, TOKEN_ID = 1 };
enum class Transport : uint8_t { F32 = 0, F16 = 1, INT8 = 2 };

inline Transport parse_transport(const std::string& s) {
    if (s == "f32") return Transport::F32;
    if (s == "f16") return Transport::F16;
    if (s == "int8") return Transport::INT8;
    throw std::runtime_error("unknown transport '" + s + "' (want f32, f16, or int8)");
}

// Exact on-wire byte size for one activation message, header included --
// deterministic, no need to measure it: n_embd elements at this
// transport's width, plus the fixed header (and the INT8 scale).
inline size_t wire_size(size_t n_elements, Transport t) {
    size_t header = 1 + 1 + 4 + 4;
    switch (t) {
        case Transport::F32:  return header + n_elements * 4;
        case Transport::F16:  return header + n_elements * 2;
        case Transport::INT8: return header + 4 + n_elements * 1;
    }
    return header;
}

// Symmetric absmax quantization: one scale per message, shared across
// every element. Simple, and enough to make an honest 4x-vs-int8 payload
// claim -- a real production system would want per-channel scales to
// bound the accuracy loss better, which is a real, statable tradeoff.
inline void quantize_int8(const float* data, size_t n, float& out_scale, int8_t* out) {
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(data[i]));
    out_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        int q = static_cast<int>(std::lround(data[i] / out_scale));
        out[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
}

inline void dequantize_int8(const int8_t* data, size_t n, float scale, float* out) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(data[i]) * scale;
}

// Zero-copy: hands libzmq the buffer directly with a deleter instead of
// the 2-arg zmq::message_t constructor, which copies into ZMQ's own
// internal buffer first. `buf` must be heap-allocated with `new[]` --
// ownership transfers to the message on construction.
inline zmq::message_t take_ownership(uint8_t* buf, size_t size) {
    return zmq::message_t(buf, size, [](void* data, void*) { delete[] static_cast<uint8_t*>(data); });
}

inline void send_activation(zmq::socket_t& sock, const std::vector<float>& act, int n_tokens, int n_embd,
                             Transport transport) {
    size_t n = act.size();
    size_t total = wire_size(n, transport);
    size_t header = 1 + 1 + 4 + 4;

    uint8_t* buf = new uint8_t[total];
    uint8_t* p = buf;
    *p++ = static_cast<uint8_t>(WireMsg::ACTIVATION);
    *p++ = static_cast<uint8_t>(transport);
    std::memcpy(p, &n_tokens, 4);
    p += 4;
    std::memcpy(p, &n_embd, 4);
    p += 4;

    if (transport == Transport::F32) {
        std::memcpy(p, act.data(), n * sizeof(float));
    } else if (transport == Transport::F16) {
        ggml_fp32_to_fp16_row(act.data(), reinterpret_cast<ggml_fp16_t*>(p), static_cast<int64_t>(n));
    } else {
        float scale;
        quantize_int8(act.data(), n, scale, reinterpret_cast<int8_t*>(p + 4));
        std::memcpy(p, &scale, 4);
    }
    (void)header;

    zmq::message_t msg = take_ownership(buf, total);
    sock.send(msg, zmq::send_flags::none);
}

inline void send_token(zmq::socket_t& sock, int32_t token) {
    uint8_t* buf = new uint8_t[1 + 4];
    buf[0] = static_cast<uint8_t>(WireMsg::TOKEN_ID);
    std::memcpy(buf + 1, &token, 4);
    zmq::message_t msg = take_ownership(buf, 1 + 4);
    sock.send(msg, zmq::send_flags::none);
}

// Blocks until a message arrives, then decodes it -- dequantizing back to
// F32 first if needed, so the compute engine never has to know what the
// wire dtype was. Exactly one of the two output pointers gets filled in
// depending on the wire tag. Returns the message's on-wire byte size (for
// the benchmark harness; 0 for a TOKEN_ID message).
inline size_t recv_message(zmq::socket_t& sock, std::vector<float>* out_activation, int* out_n_tokens,
                            int32_t* out_token) {
    zmq::message_t msg;
    auto res = sock.recv(msg, zmq::recv_flags::none);
    (void)res;
    const uint8_t* p = static_cast<const uint8_t*>(msg.data());
    WireMsg tag = static_cast<WireMsg>(p[0]);
    p += 1;
    if (tag == WireMsg::ACTIVATION) {
        Transport transport = static_cast<Transport>(*p);
        p += 1;
        int32_t n_tokens, n_embd;
        std::memcpy(&n_tokens, p, 4);
        p += 4;
        std::memcpy(&n_embd, p, 4);
        p += 4;
        size_t n = static_cast<size_t>(n_tokens) * n_embd;
        out_activation->resize(n);

        if (transport == Transport::F32) {
            std::memcpy(out_activation->data(), p, n * sizeof(float));
        } else if (transport == Transport::F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(p), out_activation->data(),
                                   static_cast<int64_t>(n));
        } else {
            float scale;
            std::memcpy(&scale, p, 4);
            dequantize_int8(reinterpret_cast<const int8_t*>(p + 4), n, scale, out_activation->data());
        }
        *out_n_tokens = n_tokens;
        return msg.size();
    } else {
        std::memcpy(out_token, p, 4);
        return 0;
    }
}

} // namespace wire
