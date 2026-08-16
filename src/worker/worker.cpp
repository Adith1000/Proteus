#include <zmq.hpp>
#include <iostream>
#include <chrono>
#include "network/protocol.hpp"

using clock_type = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: ./worker <node_id> <ram_mb>\n";
        return 1;
    }

    std::string node_id = argv[1];
    size_t ram_mb = std::stoull(argv[2]);

    std::cout.setf(std::ios::unitbuf); // flush every log line -- usually piped, not a tty

    zmq::context_t ctx(1);
    zmq::socket_t dealer(ctx, zmq::socket_type::dealer);
    
    // Explicitly set identity BEFORE connecting
    dealer.set(zmq::sockopt::routing_id, node_id);
    dealer.connect("tcp://localhost:5555");

    // 1. Send Registration
    RegisterPayload reg_payload{static_cast<uint8_t>(MessageType::REGISTER), ram_mb, 5556};
    msgpack::sbuffer sbuf;
    msgpack::pack(sbuf, reg_payload);
    
    zmq::message_t empty_msg;
    zmq::message_t payload_msg(sbuf.data(), sbuf.size());
    
    dealer.send(empty_msg, zmq::send_flags::sndmore);
    dealer.send(payload_msg, zmq::send_flags::none);
    
    std::cout << "[Worker " << node_id << "] Registered with " << ram_mb << " MB RAM.\n";

    zmq::pollitem_t items[] = { { static_cast<void*>(dealer), 0, ZMQ_POLLIN, 0 } };
    auto last_heartbeat_sent = clock_type::now();

    // 2. Main Event Loop
    while (true) {
        // Poll heavily, but never block longer than what's needed for the next heartbeat
        zmq::poll(items, 1, std::chrono::milliseconds(100));
        auto now = clock_type::now();

        // Process incoming assignments from Control Plane
        if (items[0].revents & ZMQ_POLLIN) {
            zmq::message_t recv_empty, recv_payload;
            dealer.recv(recv_empty, zmq::recv_flags::none);
            dealer.recv(recv_payload, zmq::recv_flags::none);

            msgpack::object_handle oh = msgpack::unpack(static_cast<const char*>(recv_payload.data()), recv_payload.size());
            msgpack::object obj = oh.get();

            if (obj.type == msgpack::type::ARRAY && obj.via.array.size > 0) {
                if (obj.via.array.ptr[0].as<uint8_t>() == static_cast<uint8_t>(MessageType::TOPOLOGY_ASSIGNMENT)) {
                    AssignedTopology assignment;
                    obj.convert(assignment);
                    std::cout << "[Worker " << node_id << "] Received assignment! Pushing to " 
                              << assignment.next_node_ip << ":" << assignment.next_node_port << "\n";
                }
            }
        }

        // Fire Heartbeat every 500ms
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_heartbeat_sent).count() >= 500) {
            HeartbeatPayload hb{static_cast<uint8_t>(MessageType::HEARTBEAT)};
            msgpack::sbuffer hb_buf;
            msgpack::pack(hb_buf, hb);

            zmq::message_t hb_empty;
            zmq::message_t hb_payload(hb_buf.data(), hb_buf.size());

            dealer.send(hb_empty, zmq::send_flags::sndmore);
            dealer.send(hb_payload, zmq::send_flags::none);
            last_heartbeat_sent = now;
        }
    }
    return 0;
}