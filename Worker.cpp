#include <zmq.hpp>
#include <iostream>
#include <thread>
#include <chrono>
#include <random>
#include "topology.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./worker <NODE_ID>\n";
        return 1;
    }
    std::string node_id = argv[1];

    zmq::context_t ctx{1};
    zmq::socket_t dealer{ctx, zmq::socket_type::dealer};
    
    // Set socket identity (crucial for ROUTER to route back correctly later)
    dealer.set(zmq::sockopt::routing_id, node_id);
    dealer.connect("tcp://127.0.0.1:5555");

    std::cout << "[Worker " << node_id << "] Connected to Master.\n";

    // Build Registration Message
    NetworkMessage reg_msg;
    reg_msg.type = MsgType::REGISTER;
    reg_msg.reg_payload = { node_id, 8ULL * 1024 * 1024 * 1024, 8 }; // 8GB RAM Mock

    // Serialize and send
    msgpack::sbuffer sbuf;
    msgpack::pack(sbuf, reg_msg);
    dealer.send(zmq::message_t(sbuf.data(), sbuf.size()), zmq::send_flags::none);

    // Heartbeat Loop
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        
        NetworkMessage beat_msg;
        beat_msg.type = MsgType::HEARTBEAT;
        beat_msg.reg_payload.node_id = node_id;

        msgpack::sbuffer hbuf;
        msgpack::pack(hbuf, beat_msg);
        dealer.send(zmq::message_t(hbuf.data(), hbuf.size()), zmq::send_flags::none);
    }

    return 0;
}