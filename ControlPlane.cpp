#include <zmq.hpp>
#include <iostream>
#include <unordered_map>
#include <chrono>
#include "topology.hpp"

class ControlPlane {
private:
    zmq::context_t ctx{1};
    zmq::socket_t router{ctx, zmq::socket_type::router};
    
    enum class State { WAIT_FOR_NODES, ACTIVE, PAUSE_PIPELINE };
    State current_state = State::WAIT_FOR_NODES;

    std::unordered_map<std::string, std::chrono::steady_clock::time_point> heartbeats;
    std::unordered_map<std::string, NodeRegistration> active_nodes;

public:
    ControlPlane() {
        router.bind("tcp://*:5555");
        std::cout << "[Control] Master bound to tcp://*:5555. Waiting for workers...\n";
    }

    void run_event_loop() {
        while (true) {
            zmq::pollitem_t items[] = { { router, 0, ZMQ_POLLIN, 0 } };
            
            // Non-blocking poll: 500ms timeout for heartbeat checks
            zmq::poll(items, 1, std::chrono::milliseconds(500));

            if (items[0].revents & ZMQ_POLLIN) {
                handle_incoming_message();
            }

            check_heartbeats();
        }
    }

private:
    void handle_incoming_message() {
        zmq::message_t identity;
        zmq::message_t payload;
        
        // ZeroMQ ROUTER receives [Identity][Payload]
        auto res1 = router.recv(identity, zmq::recv_flags::none);
        auto res2 = router.recv(payload, zmq::recv_flags::none);
        if(!res1 || !res2) return;

        // Deserialization with MessagePack
        try {
            msgpack::object_handle oh = msgpack::unpack(static_cast<const char*>(payload.data()), payload.size());
            msgpack::object obj = oh.get();
            
            NetworkMessage msg;
            obj.convert(msg);

            std::string id_str(static_cast<const char*>(identity.data()), identity.size());

            if (msg.type == MsgType::REGISTER) {
                std::cout << "[Control] Node Joined: " << msg.reg_payload.node_id 
                          << " (" << msg.reg_payload.available_ram_bytes / (1024*1024) << " MB RAM)\n";
                active_nodes[msg.reg_payload.node_id] = msg.reg_payload;
                heartbeats[msg.reg_payload.node_id] = std::chrono::steady_clock::now();
                current_state = State::PAUSE_PIPELINE; // New node = topology change, pause data plane!
            } 
            else if (msg.type == MsgType::HEARTBEAT) {
                heartbeats[msg.reg_payload.node_id] = std::chrono::steady_clock::now();
            }

        } catch (const std::exception& e) {
            std::cerr << "[Control] Deserialization error: " << e.what() << "\n";
        }
    }

    void check_heartbeats() {
        auto now = std::chrono::steady_clock::now();
        for (auto it = heartbeats.begin(); it != heartbeats.end(); ) {
            // If 1500ms have passed without a heartbeat, consider it dead
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second).count() > 1500) {
                std::cout << "[Control] NODE DROPPED: " << it->first << ". Triggering PAUSE_PIPELINE.\n";
                
                active_nodes.erase(it->first);
                it = heartbeats.erase(it);
                
                current_state = State::PAUSE_PIPELINE;
                // TODO: Call Dev B's recalculate_topology() here.
            } else {
                ++it;
            }
        }
    }
};

int main() {
    ControlPlane cp;
    cp.run_event_loop();
    return 0;
}