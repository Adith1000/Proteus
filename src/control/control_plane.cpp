#include <zmq.hpp>
#include <iostream>
#include <unordered_map>
#include <chrono>
#include "network/protocol.hpp"

using clock_type = std::chrono::steady_clock;

enum class ClusterState { STARTING, ASSIGNING_TOPOLOGY, READY, PAUSE_PIPELINE };

struct WorkerState {
    size_t available_ram_mb;
    int data_port;
    clock_type::time_point last_heartbeat;
};

int main() {
    std::cout.setf(std::ios::unitbuf); // flush every log line -- this runs long-lived and is usually piped, not a tty
    zmq::context_t ctx(1);
    zmq::socket_t router(ctx, zmq::socket_type::router);
    router.bind("tcp://*:5555");

    std::unordered_map<std::string, WorkerState> cluster;
    ClusterState state = ClusterState::STARTING;

    zmq::pollitem_t items[] = { { static_cast<void*>(router), 0, ZMQ_POLLIN, 0 } };

    std::cout << "[Control] Orchestrator started on tcp://*:5555\n";

    while (true) {
        // Poll with 500ms timeout
        zmq::poll(items, 1, std::chrono::milliseconds(500));

        auto now = clock_type::now();

        // 1. Process Incoming Messages
        if (items[0].revents & ZMQ_POLLIN) {
            zmq::message_t identity_msg, empty_msg, payload_msg;
            router.recv(identity_msg, zmq::recv_flags::none);
            router.recv(empty_msg, zmq::recv_flags::none);
            router.recv(payload_msg, zmq::recv_flags::none);

            std::string identity(static_cast<char*>(identity_msg.data()), identity_msg.size());

            // Unpack just enough to read the message type
            msgpack::object_handle oh = msgpack::unpack(static_cast<const char*>(payload_msg.data()), payload_msg.size());
            msgpack::object obj = oh.get();
            
            // Extract the raw array to check the first element (the MessageType)
            if (obj.type == msgpack::type::ARRAY && obj.via.array.size > 0) {
                uint8_t msg_type = obj.via.array.ptr[0].as<uint8_t>();

                if (msg_type == static_cast<uint8_t>(MessageType::REGISTER)) {
                    RegisterPayload reg;
                    obj.convert(reg);
                    cluster[identity] = {reg.available_ram_mb, reg.listen_port, now};
                    std::cout << "[Control] Node registered: " << identity 
                              << " (" << reg.available_ram_mb << " MB)\n";
                } 
                else if (msg_type == static_cast<uint8_t>(MessageType::HEARTBEAT)) {
                    if (cluster.find(identity) != cluster.end()) {
                        cluster[identity].last_heartbeat = now;
                    }
                }
            }
        }

        // 2. Heartbeat Reaper & State Transitions
        for (auto it = cluster.begin(); it != cluster.end(); ) {
            auto ms_since_last = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second.last_heartbeat).count();
            if (ms_since_last > 1500) {
                std::cerr << "[Control] CRITICAL: Node " << it->first << " dropped out. Heartbeat timeout.\n";
                it = cluster.erase(it);
                
                if (state == ClusterState::READY) {
                    state = ClusterState::PAUSE_PIPELINE;
                    std::cout << "[Control] Transitioned to PAUSE_PIPELINE. Awaiting topology recalculation.\n";
                    // TODO: Trigger Dev B's allocator to re-distribute layers among remaining nodes
                }
            } else {
                ++it;
            }
        }
    }
    return 0;
}