#pragma once
#include <string>
#include <vector>
#include <msgpack.hpp>

// Message types for multiplexing on the same socket
enum class MessageType : uint8_t {
    REGISTER = 0,
    HEARTBEAT = 1,
    TOPOLOGY_ASSIGNMENT = 2
};

struct RegisterPayload {
    uint8_t type = static_cast<uint8_t>(MessageType::REGISTER);
    size_t available_ram_mb;
    int listen_port; // Port this worker will bind its PULL socket to in Phase 3
    MSGPACK_DEFINE(type, available_ram_mb, listen_port);
};

struct HeartbeatPayload {
    uint8_t type = static_cast<uint8_t>(MessageType::HEARTBEAT);
    MSGPACK_DEFINE(type);
};

// Dev B's topology structures
struct LayerMetadata {
    std::string name;
    size_t size_bytes;
    MSGPACK_DEFINE(name, size_bytes);
};

struct AssignedTopology {
    uint8_t type = static_cast<uint8_t>(MessageType::TOPOLOGY_ASSIGNMENT);
    std::string worker_id;
    std::vector<LayerMetadata> layers_to_map;
    std::string next_node_ip; 
    int next_node_port;
    MSGPACK_DEFINE(type, worker_id, layers_to_map, next_node_ip, next_node_port);
};