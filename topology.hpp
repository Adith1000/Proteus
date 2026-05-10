#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <msgpack.hpp>

// Message Types
enum class MsgType : int {
    REGISTER = 0,
    HEARTBEAT = 1,
    TOPOLOGY_ASSIGN = 2
};

// FIX: Tell MessagePack how to serialize this enum class
MSGPACK_ADD_ENUM(MsgType);

// Represents a node checking in with the master
struct NodeRegistration {
    std::string node_id;
    uint64_t available_ram_bytes;
    int num_cores;
    MSGPACK_DEFINE(node_id, available_ram_bytes, num_cores);
};

// Dev A's Over-The-Wire wrapper for incoming messages
struct NetworkMessage {
    MsgType type;
    NodeRegistration reg_payload; 
    MSGPACK_DEFINE(type, reg_payload);
};