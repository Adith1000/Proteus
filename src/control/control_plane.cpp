#include <zmq.hpp>
#include <iostream>
#include <unordered_map>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include "network/protocol.hpp"

#include "httplib.h"
#include <nlohmann/json.hpp>

using clock_type = std::chrono::steady_clock;
using json = nlohmann::json;
namespace fs = std::filesystem;

enum class ClusterState { STARTING, ASSIGNING_TOPOLOGY, READY, PAUSE_PIPELINE };

struct WorkerState {
    size_t available_ram_mb;
    int data_port;
    clock_type::time_point last_heartbeat;
};

// ---------------------------------------------------------------------
// deploy/resources.json -- the declared candidate-resource pool (id,
// type, host, ram, network), edited from the UI. This is CONFIG, not
// live state: a resource can be listed here whether or not a worker
// process is currently registered for it. See it as the input to
// allocator.cpp's candidates.txt, richer by two descriptive fields
// (type, network) the allocator doesn't consume yet -- they're for the
// human operator and the UI's topology view, not (yet) a constraint the
// knapsack respects.
// ---------------------------------------------------------------------

const std::string kResourcesPath = "deploy/resources.json";

json load_resources() {
    std::ifstream in(kResourcesPath);
    if (!in) return json::array();
    try {
        json j;
        in >> j;
        return j.is_array() ? j : json::array();
    } catch (...) {
        return json::array();
    }
}

void save_resources(const json& arr) {
    fs::create_directories("deploy");
    std::ofstream out(kResourcesPath);
    out << arr.dump(2);
}

// ---------------------------------------------------------------------
// deploy/manifest*.txt -- whichever the allocator+gguf_shard pipeline
// most recently produced (see src/control/allocator.cpp). Parsed fresh
// on every request, not cached, so re-running the allocator and hitting
// refresh in the UI is enough to see the new layer assignment.
// ---------------------------------------------------------------------

json load_latest_manifest() {
    json result;
    result["source_file"] = nullptr;
    result["shards"] = json::array();

    std::string best_path;
    fs::file_time_type best_time{};
    bool found = false;
    if (fs::exists("deploy")) {
        for (auto& entry : fs::directory_iterator("deploy")) {
            if (!entry.is_regular_file()) continue;
            std::string name = entry.path().filename().string();
            if (name.rfind("manifest", 0) == 0 && entry.path().extension() == ".txt") {
                auto t = fs::last_write_time(entry);
                if (!found || t > best_time) {
                    best_time = t;
                    best_path = entry.path().string();
                    found = true;
                }
            }
        }
    }
    if (!found) return result;

    std::ifstream in(best_path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string id;
        int lo, hi;
        if (iss >> id >> lo >> hi) {
            result["shards"].push_back({{"worker_id", id}, {"layer_start", lo}, {"layer_end", hi}});
        }
    }
    result["source_file"] = best_path;
    return result;
}

// ---------------------------------------------------------------------
// HTTP+JSON API and static UI, on its own thread. Reads `cluster` under
// `cluster_mutex` -- the only state genuinely shared with the ZMQ loop
// on the main thread. Everything else (resources.json, manifest files)
// is read straight from disk per-request, no in-memory sharing needed.
// ---------------------------------------------------------------------

void run_http_server(std::unordered_map<std::string, WorkerState>& cluster, std::mutex& cluster_mutex,
                      int http_port, const std::string& ui_dir) {
    httplib::Server svr;

    svr.Get("/api/status", [&](const httplib::Request&, httplib::Response& res) {
        auto now = clock_type::now();
        json j;
        j["now_ms"] = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        j["workers"] = json::array();
        {
            std::lock_guard<std::mutex> lock(cluster_mutex);
            for (auto& [id, w] : cluster) {
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - w.last_heartbeat).count();
                j["workers"].push_back({{"id", id},
                                         {"ram_mb", w.available_ram_mb},
                                         {"port", w.data_port},
                                         {"ms_since_heartbeat", ms},
                                         {"alive", ms <= 1500}});
            }
        }
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/api/resources", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(load_resources().dump(), "application/json");
    });

    svr.Post("/api/resources", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json j = json::parse(req.body);
            if (!j.is_array()) throw std::runtime_error("body must be a JSON array of resources");
            for (auto& r : j) {
                if (!r.contains("id") || !r.contains("ram_mb"))
                    throw std::runtime_error("each resource needs at least id and ram_mb");
            }
            save_resources(j);
            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Get("/api/manifest", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(load_latest_manifest().dump(), "application/json");
    });

    svr.set_mount_point("/", ui_dir);

    std::cout << "[Control] UI + API on http://localhost:" << http_port << "/\n";
    svr.listen("0.0.0.0", http_port);
}

int main(int argc, char** argv) {
    std::cout.setf(std::ios::unitbuf); // flush every log line -- this runs long-lived and is usually piped, not a tty

    int http_port = 8080;
    std::string ui_dir = "ui";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--http-port" && i + 1 < argc) http_port = std::stoi(argv[++i]);
        else if (a == "--ui-dir" && i + 1 < argc) ui_dir = argv[++i];
    }

    zmq::context_t ctx(1);
    zmq::socket_t router(ctx, zmq::socket_type::router);
    router.bind("tcp://*:5555");

    std::unordered_map<std::string, WorkerState> cluster;
    std::mutex cluster_mutex;
    ClusterState state = ClusterState::STARTING;

    std::thread http_thread(run_http_server, std::ref(cluster), std::ref(cluster_mutex), http_port, ui_dir);
    http_thread.detach();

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
                    {
                        std::lock_guard<std::mutex> lock(cluster_mutex);
                        cluster[identity] = {reg.available_ram_mb, reg.listen_port, now};
                    }
                    std::cout << "[Control] Node registered: " << identity
                              << " (" << reg.available_ram_mb << " MB)\n";
                }
                else if (msg_type == static_cast<uint8_t>(MessageType::HEARTBEAT)) {
                    std::lock_guard<std::mutex> lock(cluster_mutex);
                    if (cluster.find(identity) != cluster.end()) {
                        cluster[identity].last_heartbeat = now;
                    }
                }
            }
        }

        // 2. Heartbeat Reaper & State Transitions
        {
            std::lock_guard<std::mutex> lock(cluster_mutex);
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
    }
    return 0;
}
