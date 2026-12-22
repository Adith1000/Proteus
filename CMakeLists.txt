cmake_minimum_required(VERSION 3.16)
project(proteus CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # lets editors (VS Code, clangd) resolve includePath exactly, per file

list(APPEND CMAKE_PREFIX_PATH /opt/homebrew /opt/homebrew/opt/zeromq /opt/homebrew/opt/cppzmq /opt/homebrew/opt/msgpack-cxx)

find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED libzmq)
find_path(CPPZMQ_INCLUDE_DIR zmq.hpp REQUIRED)
find_path(MSGPACK_INCLUDE_DIR msgpack.hpp REQUIRED)
find_package(Threads REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

# ---- compute engine deps: our own ggml graph, llama.cpp reused only as the
#      tokenizer (vocab-only load, no llama_decode) ----
set(LLAMA_CPP_DIR ${CMAKE_SOURCE_DIR}/llama.cpp)
set(LLAMA_CPP_BIN ${LLAMA_CPP_DIR}/build/bin)

add_library(llama_prebuilt SHARED IMPORTED)
set_target_properties(llama_prebuilt PROPERTIES IMPORTED_LOCATION ${LLAMA_CPP_BIN}/libllama.dylib)
add_library(ggml_prebuilt SHARED IMPORTED)
set_target_properties(ggml_prebuilt PROPERTIES IMPORTED_LOCATION ${LLAMA_CPP_BIN}/libggml.dylib)
add_library(ggml_base_prebuilt SHARED IMPORTED)
set_target_properties(ggml_base_prebuilt PROPERTIES IMPORTED_LOCATION ${LLAMA_CPP_BIN}/libggml-base.dylib)
add_library(ggml_cpu_prebuilt SHARED IMPORTED)
set_target_properties(ggml_cpu_prebuilt PROPERTIES IMPORTED_LOCATION ${LLAMA_CPP_BIN}/libggml-cpu.dylib)

set(COMPUTE_INCLUDE_DIRS
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/src/sharding
    ${CMAKE_SOURCE_DIR}/src/compute)
set(COMPUTE_LIBS llama_prebuilt ggml_prebuilt ggml_base_prebuilt ggml_cpu_prebuilt)

# cpp-httplib ships split into a header + implementation .cpp in this
# vendor tree (not the usual single-header inline build), so the .cpp has
# to be compiled in wherever the header is used.
set(HTTPLIB_DIR ${LLAMA_CPP_DIR}/vendor/cpp-httplib)
set(NLOHMANN_DIR ${LLAMA_CPP_DIR}/vendor)

add_executable(control_plane src/control/control_plane.cpp ${HTTPLIB_DIR}/httplib.cpp)
target_include_directories(control_plane PRIVATE ${ZMQ_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIR} ${MSGPACK_INCLUDE_DIR} ${HTTPLIB_DIR} ${NLOHMANN_DIR})
target_link_directories(control_plane PRIVATE ${ZMQ_LIBRARY_DIRS})
target_link_libraries(control_plane PRIVATE ${ZMQ_LIBRARIES} Threads::Threads)

add_executable(worker src/worker/worker.cpp)
target_include_directories(worker PRIVATE ${ZMQ_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIR} ${MSGPACK_INCLUDE_DIR} ${COMPUTE_INCLUDE_DIRS})
target_link_directories(worker PRIVATE ${ZMQ_LIBRARY_DIRS})
target_link_libraries(worker PRIVATE ${ZMQ_LIBRARIES} ${COMPUTE_LIBS})
set_target_properties(worker PROPERTIES BUILD_RPATH ${LLAMA_CPP_BIN})

add_executable(allocator src/control/allocator.cpp)
target_include_directories(allocator PRIVATE ${CMAKE_SOURCE_DIR}/src/sharding)

add_executable(gguf_shard src/sharding/gguf_shard.cpp)

add_executable(gguf_shard_check src/sharding/gguf_shard_check.cpp)

add_executable(single_shard_infer src/compute/single_shard_infer.cpp)
target_include_directories(single_shard_infer PRIVATE ${COMPUTE_INCLUDE_DIRS})
target_link_libraries(single_shard_infer PRIVATE ${COMPUTE_LIBS})
set_target_properties(single_shard_infer PROPERTIES BUILD_RPATH ${LLAMA_CPP_BIN})

add_executable(bench_transport src/worker/bench_transport.cpp)
target_include_directories(bench_transport PRIVATE ${ZMQ_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIR} ${LLAMA_CPP_DIR}/ggml/include)
target_link_directories(bench_transport PRIVATE ${ZMQ_LIBRARY_DIRS})
target_link_libraries(bench_transport PRIVATE ${ZMQ_LIBRARIES} ggml_prebuilt ggml_base_prebuilt ggml_cpu_prebuilt)
set_target_properties(bench_transport PROPERTIES BUILD_RPATH ${LLAMA_CPP_BIN})
