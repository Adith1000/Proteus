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

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(control_plane src/control/control_plane.cpp)
target_include_directories(control_plane PRIVATE ${ZMQ_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIR} ${MSGPACK_INCLUDE_DIR})
target_link_directories(control_plane PRIVATE ${ZMQ_LIBRARY_DIRS})
target_link_libraries(control_plane PRIVATE ${ZMQ_LIBRARIES})

add_executable(worker src/worker/worker.cpp)
target_include_directories(worker PRIVATE ${ZMQ_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIR} ${MSGPACK_INCLUDE_DIR})
target_link_directories(worker PRIVATE ${ZMQ_LIBRARY_DIRS})
target_link_libraries(worker PRIVATE ${ZMQ_LIBRARIES})

add_executable(allocator src/control/allocator.cpp)
target_include_directories(allocator PRIVATE ${CMAKE_SOURCE_DIR}/src/sharding)

add_executable(gguf_shard src/sharding/gguf_shard.cpp)

add_executable(gguf_shard_check src/sharding/gguf_shard_check.cpp)
