// gguf_common.hpp
//
// Shared GGUF read/write primitives used by gguf_shard (splits a model
// into layer-range shards) and gguf_shard_check (proves the shards are
// byte-identical to the corresponding part of the original).
//
// This is a from-scratch implementation of the GGUF format, independent
// of llama.cpp's own reader -- see experimental/gguf_inspect.cpp for the
// read-only version this was built on top of. The new piece here is the
// writer: it's the mirror image of the reader, which is what makes it
// possible to carve an exact, self-contained sub-file out of a bigger one.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gguf {

// ---------------------------------------------------------------------
// low-level raw read/write
// ---------------------------------------------------------------------

template <typename T>
T read_raw(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("unexpected end of file");
    return value;
}

template <typename T>
void write_raw(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void append_raw(std::vector<uint8_t>& out, T value) {
    size_t old = out.size();
    out.resize(old + sizeof(T));
    std::memcpy(out.data() + old, &value, sizeof(T));
}

// gguf_string_t = { uint64_t len; char bytes[len]; } -- no null terminator.
inline std::string read_string(std::istream& in) {
    uint64_t len = read_raw<uint64_t>(in);
    std::string s(len, '\0');
    if (len > 0) {
        in.read(s.data(), static_cast<std::streamsize>(len));
        if (!in) throw std::runtime_error("unexpected end of file reading a string");
    }
    return s;
}

inline void write_string(std::ostream& out, const std::string& s) {
    write_raw<uint64_t>(out, s.size());
    if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// ---------------------------------------------------------------------
// metadata value types
// ---------------------------------------------------------------------

enum class ValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
    FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12,
};

inline size_t fixed_scalar_size(ValueType t) {
    switch (t) {
        case ValueType::UINT8: case ValueType::INT8: case ValueType::BOOL: return 1;
        case ValueType::UINT16: case ValueType::INT16: return 2;
        case ValueType::UINT32: case ValueType::INT32: case ValueType::FLOAT32: return 4;
        case ValueType::UINT64: case ValueType::INT64: case ValueType::FLOAT64: return 8;
        default: throw std::runtime_error("not a fixed-size scalar type");
    }
}

// A metadata entry, with its value kept as the *exact* raw bytes it had
// in the source file (not decoded into a C++ variant). That means
// re-emitting it into a new file is a plain byte copy -- no risk of a
// round-trip bug from re-encoding logic, and no need to understand every
// possible value shape just to pass it through unchanged.
struct MetadataEntry {
    std::string key;
    ValueType type;
    std::vector<uint8_t> raw_bytes;
};

// Reads one metadata value of the given type, appending its raw
// serialized bytes to `out`. Handles STRING and (recursively) ARRAY by
// parsing just enough structure to know where the value ends.
inline void copy_value_bytes(std::istream& in, ValueType t, std::vector<uint8_t>& out) {
    if (t == ValueType::STRING) {
        uint64_t len = read_raw<uint64_t>(in);
        append_raw(out, len);
        if (len > 0) {
            size_t old = out.size();
            out.resize(old + len);
            in.read(reinterpret_cast<char*>(out.data() + old), static_cast<std::streamsize>(len));
            if (!in) throw std::runtime_error("unexpected end of file reading a string value");
        }
        return;
    }
    if (t == ValueType::ARRAY) {
        uint32_t elem_type_raw = read_raw<uint32_t>(in);
        append_raw(out, elem_type_raw);
        uint64_t len = read_raw<uint64_t>(in);
        append_raw(out, len);
        ValueType elem_type = static_cast<ValueType>(elem_type_raw);
        for (uint64_t i = 0; i < len; ++i) copy_value_bytes(in, elem_type, out);
        return;
    }
    size_t n = fixed_scalar_size(t);
    size_t old = out.size();
    out.resize(old + n);
    in.read(reinterpret_cast<char*>(out.data() + old), static_cast<std::streamsize>(n));
    if (!in) throw std::runtime_error("unexpected end of file reading a scalar value");
}

inline uint64_t decode_u64(const std::vector<uint8_t>& b, size_t off = 0) {
    uint64_t v;
    std::memcpy(&v, b.data() + off, 8);
    return v;
}

inline std::string decode_string(const std::vector<uint8_t>& b) {
    uint64_t len = decode_u64(b, 0);
    return std::string(reinterpret_cast<const char*>(b.data() + 8), static_cast<size_t>(len));
}

// Decodes any fixed-size numeric metadata value into a double, for the
// handful of keys (block_count, alignment, ...) we actually need as
// numbers rather than raw bytes.
inline double decode_numeric(ValueType t, const std::vector<uint8_t>& b) {
    switch (t) {
        case ValueType::UINT8:  return b[0];
        case ValueType::INT8:   return static_cast<int8_t>(b[0]);
        case ValueType::UINT16: { uint16_t v; std::memcpy(&v, b.data(), 2); return v; }
        case ValueType::INT16:  { int16_t v;  std::memcpy(&v, b.data(), 2); return v; }
        case ValueType::UINT32: { uint32_t v; std::memcpy(&v, b.data(), 4); return v; }
        case ValueType::INT32:  { int32_t v;  std::memcpy(&v, b.data(), 4); return v; }
        case ValueType::FLOAT32:{ float v;    std::memcpy(&v, b.data(), 4); return v; }
        case ValueType::UINT64: return static_cast<double>(decode_u64(b));
        case ValueType::INT64:  { int64_t v;  std::memcpy(&v, b.data(), 8); return static_cast<double>(v); }
        case ValueType::FLOAT64:{ double v;   std::memcpy(&v, b.data(), 8); return v; }
        case ValueType::BOOL:   return b[0] != 0;
        default: throw std::runtime_error("metadata value is not a plain number");
    }
}

inline MetadataEntry make_u32_entry(const std::string& key, uint32_t value) {
    MetadataEntry e;
    e.key = key;
    e.type = ValueType::UINT32;
    e.raw_bytes.resize(4);
    std::memcpy(e.raw_bytes.data(), &value, 4);
    return e;
}

inline MetadataEntry make_string_entry(const std::string& key, const std::string& value) {
    MetadataEntry e;
    e.key = key;
    e.type = ValueType::STRING;
    uint64_t len = value.size();
    e.raw_bytes.resize(8 + len);
    std::memcpy(e.raw_bytes.data(), &len, 8);
    if (len > 0) std::memcpy(e.raw_bytes.data() + 8, value.data(), len);
    return e;
}

inline void write_metadata_entry(std::ostream& out, const MetadataEntry& e) {
    write_string(out, e.key);
    write_raw<uint32_t>(out, static_cast<uint32_t>(e.type));
    out.write(reinterpret_cast<const char*>(e.raw_bytes.data()),
              static_cast<std::streamsize>(e.raw_bytes.size()));
}

// ---------------------------------------------------------------------
// GGML tensor element types -- same table as gguf_inspect.cpp. Each type
// packs `block_size` elements into `type_size` bytes; that's what makes
// quantization a compression scheme rather than just a smaller float.
// ---------------------------------------------------------------------

struct TypeInfo { const char* name; uint64_t block_size; uint64_t type_size; };

inline const std::map<uint32_t, TypeInfo>& ggml_type_table() {
    static const std::map<uint32_t, TypeInfo> table = {
        {0,  {"F32",     1,   4}},
        {1,  {"F16",     1,   2}},
        {2,  {"Q4_0",    32,  18}},
        {3,  {"Q4_1",    32,  20}},
        {6,  {"Q5_0",    32,  22}},
        {7,  {"Q5_1",    32,  24}},
        {8,  {"Q8_0",    32,  34}},
        {9,  {"Q8_1",    32,  36}},
        {10, {"Q2_K",    256, 84}},
        {11, {"Q3_K",    256, 110}},
        {12, {"Q4_K",    256, 144}},
        {13, {"Q5_K",    256, 176}},
        {14, {"Q6_K",    256, 210}},
        {15, {"Q8_K",    256, 292}},
        {16, {"IQ2_XXS", 256, 66}},
        {17, {"IQ2_XS",  256, 74}},
        {18, {"IQ3_XXS", 256, 98}},
        {19, {"IQ1_S",   256, 50}},
        {20, {"IQ4_NL",  32,  18}},
        {21, {"IQ3_S",   256, 110}},
        {22, {"IQ2_S",   256, 82}},
        {23, {"IQ4_XS",  256, 136}},
        {24, {"I8",      1,   1}},
        {25, {"I16",     1,   2}},
        {26, {"I32",     1,   4}},
        {27, {"I64",     1,   8}},
        {28, {"F64",     1,   8}},
        {29, {"IQ1_M",   256, 56}},
        {30, {"BF16",    1,   2}},
        {34, {"TQ1_0",   256, 54}},
        {35, {"TQ2_0",   256, 66}},
    };
    return table;
}

inline std::string type_name(uint32_t type_id) {
    auto& table = ggml_type_table();
    auto it = table.find(type_id);
    return it != table.end() ? it->second.name : ("unknown(" + std::to_string(type_id) + ")");
}

inline uint64_t element_count(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

// 0 means "type not in our table"; caller falls back to something else.
inline uint64_t tensor_byte_size_from_table(uint32_t type_id, const std::vector<uint64_t>& dims) {
    auto& table = ggml_type_table();
    auto it = table.find(type_id);
    if (it == table.end()) return 0;
    uint64_t n = element_count(dims);
    uint64_t blocks = (n + it->second.block_size - 1) / it->second.block_size;
    return blocks * it->second.type_size;
}

inline std::string human_size(uint64_t bytes) {
    static const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    double v = static_cast<double>(bytes);
    int u = 0;
    while (v >= 1024.0 && u < 4) { v /= 1024.0; ++u; }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f %s", v, units[u]);
    return buf;
}

inline uint64_t align_up(uint64_t v, uint64_t alignment) {
    return ((v + alignment - 1) / alignment) * alignment;
}

// ---------------------------------------------------------------------
// tensor descriptor + whole-file representation
// ---------------------------------------------------------------------

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id;
    uint64_t offset;    // relative to that file's own data_start
    uint64_t byte_size; // computed, not stored in the file itself
};

struct GGUFFile {
    std::string path;
    uint32_t version;
    uint64_t alignment;
    std::vector<MetadataEntry> metadata;
    std::vector<TensorInfo> tensors;
    uint64_t data_start; // absolute byte offset into the file
    uint64_t file_size;
    std::string architecture;
    uint64_t block_count;
    bool have_block_count;
};

// Parses header + metadata + tensor descriptor list. Does not read any
// tensor *data* -- use read_tensor_bytes for that, on demand, so that
// inspecting a multi-gigabyte file's structure stays cheap.
inline GGUFFile parse_gguf(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not open " + path);

    GGUFFile f;
    f.path = path;
    f.alignment = 32; // GGUF's documented default, overridden below if present
    f.have_block_count = false;
    f.block_count = 0;
    f.architecture = "(not set)";

    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error(path + ": bad GGUF magic");

    f.version = read_raw<uint32_t>(in);
    if (f.version < 2) throw std::runtime_error(path + ": GGUF v1 is not supported by this reader");

    uint64_t tensor_count = read_raw<uint64_t>(in);
    uint64_t metadata_kv_count = read_raw<uint64_t>(in);

    f.metadata.reserve(metadata_kv_count);
    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        MetadataEntry e;
        e.key = read_string(in);
        e.type = static_cast<ValueType>(read_raw<uint32_t>(in));
        copy_value_bytes(in, e.type, e.raw_bytes);

        if (e.key == "general.architecture" && e.type == ValueType::STRING) {
            f.architecture = decode_string(e.raw_bytes);
        } else if (e.key == "general.alignment") {
            f.alignment = static_cast<uint64_t>(decode_numeric(e.type, e.raw_bytes));
        } else if (e.key.size() > 12 && e.key.compare(e.key.size() - 12, 12, ".block_count") == 0) {
            f.block_count = static_cast<uint64_t>(decode_numeric(e.type, e.raw_bytes));
            f.have_block_count = true;
        }

        f.metadata.push_back(std::move(e));
    }

    f.tensors.resize(tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo& t = f.tensors[i];
        t.name = read_string(in);
        uint32_t n_dims = read_raw<uint32_t>(in);
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) t.dims[d] = read_raw<uint64_t>(in);
        t.type_id = read_raw<uint32_t>(in);
        t.offset = read_raw<uint64_t>(in);
        t.byte_size = 0; // filled in below
    }

    uint64_t header_end = static_cast<uint64_t>(in.tellg());
    f.data_start = tensor_count > 0 ? align_up(header_end, f.alignment) : header_end;

    in.seekg(0, std::ios::end);
    f.file_size = static_cast<uint64_t>(in.tellg());

    // Byte size per tensor: prefer the type's block layout; if the type
    // isn't in our table, fall back to the gap to the next tensor by
    // offset (tensors are laid out back-to-back in offset order).
    std::vector<size_t> by_offset(f.tensors.size());
    for (size_t i = 0; i < by_offset.size(); ++i) by_offset[i] = i;
    std::sort(by_offset.begin(), by_offset.end(),
              [&](size_t a, size_t b) { return f.tensors[a].offset < f.tensors[b].offset; });

    for (size_t k = 0; k < by_offset.size(); ++k) {
        TensorInfo& t = f.tensors[by_offset[k]];
        uint64_t sz = tensor_byte_size_from_table(t.type_id, t.dims);
        if (sz == 0) {
            uint64_t next_offset = (k + 1 < by_offset.size())
                                        ? f.tensors[by_offset[k + 1]].offset
                                        : (f.file_size - f.data_start);
            sz = next_offset - t.offset;
        }
        t.byte_size = sz;
    }

    return f;
}

// Reads one tensor's raw bytes from an already-open stream on the file
// `data_start` was computed from.
inline std::vector<uint8_t> read_tensor_bytes(std::ifstream& in, uint64_t data_start, const TensorInfo& t) {
    in.seekg(static_cast<std::streamoff>(data_start + t.offset));
    std::vector<uint8_t> buf(t.byte_size);
    if (t.byte_size > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(t.byte_size));
        if (!in) throw std::runtime_error("unexpected end of file reading tensor data for " + t.name);
    }
    return buf;
}

// Writes a complete, standalone GGUF file: header, metadata, tensor
// descriptors (with offsets recomputed for this file), alignment
// padding, then the tensor bytes themselves (fetched lazily via
// get_bytes so the caller controls where they come from).
inline void write_gguf_file(const std::string& path,
                             uint32_t version,
                             uint64_t alignment,
                             const std::vector<MetadataEntry>& metadata,
                             const std::vector<TensorInfo>& tensors,
                             const std::function<std::vector<uint8_t>(const TensorInfo&)>& get_bytes) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not create " + path);

    out.write("GGUF", 4);
    write_raw<uint32_t>(out, version);
    write_raw<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    write_raw<uint64_t>(out, static_cast<uint64_t>(metadata.size()));

    for (const auto& e : metadata) write_metadata_entry(out, e);

    std::vector<uint64_t> new_offsets(tensors.size());
    uint64_t running = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        new_offsets[i] = running;
        running += tensors[i].byte_size;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorInfo& t = tensors[i];
        write_string(out, t.name);
        write_raw<uint32_t>(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) write_raw<uint64_t>(out, d);
        write_raw<uint32_t>(out, t.type_id);
        write_raw<uint64_t>(out, new_offsets[i]);
    }

    uint64_t header_end = static_cast<uint64_t>(out.tellp());
    uint64_t data_start = tensors.empty() ? header_end : align_up(header_end, alignment);
    if (data_start > header_end) {
        std::vector<char> pad(data_start - header_end, 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    for (const auto& t : tensors) {
        std::vector<uint8_t> bytes = get_bytes(t);
        if (bytes.size() != t.byte_size) {
            throw std::runtime_error("internal error: byte count mismatch writing tensor " + t.name);
        }
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

// ---------------------------------------------------------------------
// layer-sharding helpers
// ---------------------------------------------------------------------

// Tensors that belong to a transformer block are named "blk.<N>.rest...".
// Returns N, or nullopt for global tensors (token_embd.weight, etc.)
// that aren't part of any layer.
inline std::optional<int> blk_index(const std::string& name) {
    const std::string prefix = "blk.";
    if (name.rfind(prefix, 0) != 0) return std::nullopt;
    size_t pos = prefix.size();
    size_t end = name.find('.', pos);
    if (end == std::string::npos || end == pos) return std::nullopt;
    for (size_t i = pos; i < end; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(name[i]))) return std::nullopt;
    }
    return std::stoi(name.substr(pos, end - pos));
}

// Splits [0, num_layers) into num_shards contiguous, as-even-as-possible
// ranges. Returns inclusive [start, end] pairs.
inline std::vector<std::pair<int, int>> partition_layers(int num_layers, int num_shards) {
    std::vector<std::pair<int, int>> ranges;
    int base = num_layers / num_shards;
    int remainder = num_layers % num_shards;
    int start = 0;
    for (int s = 0; s < num_shards; ++s) {
        int count = base + (s < remainder ? 1 : 0);
        ranges.push_back({start, start + count - 1});
        start += count;
    }
    return ranges;
}

// ---------------------------------------------------------------------
// manifest: the handoff format between allocator.cpp (writer) and
// gguf_shard / gguf_shard_check (readers). One line per worker:
// "<worker_id> <layer_start> <layer_end>" (inclusive range).
// ---------------------------------------------------------------------

struct ManifestEntry {
    std::string worker_id;
    int layer_start;
    int layer_end;
};

inline std::vector<ManifestEntry> read_manifest(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("could not open manifest " + path);
    std::vector<ManifestEntry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        ManifestEntry e;
        if (iss >> e.worker_id >> e.layer_start >> e.layer_end) entries.push_back(e);
    }
    return entries;
}

inline void write_manifest(const std::string& path, const std::vector<ManifestEntry>& entries) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("could not create manifest " + path);
    out << "# worker_id layer_start layer_end\n";
    for (const auto& e : entries) out << e.worker_id << " " << e.layer_start << " " << e.layer_end << "\n";
}

} // namespace gguf
