// gguf_inspect.cpp
//
// A from-scratch reader for the GGUF model file format (versions 2 and 3).
// Does not use llama.cpp's own gguf.h reader -- everything here is parsed
// directly off the byte layout described by the spec:
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
//
// A GGUF file is three sections back to back:
//   1. header            - magic, version, and two counts
//   2. metadata key/value - arbitrary tagged (key, typed value) pairs
//   3. tensor descriptors - name, shape, element type, offset (no data yet)
// then, starting at the next `alignment`-byte boundary, the raw tensor
// bytes themselves, one after another, in the same order as the
// descriptor list.
//
// Build:  g++ -std=c++17 -O2 -o gguf_inspect gguf_inspect.cpp
// Run:    ./gguf_inspect /path/to/model.gguf

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------
// Raw readers. GGUF is little-endian throughout; every field is packed
// with no padding, which is exactly why byte alignment has to be handled
// by hand later -- the struct layout the spec describes is not what a
// C++ compiler would naturally lay out with alignas/padding rules.
// ---------------------------------------------------------------------

template <typename T>
T read_raw(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("unexpected end of file");
    return value;
}

// gguf_string_t = { uint64_t len; char bytes[len]; }  -- no null terminator.
std::string read_string(std::istream& in) {
    uint64_t len = read_raw<uint64_t>(in);
    std::string s(len, '\0');
    if (len > 0) {
        in.read(s.data(), static_cast<std::streamsize>(len));
        if (!in) throw std::runtime_error("unexpected end of file reading a string");
    }
    return s;
}

// ---------------------------------------------------------------------
// Metadata value types (gguf_metadata_value_type in the spec).
// ---------------------------------------------------------------------

enum class ValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
    FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12,
};

size_t fixed_scalar_size(ValueType t) {
    switch (t) {
        case ValueType::UINT8: case ValueType::INT8: case ValueType::BOOL: return 1;
        case ValueType::UINT16: case ValueType::INT16: return 2;
        case ValueType::UINT32: case ValueType::INT32: case ValueType::FLOAT32: return 4;
        case ValueType::UINT64: case ValueType::INT64: case ValueType::FLOAT64: return 8;
        default: throw std::runtime_error("not a fixed-size scalar type");
    }
}

void skip_value(std::istream& in, ValueType t); // fwd decl (arrays are recursive)

void skip_array(std::istream& in) {
    ValueType elem_type = static_cast<ValueType>(read_raw<uint32_t>(in));
    uint64_t len = read_raw<uint64_t>(in);
    for (uint64_t i = 0; i < len; ++i) skip_value(in, elem_type);
}

// Most metadata values (tokenizer vocab arrays especially) we don't need
// to print, but we still have to walk past them correctly to reach the
// tensor list -- so "skip" here means "advance the stream by exactly the
// right number of bytes", not "ignore".
void skip_value(std::istream& in, ValueType t) {
    if (t == ValueType::STRING) { read_string(in); return; }
    if (t == ValueType::ARRAY)  { skip_array(in);  return; }
    in.seekg(static_cast<std::streamoff>(fixed_scalar_size(t)), std::ios::cur);
}

double read_scalar_numeric(std::istream& in, ValueType t) {
    switch (t) {
        case ValueType::UINT8:   return read_raw<uint8_t>(in);
        case ValueType::INT8:    return read_raw<int8_t>(in);
        case ValueType::UINT16:  return read_raw<uint16_t>(in);
        case ValueType::INT16:   return read_raw<int16_t>(in);
        case ValueType::UINT32:  return read_raw<uint32_t>(in);
        case ValueType::INT32:   return read_raw<int32_t>(in);
        case ValueType::FLOAT32: return read_raw<float>(in);
        case ValueType::UINT64:  return static_cast<double>(read_raw<uint64_t>(in));
        case ValueType::INT64:   return static_cast<double>(read_raw<int64_t>(in));
        case ValueType::FLOAT64: return read_raw<double>(in);
        case ValueType::BOOL:    return read_raw<uint8_t>(in) != 0;
        default: throw std::runtime_error("metadata value is not a plain number");
    }
}

// ---------------------------------------------------------------------
// GGML tensor element types. Each one packs a fixed number of elements
// ("block_size") into a fixed number of bytes ("type_size") -- that's
// how quantization works: e.g. Q4_K packs 256 weights plus a couple of
// scale factors into 144 bytes, instead of 256 x 4 bytes for float32.
// A tensor's byte size is therefore (element_count / block_size) *
// type_size, not element_count * "bytes per element".
// ---------------------------------------------------------------------

struct TypeInfo { const char* name; uint64_t block_size; uint64_t type_size; };

const std::map<uint32_t, TypeInfo>& ggml_type_table() {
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

std::string type_name(uint32_t type_id) {
    auto& table = ggml_type_table();
    auto it = table.find(type_id);
    return it != table.end() ? it->second.name : ("unknown(" + std::to_string(type_id) + ")");
}

// ---------------------------------------------------------------------
// Tensor descriptor (one per entry in section 3 of the file).
// ---------------------------------------------------------------------

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id;
    uint64_t offset; // relative to the start of the tensor-data section
};

uint64_t element_count(const TensorInfo& t) {
    uint64_t n = 1;
    for (uint64_t d : t.dims) n *= d;
    return n;
}

// 0 means "type not in our table, caller should fall back to something else".
uint64_t tensor_byte_size(const TensorInfo& t) {
    auto& table = ggml_type_table();
    auto it = table.find(t.type_id);
    if (it == table.end()) return 0;
    uint64_t n = element_count(t);
    uint64_t blocks = (n + it->second.block_size - 1) / it->second.block_size;
    return blocks * it->second.type_size;
}

std::string human_size(uint64_t bytes) {
    static const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    double v = static_cast<double>(bytes);
    int u = 0;
    while (v >= 1024.0 && u < 4) { v /= 1024.0; ++u; }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f %s", v, units[u]);
    return buf;
}

std::string shape_string(const std::vector<uint64_t>& dims) {
    std::string s = "[";
    for (size_t d = 0; d < dims.size(); ++d) {
        s += std::to_string(dims[d]);
        if (d + 1 < dims.size()) s += ", ";
    }
    s += "]";
    return s;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <model.gguf>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "could not open " << argv[1] << "\n";
        return 1;
    }

    try {
        // ---- 1. header ----
        char magic[4];
        in.read(magic, 4);
        if (!in || std::memcmp(magic, "GGUF", 4) != 0) {
            std::cerr << "not a GGUF file (bad magic bytes)\n";
            return 1;
        }
        uint32_t version = read_raw<uint32_t>(in);
        if (version < 2) {
            // v1 used 32-bit counts instead of 64-bit; essentially extinct
            // in the wild today, so we deliberately don't support it.
            std::cerr << "GGUF v1 is not supported by this reader (found version " << version << ")\n";
            return 1;
        }
        uint64_t tensor_count = read_raw<uint64_t>(in);
        uint64_t metadata_kv_count = read_raw<uint64_t>(in);

        // ---- 2. metadata key/value section ----
        std::string model_name = "(not set)";
        std::string architecture = "(not set)";
        uint64_t block_count = 0;
        bool have_block_count = false;
        uint64_t alignment = 32; // GGUF's documented default

        for (uint64_t i = 0; i < metadata_kv_count; ++i) {
            std::string key = read_string(in);
            ValueType vtype = static_cast<ValueType>(read_raw<uint32_t>(in));

            if (key == "general.name" && vtype == ValueType::STRING) {
                model_name = read_string(in);
            } else if (key == "general.architecture" && vtype == ValueType::STRING) {
                architecture = read_string(in);
            } else if (key == "general.alignment") {
                alignment = static_cast<uint64_t>(read_scalar_numeric(in, vtype));
            } else if (key.size() > 12 && key.compare(key.size() - 12, 12, ".block_count") == 0) {
                // number of transformer layers is stored per-architecture,
                // e.g. "llama.block_count", "gpt2.block_count", ...
                block_count = static_cast<uint64_t>(read_scalar_numeric(in, vtype));
                have_block_count = true;
            } else {
                skip_value(in, vtype);
            }
        }

        // ---- 3. tensor descriptor list ----
        std::vector<TensorInfo> tensors(tensor_count);
        for (uint64_t i = 0; i < tensor_count; ++i) {
            TensorInfo& t = tensors[i];
            t.name = read_string(in);
            uint32_t n_dims = read_raw<uint32_t>(in);
            t.dims.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) t.dims[d] = read_raw<uint64_t>(in);
            t.type_id = read_raw<uint32_t>(in);
            t.offset = read_raw<uint64_t>(in);
        }

        // ---- locate the tensor data section ----
        // This is the byte-alignment part: the spec pads the file with
        // zero bytes after the last tensor descriptor so the raw tensor
        // data begins on an `alignment`-byte boundary (32 by default).
        // Every per-tensor offset is then measured from that point, not
        // from the start of the file -- get this wrong and every single
        // byte you read after this point is garbage.
        uint64_t header_end = static_cast<uint64_t>(in.tellg());
        // If there are no tensors, there's no data section to align to --
        // the file simply ends here.
        uint64_t data_start = header_end;
        if (tensor_count > 0) {
            data_start = ((header_end + alignment - 1) / alignment) * alignment;
        }

        in.seekg(0, std::ios::end);
        uint64_t file_size = static_cast<uint64_t>(in.tellg());

        // ---- report ----
        std::cout << "model name  : " << model_name << "\n";
        std::cout << "architecture: " << architecture << "\n";
        std::cout << "layers      : "
                  << (have_block_count ? std::to_string(block_count) : "(no <arch>.block_count key present)")
                  << "\n";
        std::cout << "tensors     : " << tensor_count << "\n";
        std::cout << "alignment   : " << alignment << " bytes\n";
        std::cout << "data starts : byte " << data_start << " of the file\n\n";

        uint64_t total_bytes = 0;
        for (uint64_t i = 0; i < tensor_count; ++i) {
            const TensorInfo& t = tensors[i];

            uint64_t bytes = tensor_byte_size(t);
            if (bytes == 0) {
                // Type not in our table: fall back to measuring the gap
                // to the next tensor's offset (works because tensors are
                // laid out back-to-back, in descriptor order).
                uint64_t next_offset = (i + 1 < tensor_count) ? tensors[i + 1].offset
                                                                : (file_size - data_start);
                bytes = next_offset - t.offset;
            }
            total_bytes += bytes;

            std::cout << t.name
                      << "  shape=" << shape_string(t.dims)
                      << "  type=" << type_name(t.type_id)
                      << "  size=" << human_size(bytes)
                      << " (" << bytes << " bytes)\n";
        }

        std::cout << "\ntotal tensor data: " << human_size(total_bytes) << " (" << total_bytes << " bytes)\n";
        std::cout << "file size        : " << human_size(file_size) << " (" << file_size << " bytes)\n";

    } catch (const std::exception& e) {
        std::cerr << "parse error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
