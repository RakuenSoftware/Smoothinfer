#include "model/onnx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/json.h"
#include "core/log.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

StatusOr<std::string> read_text_file(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return Status::io_error("Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Minimal zero-dependency protobuf wire reader.
struct PbSlice {
    const uint8_t* p = nullptr;
    const uint8_t* e = nullptr;

    bool varint(uint64_t& v) noexcept {
        uint64_t r = 0;
        for (int s = 0; s < 64; s += 7) {
            if (p >= e) return false;
            const uint8_t b = *p++;
            r |= static_cast<uint64_t>(b & 0x7Fu) << s;
            if ((b & 0x80u) == 0) {
                v = r;
                return true;
            }
        }
        return false;
    }

    bool key(uint32_t& field, uint32_t& wire, bool& bad) noexcept {
        if (p >= e) return false;
        uint64_t k = 0;
        if (!varint(k) || (k >> 3) == 0 || (k >> 3) > 0x1FFFFFFFu) {
            bad = true;
            return false;
        }
        field = static_cast<uint32_t>(k >> 3);
        wire = static_cast<uint32_t>(k & 7u);
        return true;
    }

    bool bytes(PbSlice& sub) noexcept {
        uint64_t n = 0;
        if (!varint(n) || n > static_cast<uint64_t>(e - p)) return false;
        sub.p = p;
        sub.e = p + n;
        p += n;
        return true;
    }

    bool skip(uint32_t wire) noexcept {
        uint64_t v = 0;
        PbSlice sub{};
        switch (wire) {
            case 0: return varint(v);
            case 1: if (e - p < 8) return false; p += 8; return true;
            case 2: return bytes(sub);
            case 5: if (e - p < 4) return false; p += 4; return true;
            default: return false;
        }
    }
};

struct RawOnnxTensor {
    std::string name;
    uint64_t data_type = 0;
    std::vector<int64_t> dims;
    PbSlice raw{};
    std::vector<float> float_data;
    std::vector<int32_t> int32_data;
    std::vector<int64_t> int64_data;
    std::vector<double> double_data;
    std::vector<uint64_t> uint64_data;
    bool external = false;
    std::string ext_location;
    uint64_t ext_offset = 0;
    uint64_t ext_length = 0;
    bool has_ext_length = false;
};

struct RawOnnxNode {
    std::string name;
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::unordered_map<std::string, int64_t> int_attrs;
};

bool parse_kv_entry(PbSlice s, std::string& key, std::string& val) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (s.key(f, w, bad)) {
        PbSlice sub{};
        if (w == 2 && (f == 1 || f == 2)) {
            if (!s.bytes(sub)) return false;
            std::string str(reinterpret_cast<const char*>(sub.p), static_cast<std::size_t>(sub.e - sub.p));
            if (f == 1) key = std::move(str);
            else val = std::move(str);
        } else if (!s.skip(w)) {
            return false;
        }
    }
    return !bad;
}

bool parse_onnx_tensor(PbSlice t, RawOnnxTensor& o) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (t.key(f, w, bad)) {
        uint64_t v = 0;
        PbSlice sub{};
        if (f == 1 && w == 0) {
            if (!t.varint(v)) return false;
            o.dims.push_back(static_cast<int64_t>(v));
        } else if (f == 1 && w == 2) {
            if (!t.bytes(sub)) return false;
            while (sub.p < sub.e) {
                if (!sub.varint(v)) return false;
                o.dims.push_back(static_cast<int64_t>(v));
            }
        } else if (f == 2 && w == 0) {
            if (!t.varint(o.data_type)) return false;
        } else if (f == 4 && w == 5) {
            if (t.e - t.p < 4) return false;
            float fv = 0.0f;
            std::memcpy(&fv, t.p, 4);
            t.p += 4;
            o.float_data.push_back(fv);
        } else if (f == 4 && w == 2) {
            if (!t.bytes(sub)) return false;
            const std::size_t bytes = static_cast<std::size_t>(sub.e - sub.p);
            if ((bytes % 4u) != 0) return false;
            const std::size_t count = bytes / 4u;
            const std::size_t old = o.float_data.size();
            o.float_data.resize(old + count);
            std::memcpy(o.float_data.data() + old, sub.p, bytes);
        } else if (f == 5 && w == 0) {
            if (!t.varint(v)) return false;
            o.int32_data.push_back(static_cast<int32_t>(v));
        } else if (f == 5 && w == 2) {
            if (!t.bytes(sub)) return false;
            while (sub.p < sub.e) {
                if (!sub.varint(v)) return false;
                o.int32_data.push_back(static_cast<int32_t>(v));
            }
        } else if (f == 7 && w == 0) {
            if (!t.varint(v)) return false;
            o.int64_data.push_back(static_cast<int64_t>(v));
        } else if (f == 7 && w == 2) {
            if (!t.bytes(sub)) return false;
            while (sub.p < sub.e) {
                if (!sub.varint(v)) return false;
                o.int64_data.push_back(static_cast<int64_t>(v));
            }
        } else if (f == 8 && w == 2) {
            if (!t.bytes(sub)) return false;
            o.name.assign(reinterpret_cast<const char*>(sub.p), static_cast<std::size_t>(sub.e - sub.p));
        } else if (f == 9 && w == 2) {
            if (!t.bytes(o.raw)) return false;
        } else if (f == 10 && w == 1) {
            if (t.e - t.p < 8) return false;
            double dv = 0.0;
            std::memcpy(&dv, t.p, 8);
            t.p += 8;
            o.double_data.push_back(dv);
        } else if (f == 10 && w == 2) {
            if (!t.bytes(sub)) return false;
            const std::size_t bytes = static_cast<std::size_t>(sub.e - sub.p);
            if ((bytes % 8u) != 0) return false;
            const std::size_t count = bytes / 8u;
            const std::size_t old = o.double_data.size();
            o.double_data.resize(old + count);
            std::memcpy(o.double_data.data() + old, sub.p, bytes);
        } else if (f == 11 && w == 0) {
            if (!t.varint(v)) return false;
            o.uint64_data.push_back(v);
        } else if (f == 11 && w == 2) {
            if (!t.bytes(sub)) return false;
            while (sub.p < sub.e) {
                if (!sub.varint(v)) return false;
                o.uint64_data.push_back(v);
            }
        } else if (f == 13 && w == 2) {
            if (!t.bytes(sub)) return false;
            std::string ek, ev;
            if (!parse_kv_entry(sub, ek, ev)) return false;
            o.external = true;
            if (ek == "location") {
                o.ext_location = std::move(ev);
            } else if (ek == "offset") {
                try { o.ext_offset = static_cast<uint64_t>(std::stoull(ev)); }
                catch (...) { return false; }
            } else if (ek == "length") {
                try {
                    o.ext_length = static_cast<uint64_t>(std::stoull(ev));
                    o.has_ext_length = true;
                } catch (...) { return false; }
            }
        } else if (f == 14 && w == 0) {
            if (!t.varint(v)) return false;
            if (v == 1) o.external = true;
        } else if (!t.skip(w)) {
            return false;
        }
    }
    return !bad;
}

bool parse_onnx_attr_int(PbSlice a, std::string& name, int64_t& val, bool& is_int) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    is_int = false;
    while (a.key(f, w, bad)) {
        uint64_t v = 0;
        PbSlice sub{};
        if (f == 1 && w == 2) {
            if (!a.bytes(sub)) return false;
            name.assign(reinterpret_cast<const char*>(sub.p), static_cast<std::size_t>(sub.e - sub.p));
        } else if (f == 3 && w == 0) {
            if (!a.varint(v)) return false;
            val = static_cast<int64_t>(v);
            is_int = true;
        } else if (!a.skip(w)) {
            return false;
        }
    }
    return !bad;
}

bool parse_onnx_node(PbSlice n, RawOnnxNode& o) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (n.key(f, w, bad)) {
        PbSlice sub{};
        if (w == 2 && (f == 1 || f == 2 || f == 3 || f == 4)) {
            if (!n.bytes(sub)) return false;
            std::string s(reinterpret_cast<const char*>(sub.p), static_cast<std::size_t>(sub.e - sub.p));
            if (f == 1) o.inputs.push_back(std::move(s));
            else if (f == 2) o.outputs.push_back(std::move(s));
            else if (f == 3) o.name = std::move(s);
            else o.op_type = std::move(s);
        } else if (w == 2 && f == 5) {
            if (!n.bytes(sub)) return false;
            std::string aname;
            int64_t aval = 0;
            bool is_int = false;
            if (!parse_onnx_attr_int(sub, aname, aval, is_int)) return false;
            if (is_int && !aname.empty()) o.int_attrs[std::move(aname)] = aval;
        } else if (!n.skip(w)) {
            return false;
        }
    }
    return !bad;
}

std::string node_path(const RawOnnxNode& n) {
    std::string s = n.name;
    while (!s.empty() && s.front() == '/') s.erase(0, 1);
    const std::size_t cut = s.rfind('/');
    if (cut == std::string::npos) return {};
    s.resize(cut);
    for (char& c : s) {
        if (c == '/') c = '.';
    }
    return s;
}

// ONNX TensorProto.DataType values:
//   1=FLOAT, 2=UINT8, 3=INT8, 4=UINT16, 5=INT16, 6=INT32, 7=INT64, 9=BOOL, 10=FLOAT16, 11=DOUBLE,
//   12=UINT32, 13=UINT64, 16=BFLOAT16, 17=FLOAT8E4M3FN, 18=FLOAT8E4M3FNUZ, 19=FLOAT8E5M2,
//   20=FLOAT8E5M2FNUZ, 21=UINT4, 22=INT4, 23=FLOAT4E2M1
bool onnx_elem_bytes(uint64_t dt, uint32_t& esz) noexcept {
    switch (dt) {
        case 1:  esz = 4; return true;  // FLOAT
        case 2:  esz = 1; return true;  // UINT8
        case 3:  esz = 1; return true;  // INT8
        case 4:  esz = 2; return true;  // UINT16
        case 5:  esz = 2; return true;  // INT16
        case 6:  esz = 4; return true;  // INT32
        case 7:  esz = 8; return true;  // INT64
        case 9:  esz = 1; return true;  // BOOL
        case 10: esz = 2; return true;  // FLOAT16
        case 11: esz = 8; return true;  // DOUBLE
        case 12: esz = 4; return true;  // UINT32
        case 13: esz = 8; return true;  // UINT64
        case 16: esz = 2; return true;  // BFLOAT16
        case 17: esz = 1; return true;  // FLOAT8E4M3FN
        case 18: esz = 1; return true;  // FLOAT8E4M3FNUZ
        case 19: esz = 1; return true;  // FLOAT8E5M2
        case 20: esz = 1; return true;  // FLOAT8E5M2FNUZ
        case 21: esz = 1; return true;  // UINT4 (packed 2/byte)
        case 22: esz = 1; return true;  // INT4 (packed 2/byte)
        case 23: esz = 1; return true;  // FLOAT4E2M1 (packed 2/byte)
        default: return false;
    }
}

struct ResolvedOnnxInit {
    uint64_t data_type = 0;
    std::vector<int64_t> dims;
    uint64_t numel = 0;
    const uint8_t* ptr = nullptr;
    uint64_t nbytes = 0;
    std::vector<uint8_t> scratch;
};

float read_onnx_scalar_f32(const ResolvedOnnxInit& ri, std::size_t idx) noexcept {
    const uint8_t* p = ri.ptr;
    switch (ri.data_type) {
        case 1:  { float v = 0.0f; std::memcpy(&v, p + idx * 4u, 4u); return v; }
        case 2:  return static_cast<float>(p[idx]);
        case 3:  return static_cast<float>(reinterpret_cast<const int8_t*>(p)[idx]);
        case 4:  { uint16_t v = 0; std::memcpy(&v, p + idx * 2u, 2u); return static_cast<float>(v); }
        case 5:  { int16_t v = 0; std::memcpy(&v, p + idx * 2u, 2u); return static_cast<float>(v); }
        case 6:  { int32_t v = 0; std::memcpy(&v, p + idx * 4u, 4u); return static_cast<float>(v); }
        case 7:  { int64_t v = 0; std::memcpy(&v, p + idx * 8u, 8u); return static_cast<float>(v); }
        case 9:  return p[idx] ? 1.0f : 0.0f;
        case 10: { uint16_t h = 0; std::memcpy(&h, p + idx * 2u, 2u); return f16_to_f32(h); }
        case 11: { double v = 0.0; std::memcpy(&v, p + idx * 8u, 8u); return static_cast<float>(v); }
        case 12: { uint32_t v = 0; std::memcpy(&v, p + idx * 4u, 4u); return static_cast<float>(v); }
        case 13: { uint64_t v = 0; std::memcpy(&v, p + idx * 8u, 8u); return static_cast<float>(v); }
        case 16: { uint16_t h = 0; std::memcpy(&h, p + idx * 2u, 2u); return bf16_to_f32(h); }
        case 17: return fp8_e4m3_to_f32(p[idx]);
        case 18: return fp8_e4m3fnuz_to_f32(p[idx]);
        case 19: return fp8_e5m2_to_f32(p[idx]);
        case 20: return fp8_e5m2fnuz_to_f32(p[idx]);
        case 21: {
            const uint8_t nib = static_cast<uint8_t>((p[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu);
            return static_cast<float>(nib);
        }
        case 22: {
            const uint8_t nib = static_cast<uint8_t>((p[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu);
            const int8_t sv = (nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib);
            return static_cast<float>(sv);
        }
        case 23: {
            const uint8_t nib = static_cast<uint8_t>((p[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu);
            return fp4_e2m1_to_f32(nib);
        }
        default: return 0.0f;
    }
}

bool onnx_native_dtype(uint64_t dt, DType& out) noexcept {
    switch (dt) {
        case 1:  out = DType::F32; return true;
        case 3:  out = DType::I8; return true;
        case 6:  out = DType::I32; return true;
        case 10: out = DType::F16; return true;
        case 16: out = DType::BF16; return true;
        case 17: out = DType::FP8_E4M3; return true;
        default: return false;
    }
}

bool is_anon_onnx_name(const std::string& s) noexcept {
    return s.rfind("onnx::", 0) == 0 || s.rfind("val_", 0) == 0;
}

bool looks_like_weight_name(const std::string& s) noexcept {
    if (s.empty() || is_anon_onnx_name(s)) return false;
    return s.ends_with(".weight") || s.ends_with(".bias") ||
           s.find("layers.") != std::string::npos ||
           s.find("blk.") != std::string::npos ||
           s.find("embed") != std::string::npos ||
           s.find("lm_head") != std::string::npos ||
           s.find("norm") != std::string::npos;
}

std::vector<uint8_t> transpose_2d_bytes(const uint8_t* src, uint64_t rows, uint64_t cols, uint32_t esz) {
    std::vector<uint8_t> dst(static_cast<std::size_t>(rows * cols * esz));
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            std::memcpy(dst.data() + static_cast<std::size_t>((c * rows + r) * esz),
                        src + static_cast<std::size_t>((r * cols + c) * esz), esz);
        }
    }
    return dst;
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_onnx(const std::string& path) {
    fs::path p(path);
    fs::path onnx_path = p;
    fs::path dir;
    if (fs::is_directory(p)) {
        dir = p;
        if (fs::exists(dir / "model.onnx")) {
            onnx_path = dir / "model.onnx";
        } else {
            std::vector<fs::path> found;
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".onnx") {
                    found.push_back(entry.path());
                }
            }
            if (found.empty()) {
                return Status::not_found("No .onnx file found in directory: " + path);
            }
            std::sort(found.begin(), found.end());
            onnx_path = found.front();
        }
    } else {
        dir = p.parent_path();
    }

    auto mm_or = MmapFile::open(onnx_path.string());
    if (!mm_or) return mm_or.status();

    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Onnx;
    archive->source_path = onnx_path.string();
    archive->mapped_files.push_back(std::move(*mm_or));
    const MmapFile& mm = archive->mapped_files.back();

    // Parse ModelProto -> GraphProto (field 7).
    PbSlice model{mm.data(), mm.data() + mm.size()};
    PbSlice graph{};
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (model.key(f, w, bad)) {
        if (f == 7 && w == 2) {
            if (!model.bytes(graph)) {
                bad = true;
                break;
            }
        } else if (!model.skip(w)) {
            bad = true;
            break;
        }
    }
    if (bad || !graph.p) {
        return Status::invalid_argument("Invalid ONNX protobuf (missing GraphProto): " + onnx_path.string());
    }

    std::vector<RawOnnxTensor> raw_tensors;
    std::vector<RawOnnxNode> nodes;
    while (graph.key(f, w, bad)) {
        PbSlice sub{};
        if ((f == 1 || f == 5) && w == 2) {
            if (!graph.bytes(sub)) {
                bad = true;
                break;
            }
            if (f == 1) {
                RawOnnxNode n;
                if (!parse_onnx_node(sub, n)) {
                    bad = true;
                    break;
                }
                nodes.push_back(std::move(n));
            } else {
                RawOnnxTensor t;
                if (!parse_onnx_tensor(sub, t)) {
                    bad = true;
                    break;
                }
                raw_tensors.push_back(std::move(t));
            }
        } else if (!graph.skip(w)) {
            bad = true;
            break;
        }
    }
    if (bad) {
        return Status::invalid_argument("Malformed ONNX GraphProto in " + onnx_path.string());
    }

    // Map anonymous initializers ("onnx::*", "val_*") and track MatMul/Gemm weight transpose semantics.
    struct LinearConsumer {
        std::string path;
        bool needs_transpose = false;
    };
    std::unordered_map<std::string, std::string> rename_map;
    std::unordered_map<std::string, int> uses;
    std::unordered_map<std::string, LinearConsumer> matmul_consumer;
    std::unordered_map<std::string, int> non_matmul_uses;
    std::unordered_map<std::string, std::string> transpose_in_to_out;
    std::unordered_map<std::string, std::string> gather_out_to_in;

    for (const auto& n : nodes) {
        const std::string np = node_path(n);
        if (n.op_type == "Transpose" && !n.inputs.empty() && !n.outputs.empty()) {
            transpose_in_to_out[n.inputs[0]] = n.outputs[0];
        } else if (n.op_type == "Gather" && !n.inputs.empty() && !n.outputs.empty()) {
            gather_out_to_in[n.outputs[0]] = n.inputs[0];
        }
        for (std::size_t i = 0; i < n.inputs.size(); ++i) {
            const std::string& inp = n.inputs[i];
            if (inp.empty()) continue;
            ++uses[inp];
            const bool is_mm_w = (n.op_type == "MatMul" && i == 1);
            const bool is_gemm_w = (n.op_type == "Gemm" && i == 1);
            if (is_mm_w || is_gemm_w) {
                const bool trans_b = is_gemm_w && n.int_attrs.count("transB") && n.int_attrs.at("transB") != 0;
                matmul_consumer[inp] = LinearConsumer{np, !trans_b};
            } else {
                ++non_matmul_uses[inp];
            }
            if (is_anon_onnx_name(inp) && (i == 1 || i == 2) && !np.empty()) {
                rename_map[inp] = np + (i == 1 ? ".weight" : ".bias");
            }
        }
    }

    // Cache mapped external data files (e.g. model.onnx.data).
    std::unordered_map<std::string, std::size_t> ext_file_idx;
    auto open_ext_file = [&](const std::string& loc) -> StatusOr<const MmapFile*> {
        auto it = ext_file_idx.find(loc);
        if (it != ext_file_idx.end()) return &archive->mapped_files[it->second];
        fs::path ext_p = fs::path(loc).is_absolute() ? fs::path(loc) : (dir / loc);
        auto emm = MmapFile::open(ext_p.string());
        if (!emm) return emm.status();
        const std::size_t idx = archive->mapped_files.size();
        archive->mapped_files.push_back(std::move(*emm));
        ext_file_idx.emplace(loc, idx);
        return &archive->mapped_files[idx];
    };

    auto push_owned = [&](const std::string& out_name, DType dt,
                          std::vector<int64_t> shape, std::vector<uint8_t>&& buf) {
        archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
        WeightTensor wt;
        wt.name = out_name;
        wt.dtype = dt;
        wt.shape = std::move(shape);
        wt.data = archive->owned_buffers.back()->data();
        wt.nbytes = archive->owned_buffers.back()->size();
        archive->tensors[out_name] = std::move(wt);
    };

    // Phase 1: Resolve all initializers (inline, external .data, or typed field arrays) so graph quant nodes
    // (ONNX Runtime GenAI MatMulNBits & ONNX DequantizeLinear) can consume their packed weights + scales!
    std::unordered_map<std::string, ResolvedOnnxInit> resolved;
    std::vector<std::string> init_order;
    init_order.reserve(raw_tensors.size());

    for (const auto& rt : raw_tensors) {
        uint32_t esz = 0;
        if (!onnx_elem_bytes(rt.data_type, esz)) {
            SI_LOG_WARN("Skipping ONNX initializer '%s' with unsupported data_type=%llu",
                        rt.name.c_str(), static_cast<unsigned long long>(rt.data_type));
            continue;
        }
        uint64_t numel = 1;
        for (int64_t d : rt.dims) {
            if (d < 0 || (d > 0 && numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d))) {
                return Status::invalid_argument("Invalid ONNX tensor shape for " + rt.name);
            }
            numel *= static_cast<uint64_t>(d);
        }
        if (numel > std::numeric_limits<uint64_t>::max() / esz) {
            return Status::invalid_argument("ONNX tensor byte size overflow for " + rt.name);
        }
        const bool is_nibble_4b = (rt.data_type == 21 || rt.data_type == 22 || rt.data_type == 23);
        const uint64_t nbytes = is_nibble_4b ? ((numel + 1u) / 2u) : (numel * esz);

        ResolvedOnnxInit ri;
        ri.data_type = rt.data_type;
        ri.dims = rt.dims;
        ri.numel = numel;
        ri.nbytes = nbytes;

        if (rt.external) {
            if (rt.ext_location.empty()) {
                return Status::invalid_argument("ONNX external tensor missing location: " + rt.name);
            }
            auto ef_or = open_ext_file(rt.ext_location);
            if (!ef_or) return ef_or.status();
            const MmapFile* ef = *ef_or;
            const uint64_t len = rt.has_ext_length ? rt.ext_length : nbytes;
            if (len != nbytes || rt.ext_offset > ef->size() || len > ef->size() - rt.ext_offset) {
                return Status::invalid_argument("ONNX external tensor out of bounds: " + rt.name);
            }
            ri.ptr = ef->data() + rt.ext_offset;
        } else if (rt.raw.p) {
            if (static_cast<uint64_t>(rt.raw.e - rt.raw.p) != nbytes) {
                return Status::invalid_argument("ONNX raw_data length mismatch for " + rt.name);
            }
            ri.ptr = rt.raw.p;
        } else if (!rt.float_data.empty()) {
            if (rt.data_type != 1 || rt.float_data.size() != numel) {
                return Status::invalid_argument("ONNX float_data mismatch for " + rt.name);
            }
            ri.scratch.resize(static_cast<std::size_t>(nbytes));
            std::memcpy(ri.scratch.data(), rt.float_data.data(), ri.scratch.size());
            ri.ptr = ri.scratch.data();
        } else if (!rt.double_data.empty()) {
            if (rt.data_type != 11 || rt.double_data.size() != numel) {
                return Status::invalid_argument("ONNX double_data mismatch for " + rt.name);
            }
            ri.scratch.resize(static_cast<std::size_t>(nbytes));
            std::memcpy(ri.scratch.data(), rt.double_data.data(), ri.scratch.size());
            ri.ptr = ri.scratch.data();
        } else if (!rt.uint64_data.empty()) {
            if ((rt.data_type != 12 && rt.data_type != 13) || rt.uint64_data.size() != numel) {
                return Status::invalid_argument("ONNX uint64_data mismatch for " + rt.name);
            }
            ri.scratch.resize(static_cast<std::size_t>(nbytes));
            if (rt.data_type == 13) {
                std::memcpy(ri.scratch.data(), rt.uint64_data.data(), ri.scratch.size());
            } else {
                for (std::size_t i = 0; i < numel; ++i) {
                    const uint32_t u = static_cast<uint32_t>(rt.uint64_data[i]);
                    std::memcpy(ri.scratch.data() + i * 4u, &u, 4u);
                }
            }
            ri.ptr = ri.scratch.data();
        } else if (!rt.int32_data.empty()) {
            ri.scratch.resize(static_cast<std::size_t>(nbytes), 0u);
            if (is_nibble_4b) {
                if (rt.int32_data.size() == nbytes) {
                    for (std::size_t i = 0; i < nbytes; ++i) ri.scratch[i] = static_cast<uint8_t>(rt.int32_data[i]);
                } else if (rt.int32_data.size() == numel) {
                    for (std::size_t i = 0; i < numel; ++i) {
                        const uint8_t nib = static_cast<uint8_t>(rt.int32_data[i] & 0x0F);
                        ri.scratch[i >> 1] |= static_cast<uint8_t>(nib << ((i & 1u) * 4u));
                    }
                } else {
                    return Status::invalid_argument("ONNX int32_data count mismatch for " + rt.name);
                }
            } else {
                if (rt.int32_data.size() != numel) {
                    return Status::invalid_argument("ONNX int32_data count mismatch for " + rt.name);
                }
                if (rt.data_type == 6) {
                    std::memcpy(ri.scratch.data(), rt.int32_data.data(), ri.scratch.size());
                } else if (rt.data_type == 4 || rt.data_type == 5 || rt.data_type == 10 || rt.data_type == 16) {
                    for (std::size_t i = 0; i < numel; ++i) {
                        const uint16_t u = static_cast<uint16_t>(rt.int32_data[i]);
                        std::memcpy(ri.scratch.data() + i * 2u, &u, 2u);
                    }
                } else if (rt.data_type == 2 || rt.data_type == 3 || rt.data_type == 9 ||
                           rt.data_type == 17 || rt.data_type == 18 || rt.data_type == 19 || rt.data_type == 20) {
                    for (std::size_t i = 0; i < numel; ++i) ri.scratch[i] = static_cast<uint8_t>(rt.int32_data[i]);
                } else {
                    return Status::invalid_argument("ONNX int32_data unsupported dtype for " + rt.name);
                }
            }
            ri.ptr = ri.scratch.data();
        } else if (!rt.int64_data.empty()) {
            if (rt.data_type != 7 || rt.int64_data.size() != numel) {
                return Status::invalid_argument("ONNX int64_data mismatch for " + rt.name);
            }
            ri.scratch.resize(static_cast<std::size_t>(nbytes));
            std::memcpy(ri.scratch.data(), rt.int64_data.data(), ri.scratch.size());
            ri.ptr = ri.scratch.data();
        } else if (nbytes > 0) {
            return Status::invalid_argument("ONNX tensor has no data: " + rt.name);
        }

        if (nbytes == 0) continue;
        init_order.push_back(rt.name);
        resolved[rt.name] = std::move(ri);
    }

    // Phase 2: Unpack ONNX Runtime GenAI MatMulNBits & ONNX DequantizeLinear quantized weight nodes!
    std::unordered_set<std::string> consumed;
    std::size_t n_nbits = 0, n_deq = 0;
    for (const auto& n : nodes) {
        if (n.op_type == "MatMulNBits" && n.inputs.size() >= 3) {
            auto bit = resolved.find(n.inputs[1]);
            auto sit = resolved.find(n.inputs[2]);
            if (bit == resolved.end() || sit == resolved.end()) continue;
            const ResolvedOnnxInit& bt = bit->second;
            const ResolvedOnnxInit& st = sit->second;
            const ResolvedOnnxInit* zt = nullptr;
            if (n.inputs.size() >= 4 && !n.inputs[3].empty()) {
                auto zit = resolved.find(n.inputs[3]);
                if (zit != resolved.end()) zt = &zit->second;
            }
            const uint32_t bits = n.int_attrs.count("bits") ? static_cast<uint32_t>(n.int_attrs.at("bits")) : 4u;
            const uint32_t block_size = n.int_attrs.count("block_size") ? static_cast<uint32_t>(n.int_attrs.at("block_size")) : 32u;
            const uint32_t K = n.int_attrs.count("K") ? static_cast<uint32_t>(n.int_attrs.at("K")) : 0u;
            const uint32_t N = n.int_attrs.count("N") ? static_cast<uint32_t>(n.int_attrs.at("N")) : 0u;
            if ((bits != 2u && bits != 4u && bits != 8u) || block_size == 0 || K == 0 || N == 0) continue;
            const uint32_t n_blocks = (K + block_size - 1u) / block_size;
            const uint32_t blob_bytes = (block_size * bits) / 8u;
            if (blob_bytes == 0u ||
                bt.nbytes < static_cast<uint64_t>(N) * n_blocks * blob_bytes ||
                st.numel < static_cast<uint64_t>(N) * n_blocks) {
                continue;
            }
            const bool signed_q = (bt.data_type == 3 || bt.data_type == 22);
            const uint32_t zp_bytes_per_row = (bits == 2u) ? ((n_blocks + 3u) / 4u)
                                            : (bits == 4u) ? ((n_blocks + 1u) / 2u) : n_blocks;
            const float default_zp = signed_q ? 0.0f : ((bits == 2u) ? 2.0f : (bits == 4u) ? 8.0f : 128.0f);

            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const float sc = read_onnx_scalar_f32(st, static_cast<std::size_t>(r) * n_blocks + b);
                    float zp = default_zp;
                    if (zt) {
                        if ((zt->data_type == 2 || zt->data_type == 3 || zt->data_type == 21 || zt->data_type == 22) &&
                            zt->nbytes >= static_cast<uint64_t>(N) * zp_bytes_per_row) {
                            if (bits == 2u) {
                                const uint8_t zb = zt->ptr[static_cast<std::size_t>(r) * zp_bytes_per_row + (b >> 2)];
                                zp = static_cast<float>((zb >> ((b & 3u) * 2u)) & 0x03u);
                            } else if (bits == 4u) {
                                const uint8_t zb = zt->ptr[static_cast<std::size_t>(r) * zp_bytes_per_row + (b >> 1)];
                                const uint8_t nib = ((b & 1u) == 0u) ? (zb & 0x0Fu) : (zb >> 4);
                                if (zt->data_type == 22) {
                                    zp = static_cast<float>((nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib));
                                } else {
                                    zp = static_cast<float>(nib);
                                }
                            } else {
                                zp = (zt->data_type == 3)
                                    ? static_cast<float>(reinterpret_cast<const int8_t*>(zt->ptr)[static_cast<std::size_t>(r) * zp_bytes_per_row + b])
                                    : static_cast<float>(zt->ptr[static_cast<std::size_t>(r) * zp_bytes_per_row + b]);
                            }
                        } else if (zt->numel >= static_cast<uint64_t>(N) * n_blocks) {
                            zp = read_onnx_scalar_f32(*zt, static_cast<std::size_t>(r) * n_blocks + b);
                        }
                    }
                    const uint8_t* blob = bt.ptr + (static_cast<std::size_t>(r) * n_blocks + b) * blob_bytes;
                    const uint32_t k_lim = std::min<uint32_t>(block_size, K - b * block_size);
                    for (uint32_t j = 0; j < k_lim; ++j) {
                        float qv = 0.0f;
                        if (bits == 2u) {
                            const uint8_t pk = blob[j >> 2];
                            qv = static_cast<float>((pk >> ((j & 3u) * 2u)) & 0x03u);
                        } else if (bits == 4u) {
                            const uint8_t pk = blob[j >> 1];
                            const uint8_t nib = ((j & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4);
                            qv = signed_q
                                ? static_cast<float>((nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib))
                                : static_cast<float>(nib);
                        } else {
                            qv = signed_q
                                ? static_cast<float>(reinterpret_cast<const int8_t*>(blob)[j])
                                : static_cast<float>(blob[j]);
                        }
                        dst16[static_cast<std::size_t>(r) * K + b * block_size + j] =
                            f32_to_f16((qv - zp) * sc);
                    }
                }
            }
            std::string out_name = node_path(n);
            if (!out_name.empty()) {
                out_name += ".weight";
            } else {
                out_name = n.inputs[1];
                for (const char* sfx : {".qweight", "_qweight", ".B", "_B"}) {
                    const std::size_t slen = std::strlen(sfx);
                    if (out_name.size() > slen && out_name.compare(out_name.size() - slen, slen, sfx) == 0) {
                        out_name.resize(out_name.size() - slen);
                        out_name += ".weight";
                        break;
                    }
                }
            }
            push_owned(out_name, DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(n.inputs[1]);
            consumed.insert(n.inputs[2]);
            if (zt) consumed.insert(n.inputs[3]);
            ++n_nbits;
        } else if (n.op_type == "MatMulInteger" && n.inputs.size() >= 2) {
            // ONNX Runtime dynamic INT8/UINT8 quantized MatMul:
            //   inputs[1] = weight_quantized [K, N] (INT8/UINT8), inputs[3] = optional weight_zero_point
            //   scale initializer = <base>_scale (replacing trailing "_quantized" on inputs[1])
            auto bit = resolved.find(n.inputs[1]);
            if (bit == resolved.end() || bit->second.dims.size() != 2) continue;
            const ResolvedOnnxInit& bt = bit->second;
            const uint64_t K = static_cast<uint64_t>(bt.dims[0]);
            const uint64_t N = static_cast<uint64_t>(bt.dims[1]);
            if (K == 0 || N == 0) continue;
            const ResolvedOnnxInit* zt = nullptr;
            if (n.inputs.size() >= 4 && !n.inputs[3].empty()) {
                auto zit = resolved.find(n.inputs[3]);
                if (zit != resolved.end()) zt = &zit->second;
            }
            std::string sc_name;
            const ResolvedOnnxInit* st = nullptr;
            const std::string& bname = n.inputs[1];
            if (bname.ends_with("_quantized")) {
                sc_name = bname.substr(0, bname.size() - std::strlen("_quantized")) + "_scale";
            } else {
                sc_name = bname + "_scale";
            }
            if (auto sit = resolved.find(sc_name); sit != resolved.end()) {
                st = &sit->second;
            }
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N * K) * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (uint64_t r = 0; r < K; ++r) {
                for (uint64_t c = 0; c < N; ++c) {
                    const float qv = read_onnx_scalar_f32(bt, static_cast<std::size_t>(r * N + c));
                    const float sc = st ? read_onnx_scalar_f32(*st, (st->numel >= N) ? static_cast<std::size_t>(c) : 0u) : 1.0f;
                    const float zp = zt ? read_onnx_scalar_f32(*zt, (zt->numel >= N) ? static_cast<std::size_t>(c) : 0u) : 0.0f;
                    // Transpose [K, N] -> [N, K] for Smoothinfer row-major weight layout
                    dst16[static_cast<std::size_t>(c * K + r)] = f32_to_f16((qv - zp) * sc);
                }
            }
            std::string out_name = node_path(n);
            if (!out_name.empty()) {
                out_name += ".weight";
            } else if (bname.ends_with("_quantized")) {
                out_name = bname.substr(0, bname.size() - std::strlen("_quantized"));
            } else {
                out_name = bname;
            }
            push_owned(out_name, DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(n.inputs[1]);
            if (st) consumed.insert(sc_name);
            if (zt) consumed.insert(n.inputs[3]);
            ++n_deq;
        } else if (n.op_type == "DequantizeLinear" && n.inputs.size() >= 2) {
            std::string x_init_name = n.inputs[0];
            bool from_gather = false;
            auto xit = resolved.find(x_init_name);
            if (xit == resolved.end()) {
                if (auto git = gather_out_to_in.find(n.inputs[0]); git != gather_out_to_in.end()) {
                    x_init_name = git->second;
                    xit = resolved.find(x_init_name);
                    from_gather = (xit != resolved.end());
                }
            }
            auto sit = resolved.find(n.inputs[1]);
            if (xit == resolved.end() || sit == resolved.end()) continue;
            const ResolvedOnnxInit& xt = xit->second;
            const ResolvedOnnxInit& st = sit->second;
            const ResolvedOnnxInit* zt = nullptr;
            if (n.inputs.size() >= 3 && !n.inputs[2].empty()) {
                auto zit = resolved.find(n.inputs[2]);
                if (zit != resolved.end()) zt = &zit->second;
            }
            const std::size_t rank = xt.dims.size();
            if (rank == 0 || xt.numel == 0 || st.numel == 0) continue;
            int64_t axis = n.int_attrs.count("axis") ? n.int_attrs.at("axis") : 1;
            if (axis < 0) axis += static_cast<int64_t>(rank);
            if (axis < 0 || static_cast<std::size_t>(axis) >= rank) axis = 0;
            const uint32_t block_size = n.int_attrs.count("block_size")
                ? static_cast<uint32_t>(std::max<int64_t>(0, n.int_attrs.at("block_size"))) : 0u;

            // Precompute strides for broadcasting scale/zero_point onto x's shape
            std::vector<uint64_t> x_strides(rank, 1u);
            for (std::size_t d = rank; d-- > 1u;) x_strides[d - 1] = x_strides[d] * static_cast<uint64_t>(xt.dims[d]);
            std::vector<uint64_t> s_strides(st.dims.size(), 1u);
            for (std::size_t d = st.dims.size(); d-- > 1u;) {
                s_strides[d - 1] = s_strides[d] * static_cast<uint64_t>(st.dims[d]);
            }

            std::vector<float> f32(static_cast<std::size_t>(xt.numel));
            const bool is_scalar = (st.numel == 1u);
            const bool is_1d_axis = (!is_scalar && st.dims.size() == 1u &&
                                     static_cast<uint64_t>(st.dims[0]) == static_cast<uint64_t>(xt.dims[axis]));
            const bool is_same_rank = (!is_scalar && !is_1d_axis && st.dims.size() == rank);

            for (uint64_t idx = 0; idx < xt.numel; ++idx) {
                std::size_t si = 0;
                if (is_scalar) {
                    si = 0;
                } else if (is_1d_axis) {
                    const uint64_t coord_a = (idx / x_strides[axis]) % static_cast<uint64_t>(xt.dims[axis]);
                    si = static_cast<std::size_t>(coord_a);
                } else if (is_same_rank) {
                    uint64_t rem = idx;
                    uint64_t sidx = 0;
                    for (std::size_t d = 0; d < rank; ++d) {
                        uint64_t c = rem / x_strides[d];
                        rem %= x_strides[d];
                        if (d == static_cast<std::size_t>(axis) && block_size > 0u) c /= block_size;
                        if (st.dims[d] > 1) sidx += std::min<uint64_t>(c, static_cast<uint64_t>(st.dims[d] - 1)) * s_strides[d];
                    }
                    si = static_cast<std::size_t>(std::min<uint64_t>(sidx, st.numel - 1u));
                }
                const float xval = read_onnx_scalar_f32(xt, static_cast<std::size_t>(idx));
                const float sc = read_onnx_scalar_f32(st, si);
                const float zp = zt ? read_onnx_scalar_f32(*zt, std::min<std::size_t>(si, static_cast<std::size_t>(zt->numel - 1u))) : 0.0f;
                f32[static_cast<std::size_t>(idx)] = (xval - zp) * sc;
            }

            std::string out_name = x_init_name;
            bool do_transpose = false;
            bool named_from_consumer = false;
            if (from_gather) {
                if (out_name.ends_with("_quantized")) {
                    out_name.resize(out_name.size() - std::strlen("_quantized"));
                }
                named_from_consumer = true;
            } else if (!n.outputs.empty() && !n.outputs[0].empty()) {
                const std::string& y = n.outputs[0];
                if (auto mc = matmul_consumer.find(y); mc != matmul_consumer.end() && non_matmul_uses[y] == 0) {
                    do_transpose = (rank == 2 && mc->second.needs_transpose);
                    if (!mc->second.path.empty()) {
                        out_name = mc->second.path + ".weight";
                        named_from_consumer = true;
                    }
                } else if (auto tr = transpose_in_to_out.find(y); tr != transpose_in_to_out.end()) {
                    if (auto mc2 = matmul_consumer.find(tr->second); mc2 != matmul_consumer.end() && !mc2->second.path.empty()) {
                        out_name = mc2->second.path + ".weight";
                        named_from_consumer = true;
                    }
                }
            }
            if (!named_from_consumer) {
                if (auto it = rename_map.find(n.inputs[0]); it != rename_map.end() && uses[n.inputs[0]] == 1) {
                    out_name = it->second;
                } else {
                    const std::string np = node_path(n);
                    if (!np.empty() && (is_anon_onnx_name(out_name) || out_name.find("quantized") != std::string::npos ||
                                        out_name.ends_with("_q") || out_name.ends_with(".qweight"))) {
                        out_name = np + ".weight";
                    } else if (!n.outputs.empty() && looks_like_weight_name(n.outputs[0])) {
                        out_name = n.outputs[0];
                    }
                }
            }
            std::vector<int64_t> out_dims = xt.dims;
            if (do_transpose && rank == 2) {
                const uint64_t R = static_cast<uint64_t>(xt.dims[0]);
                const uint64_t C = static_cast<uint64_t>(xt.dims[1]);
                std::vector<float> f32_t(f32.size());
                for (uint64_t r = 0; r < R; ++r) {
                    for (uint64_t c = 0; c < C; ++c) {
                        f32_t[static_cast<std::size_t>(c * R + r)] = f32[static_cast<std::size_t>(r * C + c)];
                    }
                }
                f32 = std::move(f32_t);
                out_dims = {xt.dims[1], xt.dims[0]};
            }
            if (rank <= 1) {
                std::vector<uint8_t> buf(f32.size() * sizeof(float));
                std::memcpy(buf.data(), f32.data(), buf.size());
                push_owned(out_name, DType::F32, std::move(out_dims), std::move(buf));
            } else {
                std::vector<uint8_t> f16_buf(f32.size() * sizeof(uint16_t));
                auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
                for (std::size_t i = 0; i < f32.size(); ++i) dst16[i] = f32_to_f16(f32[i]);
                push_owned(out_name, DType::F16, std::move(out_dims), std::move(f16_buf));
            }
            consumed.insert(x_init_name);
            consumed.insert(n.inputs[1]);
            if (zt) consumed.insert(n.inputs[2]);
            ++n_deq;
        } else if (n.op_type == "GatherBlockQuantized" && n.inputs.size() >= 3) {
            // ONNX Runtime GenAI quantized embeddings:
            //   input[0] = data [V, n_blocks, blob_bytes] or [V, K/2] (U8/I8/U4/I4)
            //   input[1] = indices (runtime token IDs)
            //   input[2] = scales [V, n_blocks] (F16/F32/BF16)
            //   input[3] = optional zero_points (packed U8/U4/I4 or float)
            auto dit = resolved.find(n.inputs[0]);
            auto sit = resolved.find(n.inputs[2]);
            if (dit == resolved.end() || sit == resolved.end()) continue;
            const ResolvedOnnxInit& dt = dit->second;
            const ResolvedOnnxInit& st = sit->second;
            const ResolvedOnnxInit* zt = nullptr;
            if (n.inputs.size() >= 4 && !n.inputs[3].empty()) {
                auto zit = resolved.find(n.inputs[3]);
                if (zit != resolved.end()) zt = &zit->second;
            }
            const uint32_t bits = n.int_attrs.count("bits") ? static_cast<uint32_t>(n.int_attrs.at("bits")) : 4u;
            const uint32_t block_size = n.int_attrs.count("block_size") ? static_cast<uint32_t>(n.int_attrs.at("block_size")) : 32u;
            if ((bits != 4u && bits != 8u) || block_size == 0 || st.dims.size() != 2 || dt.dims.size() < 2) continue;
            const uint32_t V = static_cast<uint32_t>(st.dims[0]);
            const uint32_t n_blocks = static_cast<uint32_t>(st.dims[1]);
            if (V == 0 || n_blocks == 0 || static_cast<uint32_t>(dt.dims[0]) != V) continue;
            const bool is_onnx_4b_type = (dt.data_type == 21 || dt.data_type == 22);
            const uint32_t K = (is_onnx_4b_type && dt.dims.size() == 2 && dt.dims[1] > 0)
                ? static_cast<uint32_t>(dt.dims[1])
                : (n_blocks * block_size);
            if (K == 0 || K > n_blocks * block_size) continue;
            const uint64_t total_elems = static_cast<uint64_t>(V) * K;
            const uint64_t need_bytes = (bits == 4u) ? ((total_elems + 1u) / 2u) : total_elems;
            const uint32_t row_bytes = (bits == 4u) ? ((K + 1u) / 2u) : K;
            if (dt.nbytes < need_bytes) continue;

            const bool signed_q = (dt.data_type == 3 || dt.data_type == 22);
            const float default_zp = signed_q ? 0.0f : ((bits == 4u) ? 8.0f : 128.0f);
            const uint32_t zp_bytes_per_row = (bits == 4u) ? ((n_blocks + 1u) / 2u) : n_blocks;

            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(V) * K * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (uint32_t r = 0; r < V; ++r) {
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const float sc = read_onnx_scalar_f32(st, static_cast<std::size_t>(r) * n_blocks + b);
                    float zp = default_zp;
                    if (zt) {
                        if ((zt->data_type == 2 || zt->data_type == 21 || zt->data_type == 22) &&
                            zt->nbytes >= static_cast<uint64_t>(V) * zp_bytes_per_row) {
                            if (bits == 4u) {
                                const uint8_t zb = zt->ptr[static_cast<std::size_t>(r) * zp_bytes_per_row + (b >> 1)];
                                const uint8_t nib = ((b & 1u) == 0u) ? (zb & 0x0Fu) : (zb >> 4);
                                if (zt->data_type == 22) {
                                    zp = static_cast<float>((nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib));
                                } else {
                                    zp = static_cast<float>(nib);
                                }
                            } else {
                                zp = static_cast<float>(zt->ptr[static_cast<std::size_t>(r) * zp_bytes_per_row + b]);
                            }
                        } else if (zt->numel >= static_cast<uint64_t>(V) * n_blocks) {
                            zp = read_onnx_scalar_f32(*zt, static_cast<std::size_t>(r) * n_blocks + b);
                        }
                    }
                    const uint32_t col_start = b * block_size;
                    const uint32_t j_lim = (col_start < K) ? std::min<uint32_t>(block_size, K - col_start) : 0u;
                    for (uint32_t j = 0; j < j_lim; ++j) {
                        const uint32_t col = col_start + j;
                        float qv = 0.0f;
                        if (bits == 4u) {
                            if (is_onnx_4b_type) {
                                qv = read_onnx_scalar_f32(dt, static_cast<std::size_t>(r) * K + col);
                            } else {
                                const uint8_t pk = dt.ptr[static_cast<std::size_t>(r) * row_bytes + (col >> 1)];
                                const uint8_t nib = ((col & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4);
                                qv = signed_q ? static_cast<float>((nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib))
                                              : static_cast<float>(nib);
                            }
                        } else {
                            qv = signed_q ? static_cast<float>(reinterpret_cast<const int8_t*>(dt.ptr)[static_cast<std::size_t>(r) * row_bytes + col])
                                          : static_cast<float>(dt.ptr[static_cast<std::size_t>(r) * row_bytes + col]);
                        }
                        dst16[static_cast<std::size_t>(r) * K + col] = f32_to_f16((qv - zp) * sc);
                    }
                }
            }
            std::string out_name = node_path(n);
            if (!out_name.empty()) {
                out_name += ".weight";
            } else {
                out_name = n.inputs[0];
            }
            push_owned(out_name, DType::F16, {static_cast<int64_t>(V), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(n.inputs[0]);
            consumed.insert(n.inputs[2]);
            if (zt) consumed.insert(n.inputs[3]);
            ++n_nbits;
        }
    }

    // Phase 3: Emit remaining unconsumed initializers (zero-copy when aligned & native).
    for (const std::string& rname : init_order) {
        if (consumed.count(rname)) continue;
        auto& ri = resolved[rname];
        const bool is_nibble_4b = (ri.data_type == 21 || ri.data_type == 22 || ri.data_type == 23);

        std::string out_name = rname;
        if (auto it = rename_map.find(rname); it != rename_map.end() && uses[rname] == 1) {
            out_name = it->second;
        }
        bool do_transpose = false;
        if (ri.dims.size() == 2) {
            if (auto mc = matmul_consumer.find(rname); mc != matmul_consumer.end() && non_matmul_uses[rname] == 0) {
                do_transpose = mc->second.needs_transpose;
            }
        }
        std::vector<int64_t> out_dims = do_transpose ? std::vector<int64_t>{ri.dims[1], ri.dims[0]} : ri.dims;

        DType native_dt = DType::F32;
        if (onnx_native_dtype(ri.data_type, native_dt)) {
            if (do_transpose) {
                uint32_t esz = 4;
                onnx_elem_bytes(ri.data_type, esz);
                auto tbuf = transpose_2d_bytes(ri.ptr, static_cast<uint64_t>(ri.dims[0]),
                                               static_cast<uint64_t>(ri.dims[1]), esz);
                push_owned(out_name, native_dt, std::move(out_dims), std::move(tbuf));
            } else {
                const bool is_scratch = (!ri.scratch.empty());
                const bool aligned = ((reinterpret_cast<std::uintptr_t>(ri.ptr) & 15u) == 0u);
                if (!is_scratch && aligned) {
                    WeightTensor wt;
                    wt.name = out_name;
                    wt.dtype = native_dt;
                    wt.shape = std::move(out_dims);
                    wt.data = ri.ptr;
                    wt.nbytes = static_cast<std::size_t>(ri.nbytes);
                    archive->tensors[out_name] = std::move(wt);
                } else {
                    std::vector<uint8_t> buf = is_scratch
                        ? std::move(ri.scratch)
                        : std::vector<uint8_t>(ri.ptr, ri.ptr + ri.nbytes);
                    push_owned(out_name, native_dt, std::move(out_dims), std::move(buf));
                }
            }
        } else if (ri.data_type == 18 || ri.data_type == 19 || ri.data_type == 20 || is_nibble_4b) {
            // FLOAT8E4M3FNUZ (18), FLOAT8E5M2 (19), FLOAT8E5M2FNUZ (20), UINT4 (21), INT4 (22), FLOAT4E2M1 (23) -> F16
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(ri.numel) * sizeof(uint16_t));
            auto* dst = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (std::size_t i = 0; i < ri.numel; ++i) {
                dst[i] = f32_to_f16(read_onnx_scalar_f32(ri, i));
            }
            if (do_transpose) {
                f16_buf = transpose_2d_bytes(f16_buf.data(), static_cast<uint64_t>(ri.dims[0]),
                                             static_cast<uint64_t>(ri.dims[1]), sizeof(uint16_t));
            }
            push_owned(out_name, DType::F16, std::move(out_dims), std::move(f16_buf));
        } else {
            // Convert UINT8 / UINT16 / INT16 / INT64 / UINT32 / UINT64 / BOOL / DOUBLE -> F32
            std::vector<uint8_t> f32_buf(static_cast<std::size_t>(ri.numel) * sizeof(float));
            auto* dst = reinterpret_cast<float*>(f32_buf.data());
            for (std::size_t i = 0; i < ri.numel; ++i) {
                dst[i] = read_onnx_scalar_f32(ri, i);
            }
            if (do_transpose) {
                f32_buf = transpose_2d_bytes(f32_buf.data(), static_cast<uint64_t>(ri.dims[0]),
                                             static_cast<uint64_t>(ri.dims[1]), sizeof(float));
            }
            push_owned(out_name, DType::F32, std::move(out_dims), std::move(f32_buf));
        }
    }
    if (n_nbits || n_deq) {
        SI_LOG_INFO("Unpacked ONNX quantized weights: MatMulNBits=%zu DequantizeLinear=%zu", n_nbits, n_deq);
    }

    // Load sibling HuggingFace config.json (or Mistral params.json) & tokenizer if present.
    if (fs::exists(dir / "config.json")) {
        auto txt = read_text_file(dir / "config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_config_json(*j, archive->config);
        }
    } else if (fs::exists(dir / "params.json")) {
        auto txt = read_text_file(dir / "params.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_mistral_params_json(*j, archive->config);
        }
    }
    load_sibling_tokenizer(dir.string(), archive->tokenizer, archive->config);
    if (archive->find_tensor("lm_head.weight") == nullptr &&
        archive->find_tensor("output.weight") == nullptr &&
        archive->find_tensor("language_model.lm_head.weight") == nullptr) {
        archive->config.tie_word_embeddings = true;
    }
    if (archive->config.name.empty()) {
        archive->config.name = onnx_path.stem().string();
    }

    SI_LOG_INFO("Loaded ONNX '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                onnx_path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->config.vocab_size, archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
