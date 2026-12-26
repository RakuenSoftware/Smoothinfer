#include "model/onnx.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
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
    bool external = false;
    std::string ext_location;
    uint64_t ext_offset = 0;
    uint64_t ext_length = 0;
    bool has_ext_length = false;
};

struct RawOnnxNode {
    std::string name;
    std::vector<std::string> inputs;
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
        } else if (f == 13 && w == 2) {
            if (!t.bytes(sub)) return false;
            std::string ek, ev;
            if (!parse_kv_entry(sub, ek, ev)) return false;
            o.external = true;
            if (ek == "location") o.ext_location = std::move(ev);
            else if (ek == "offset") o.ext_offset = static_cast<uint64_t>(std::stoull(ev));
            else if (ek == "length") {
                o.ext_length = static_cast<uint64_t>(std::stoull(ev));
                o.has_ext_length = true;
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

bool parse_onnx_node(PbSlice n, RawOnnxNode& o) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (n.key(f, w, bad)) {
        PbSlice sub{};
        if (w == 2 && (f == 1 || f == 3)) {
            if (!n.bytes(sub)) return false;
            std::string s(reinterpret_cast<const char*>(sub.p), static_cast<std::size_t>(sub.e - sub.p));
            if (f == 1) o.inputs.push_back(std::move(s));
            else o.name = std::move(s);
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
//   1=FLOAT, 2=UINT8, 3=INT8, 5=INT16, 6=INT32, 7=INT64, 10=FLOAT16, 11=DOUBLE, 16=BFLOAT16, 17=FLOAT8E4M3FN
bool onnx_elem_bytes(uint64_t dt, uint32_t& esz) noexcept {
    switch (dt) {
        case 1:  esz = 4; return true;  // FLOAT
        case 2:  esz = 1; return true;  // UINT8
        case 3:  esz = 1; return true;  // INT8
        case 5:  esz = 2; return true;  // INT16
        case 6:  esz = 4; return true;  // INT32
        case 7:  esz = 8; return true;  // INT64
        case 10: esz = 2; return true;  // FLOAT16
        case 11: esz = 8; return true;  // DOUBLE
        case 16: esz = 2; return true;  // BFLOAT16
        case 17: esz = 1; return true;  // FLOAT8E4M3FN
        case 19: esz = 1; return true;  // FLOAT8E5M2
        case 21: esz = 1; return true;  // UINT4 (packed 2/byte)
        case 22: esz = 1; return true;  // INT4 (packed 2/byte)
        case 23: esz = 1; return true;  // FLOAT4E2M1 (packed 2/byte)
        default: return false;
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

    // Map anonymous "onnx::*" initializers to readable module names when uniquely consumed.
    std::unordered_map<std::string, std::string> rename_map;
    std::unordered_map<std::string, int> uses;
    for (const auto& n : nodes) {
        for (std::size_t i = 0; i < n.inputs.size(); ++i) {
            if (n.inputs[i].rfind("onnx::", 0) != 0) continue;
            ++uses[n.inputs[i]];
            const std::string np = node_path(n);
            if ((i == 1 || i == 2) && !np.empty()) {
                rename_map[n.inputs[i]] = np + (i == 1 ? ".weight" : ".bias");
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

        std::string out_name = rt.name;
        if (auto it = rename_map.find(rt.name); it != rename_map.end() && uses[rt.name] == 1) {
            out_name = it->second;
        }

        const uint8_t* src_ptr = nullptr;
        std::vector<uint8_t> scratch;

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
            src_ptr = ef->data() + rt.ext_offset;
        } else if (rt.raw.p) {
            if (static_cast<uint64_t>(rt.raw.e - rt.raw.p) != nbytes) {
                return Status::invalid_argument("ONNX raw_data length mismatch for " + rt.name);
            }
            src_ptr = rt.raw.p;
        } else if (!rt.float_data.empty()) {
            if (rt.data_type != 1 || rt.float_data.size() != numel) {
                return Status::invalid_argument("ONNX float_data mismatch for " + rt.name);
            }
            scratch.resize(static_cast<std::size_t>(nbytes));
            std::memcpy(scratch.data(), rt.float_data.data(), scratch.size());
            src_ptr = scratch.data();
        } else if (!rt.int32_data.empty()) {
            scratch.resize(static_cast<std::size_t>(nbytes), 0u);
            if (is_nibble_4b) {
                if (rt.int32_data.size() == nbytes) {
                    for (std::size_t i = 0; i < nbytes; ++i) {
                        scratch[i] = static_cast<uint8_t>(rt.int32_data[i]);
                    }
                } else if (rt.int32_data.size() == numel) {
                    for (std::size_t i = 0; i < numel; ++i) {
                        const uint8_t nib = static_cast<uint8_t>(rt.int32_data[i] & 0x0F);
                        scratch[i >> 1] |= static_cast<uint8_t>(nib << ((i & 1u) * 4u));
                    }
                } else {
                    return Status::invalid_argument("ONNX int32_data count mismatch for " + rt.name);
                }
            } else {
                if (rt.int32_data.size() != numel) {
                    return Status::invalid_argument("ONNX int32_data count mismatch for " + rt.name);
                }
                if (rt.data_type == 6) {
                    std::memcpy(scratch.data(), rt.int32_data.data(), scratch.size());
                } else if (rt.data_type == 10 || rt.data_type == 16 || rt.data_type == 5) {
                    for (std::size_t i = 0; i < numel; ++i) {
                        const uint16_t u = static_cast<uint16_t>(rt.int32_data[i]);
                        std::memcpy(scratch.data() + i * 2u, &u, 2u);
                    }
                } else if (rt.data_type == 2 || rt.data_type == 3 || rt.data_type == 17 || rt.data_type == 19) {
                    for (std::size_t i = 0; i < numel; ++i) {
                        scratch[i] = static_cast<uint8_t>(rt.int32_data[i]);
                    }
                } else {
                    return Status::invalid_argument("ONNX int32_data unsupported dtype for " + rt.name);
                }
            }
            src_ptr = scratch.data();
        } else if (!rt.int64_data.empty()) {
            if (rt.data_type != 7 || rt.int64_data.size() != numel) {
                return Status::invalid_argument("ONNX int64_data mismatch for " + rt.name);
            }
            scratch.resize(static_cast<std::size_t>(nbytes));
            std::memcpy(scratch.data(), rt.int64_data.data(), scratch.size());
            src_ptr = scratch.data();
        } else if (nbytes > 0) {
            return Status::invalid_argument("ONNX tensor has no data: " + rt.name);
        }

        if (nbytes == 0) continue;

        DType native_dt = DType::F32;
        if (onnx_native_dtype(rt.data_type, native_dt)) {
            const bool is_scratch = (!scratch.empty());
            const bool aligned = ((reinterpret_cast<std::uintptr_t>(src_ptr) & 15u) == 0u);
            if (!is_scratch && aligned) {
                WeightTensor wt;
                wt.name = out_name;
                wt.dtype = native_dt;
                wt.shape = rt.dims;
                wt.data = src_ptr;
                wt.nbytes = static_cast<std::size_t>(nbytes);
                archive->tensors[out_name] = std::move(wt);
            } else {
                std::vector<uint8_t> buf = is_scratch
                    ? std::move(scratch)
                    : std::vector<uint8_t>(src_ptr, src_ptr + nbytes);
                push_owned(out_name, native_dt, rt.dims, std::move(buf));
            }
        } else if (rt.data_type == 19) {
            // FLOAT8E5M2 -> F16
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(numel) * sizeof(uint16_t));
            auto* dst = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (std::size_t i = 0; i < numel; ++i) {
                dst[i] = f32_to_f16(fp8_e5m2_to_f32(src_ptr[i]));
            }
            push_owned(out_name, DType::F16, rt.dims, std::move(f16_buf));
        } else if (is_nibble_4b) {
            // ONNX opset-21 UINT4 (21) / INT4 (22) & opset-23 FLOAT4E2M1 (23), packed 2 nibbles/byte -> F16
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(numel) * sizeof(uint16_t));
            auto* dst = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (std::size_t i = 0; i < numel; ++i) {
                const uint8_t nib = static_cast<uint8_t>((src_ptr[i >> 1] >> ((i & 1u) * 4u)) & 0x0Fu);
                float v = 0.0f;
                if (rt.data_type == 21) {
                    v = static_cast<float>(nib);
                } else if (rt.data_type == 22) {
                    const int8_t sv = (nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib);
                    v = static_cast<float>(sv);
                } else {
                    v = fp4_e2m1_to_f32(nib);
                }
                dst[i] = f32_to_f16(v);
            }
            push_owned(out_name, DType::F16, rt.dims, std::move(f16_buf));
        } else {
            // Convert UINT8 / INT16 / INT64 / DOUBLE -> F32
            std::vector<uint8_t> f32_buf(static_cast<std::size_t>(numel) * sizeof(float));
            auto* dst = reinterpret_cast<float*>(f32_buf.data());
            for (std::size_t i = 0; i < numel; ++i) {
                if (rt.data_type == 2) {
                    dst[i] = static_cast<float>(src_ptr[i]);
                } else if (rt.data_type == 5) {
                    int16_t v = 0;
                    std::memcpy(&v, src_ptr + i * 2u, 2u);
                    dst[i] = static_cast<float>(v);
                } else if (rt.data_type == 7) {
                    int64_t v = 0;
                    std::memcpy(&v, src_ptr + i * 8u, 8u);
                    dst[i] = static_cast<float>(v);
                } else if (rt.data_type == 11) {
                    double v = 0.0;
                    std::memcpy(&v, src_ptr + i * 8u, 8u);
                    dst[i] = static_cast<float>(v);
                }
            }
            push_owned(out_name, DType::F32, rt.dims, std::move(f32_buf));
        }
    }

    // Load sibling HuggingFace config.json & tokenizer.json if present.
    if (fs::exists(dir / "config.json")) {
        auto txt = read_text_file(dir / "config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_config_json(*j, archive->config);
        }
    }
    load_sibling_tokenizer(dir.string(), archive->tokenizer, archive->config);
    archive->config.has_qk_norm =
        (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr ||
         archive->find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    archive->config.has_qkv_bias =
        (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr ||
         archive->find_tensor("blk.0.attn_q.bias") != nullptr);
    if (archive->find_tensor("lm_head.weight") == nullptr &&
        archive->find_tensor("output.weight") == nullptr) {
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
