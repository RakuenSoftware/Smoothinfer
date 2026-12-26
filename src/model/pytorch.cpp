#include "model/pytorch.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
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

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t rd_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t rd_u64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(rd_u32(p)) |
           (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

struct ZipEntry {
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
};

Status parse_zip_entries(const uint8_t* b, uint64_t n,
                         std::unordered_map<std::string, ZipEntry>& out) {
    if (n < 22) {
        return Status::invalid_argument("PyTorch file is too short to be a ZIP archive");
    }
    int64_t eocd = -1;
    const uint64_t lo = (n > 22 + 65535) ? (n - 22 - 65535) : 0;
    for (uint64_t at = n - 22 + 1; at-- > lo;) {
        if (rd_u32(b + at) == 0x06054B50u) {
            eocd = static_cast<int64_t>(at);
            break;
        }
    }
    if (eocd < 0 && b[0] == 0x80 && b[1] == 0x02 && b[2] == 0x8A) {
        return Status::unimplemented("Legacy pre-PyTorch-1.6 pickle checkpoint is unsupported; re-save as modern ZIP .pt or .safetensors");
    }
    if (eocd < 0) {
        return Status::invalid_argument("Missing ZIP end-of-central-directory record");
    }
    if (rd_u16(b + eocd + 4) != 0 || rd_u16(b + eocd + 6) != 0) {
        return Status::invalid_argument("Multi-disk ZIP archives are unsupported");
    }

    uint64_t count = rd_u16(b + eocd + 10);
    uint64_t cd_size = rd_u32(b + eocd + 12);
    uint64_t cd_off = rd_u32(b + eocd + 16);
    if (count == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu) {
        if (eocd < 20 || rd_u32(b + eocd - 20) != 0x07064B50u) {
            return Status::invalid_argument("ZIP64 archive missing end-record locator");
        }
        const uint64_t z = rd_u64(b + eocd - 20 + 8);
        if (n < 56 || z > n - 56 || rd_u32(b + z) != 0x06064B50u) {
            return Status::invalid_argument("ZIP64 end record outside file");
        }
        count = rd_u64(b + z + 32);
        cd_size = rd_u64(b + z + 40);
        cd_off = rd_u64(b + z + 48);
    }

    if (cd_off > n || cd_size > n - cd_off) {
        return Status::invalid_argument("ZIP central directory out of bounds");
    }
    if (count > (1ULL << 20)) {
        return Status::invalid_argument("ZIP archive contains too many entries");
    }

    uint64_t at = cd_off;
    const uint64_t end = cd_off + cd_size;
    for (uint64_t i = 0; i < count; ++i) {
        if (end - at < 46 || rd_u32(b + at) != 0x02014B50u) {
            return Status::invalid_argument("Malformed ZIP central directory entry");
        }
        const uint16_t flags = rd_u16(b + at + 8);
        const uint16_t method = rd_u16(b + at + 10);
        uint64_t csize = rd_u32(b + at + 20);
        uint64_t usize = rd_u32(b + at + 24);
        const uint64_t nl = rd_u16(b + at + 28);
        const uint64_t el = rd_u16(b + at + 30);
        const uint64_t cl = rd_u16(b + at + 32);
        uint64_t loff = rd_u32(b + at + 42);
        if (46 + nl + el + cl > end - at) {
            return Status::invalid_argument("ZIP central directory entry truncated");
        }
        const std::string name(reinterpret_cast<const char*>(b + at + 46), static_cast<std::size_t>(nl));
        const uint8_t* ex = b + at + 46 + nl;
        for (uint64_t e = 0; e + 4 <= el;) {
            const uint16_t id = rd_u16(ex + e);
            const uint16_t sz = rd_u16(ex + e + 2);
            if (e + 4 + sz > el) {
                return Status::invalid_argument("Malformed ZIP extra field in " + name);
            }
            if (id == 1) {
                uint64_t f = e + 4;
                const uint64_t fe = e + 4 + sz;
                auto take = [&](uint64_t& val) {
                    if (val != 0xFFFFFFFFu) return true;
                    if (f + 8 > fe) return false;
                    val = rd_u64(ex + f);
                    f += 8;
                    return true;
                };
                if (!take(usize) || !take(csize) || !take(loff)) {
                    return Status::invalid_argument("Truncated ZIP64 extra field in " + name);
                }
            }
            e += 4 + sz;
        }

        if (flags & 1u) {
            return Status::invalid_argument("Encrypted ZIP entry unsupported: " + name);
        }
        if (method != 0) {
            return Status::unimplemented("Compressed ZIP entry unsupported (method " +
                                         std::to_string(method) + "): " + name);
        }
        if (csize != usize) {
            return Status::invalid_argument("ZIP stored entry size mismatch: " + name);
        }
        if (n < 30 || loff > n - 30 || rd_u32(b + loff) != 0x04034B50u) {
            return Status::invalid_argument("Missing ZIP local header for " + name);
        }
        const uint64_t data_off = loff + 30 + rd_u16(b + loff + 26) + rd_u16(b + loff + 28);
        if (data_off > n || usize > n - data_off) {
            return Status::invalid_argument("ZIP entry payload out of bounds: " + name);
        }
        out.emplace(name, ZipEntry{b + data_off, usize});
        at += 46 + nl + el + cl;
    }
    return Status::ok();
}

enum class PtStorageType : uint8_t {
    Invalid = 0,
    F32, F16, BF16, I8, U8, I16, I32, I64, F64, Bool, FP8_E4M3, FP8_E5M2,
};

PtStorageType classify_storage(const std::string& cls) noexcept {
    if (cls == "torch.FloatStorage")         return PtStorageType::F32;
    if (cls == "torch.HalfStorage")          return PtStorageType::F16;
    if (cls == "torch.BFloat16Storage")      return PtStorageType::BF16;
    if (cls == "torch.CharStorage")          return PtStorageType::I8;
    if (cls == "torch.ByteStorage")          return PtStorageType::U8;
    if (cls == "torch.ShortStorage")         return PtStorageType::I16;
    if (cls == "torch.IntStorage")           return PtStorageType::I32;
    if (cls == "torch.LongStorage")          return PtStorageType::I64;
    if (cls == "torch.DoubleStorage")        return PtStorageType::F64;
    if (cls == "torch.BoolStorage")          return PtStorageType::Bool;
    if (cls == "torch.Float8_e4m3fnStorage") return PtStorageType::FP8_E4M3;
    if (cls == "torch.Float8_e5m2Storage")   return PtStorageType::FP8_E5M2;
    return PtStorageType::Invalid;
}

uint32_t storage_elem_bytes(PtStorageType st) noexcept {
    switch (st) {
        case PtStorageType::F32:      return 4;
        case PtStorageType::F16:      return 2;
        case PtStorageType::BF16:     return 2;
        case PtStorageType::I8:       return 1;
        case PtStorageType::U8:       return 1;
        case PtStorageType::I16:      return 2;
        case PtStorageType::I32:      return 4;
        case PtStorageType::I64:      return 8;
        case PtStorageType::F64:      return 8;
        case PtStorageType::Bool:     return 1;
        case PtStorageType::FP8_E4M3: return 1;
        case PtStorageType::FP8_E5M2: return 1;
        default:                      return 0;
    }
}

bool allowed_global(const std::string& g) noexcept {
    return g == "collections.OrderedDict" ||
           g == "torch._utils._rebuild_tensor_v3" ||
           g == "torch._utils._rebuild_tensor_v2" ||
           g == "torch._utils._rebuild_tensor" ||
           g == "torch._utils._rebuild_parameter" ||
           classify_storage(g) != PtStorageType::Invalid;
}

struct PickleVal {
    enum Kind : uint8_t {
        None, Bool, Int, Float, Str, Bytes, Tuple, List, Dict, Global, Storage, Tensor
    } kind = None;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<std::size_t> items;  // Tuple/List; Dict stores k0, v0, k1, v1, ...
    PtStorageType storage_type = PtStorageType::Invalid;
    std::string storage_cls;
    std::size_t storage_idx = 0;
    int64_t tensor_offset = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
};

class SafePickleVM {
public:
    SafePickleVM(const uint8_t* p, uint64_t n) : p_(p), n_(n) {}

    Status run(std::size_t& root_out) {
        auto line = [&](std::string& out) -> bool {
            const void* nl = std::memchr(p_ + at_, '\n', static_cast<std::size_t>(n_ - at_));
            if (!nl) return false;
            const auto* e = static_cast<const uint8_t*>(nl);
            if (static_cast<uint64_t>(e - (p_ + at_)) > 4096) return false;
            out.assign(reinterpret_cast<const char*>(p_ + at_), static_cast<std::size_t>(e - (p_ + at_)));
            at_ = static_cast<uint64_t>(e - p_) + 1;
            return true;
        };

        while (at_ < n_) {
            const uint8_t op = p_[at_++];
            Status st = Status::ok();
            switch (op) {
                case 0x80:  // PROTO
                    if (!need(1) || p_[at_] < 2 || p_[at_] > 5) {
                        return fail("Unsupported pickle protocol (expected 2..5)");
                    }
                    ++at_;
                    break;
                case 0x95:  // FRAME
                    if (!need(8)) return fail("Truncated FRAME");
                    at_ += 8;
                    break;
                case 'c': { // GLOBAL
                    std::string mod, name;
                    if (!line(mod) || !line(name)) return fail("Malformed GLOBAL");
                    st = push_global(mod, name);
                    break;
                }
                case 0x93: { // STACK_GLOBAL
                    std::size_t nm = 0, md = 0;
                    if (!pop(nm) || !pop(md) || pool_[nm].kind != PickleVal::Str || pool_[md].kind != PickleVal::Str) {
                        return fail("Invalid STACK_GLOBAL");
                    }
                    st = push_global(pool_[md].s, pool_[nm].s);
                    break;
                }
                case 'q': case 'r': case 0x94: { // BINPUT / LONG_BINPUT / MEMOIZE
                    uint32_t k = 0;
                    if (op == 'q') {
                        if (!need(1)) return fail("Truncated BINPUT");
                        k = p_[at_++];
                    } else if (op == 'r') {
                        if (!need(4)) return fail("Truncated LONG_BINPUT");
                        k = rd_u32(p_ + at_);
                        at_ += 4;
                    } else {
                        k = static_cast<uint32_t>(memo_.size());
                    }
                    if (stack_.empty() || memo_.size() >= kMaxStack) return fail("Invalid memo store");
                    memo_[k] = stack_.back();
                    break;
                }
                case 'h': case 'j': { // BINGET / LONG_BINGET
                    uint32_t k = 0;
                    if (op == 'h') {
                        if (!need(1)) return fail("Truncated BINGET");
                        k = p_[at_++];
                    } else {
                        if (!need(4)) return fail("Truncated LONG_BINGET");
                        k = rd_u32(p_ + at_);
                        at_ += 4;
                    }
                    auto it = memo_.find(k);
                    if (it == memo_.end()) return fail("Memo slot missing");
                    st = push(it->second);
                    break;
                }
                case '(': // MARK
                    if (marks_.size() >= kMaxStack) return fail("Too many pickle marks");
                    marks_.push_back(stack_.size());
                    break;
                case ')': { // EMPTY_TUPLE
                    PickleVal t;
                    t.kind = PickleVal::Tuple;
                    st = push(add(std::move(t)));
                    break;
                }
                case 't': case 0x85: case 0x86: case 0x87: { // TUPLE / TUPLE1..3
                    PickleVal t;
                    t.kind = PickleVal::Tuple;
                    if (op == 't') {
                        if (!pop_mark(t.items)) return fail("TUPLE without mark");
                    } else {
                        const int k = op - 0x84;
                        t.items.resize(static_cast<std::size_t>(k));
                        for (int j = k - 1; j >= 0; --j) {
                            if (!pop(t.items[static_cast<std::size_t>(j)])) return fail("Short tuple");
                        }
                    }
                    if (!account_items(t.items.size())) return fail("Container item limit exceeded");
                    st = push(add(std::move(t)));
                    break;
                }
                case ']': case '}': { // EMPTY_LIST / EMPTY_DICT
                    PickleVal c;
                    c.kind = (op == ']') ? PickleVal::List : PickleVal::Dict;
                    st = push(add(std::move(c)));
                    break;
                }
                case 'a': case 'e': { // APPEND / APPENDS
                    std::vector<std::size_t> items(1);
                    if (op == 'a') {
                        if (!pop(items[0])) return fail("APPEND underflow");
                    } else if (!pop_mark(items)) {
                        return fail("APPENDS without mark");
                    }
                    if (stack_.empty() || pool_[stack_.back()].kind != PickleVal::List) {
                        return fail("APPEND target is not a list");
                    }
                    if (!account_items(items.size())) return fail("Container item limit exceeded");
                    auto& dst = pool_[stack_.back()].items;
                    dst.insert(dst.end(), items.begin(), items.end());
                    break;
                }
                case 's': case 'u': { // SETITEM / SETITEMS
                    std::vector<std::size_t> kv(2);
                    if (op == 's') {
                        if (!pop(kv[1]) || !pop(kv[0])) return fail("SETITEM underflow");
                    } else if (!pop_mark(kv) || (kv.size() % 2u) != 0) {
                        return fail("SETITEMS malformed");
                    }
                    if (stack_.empty() || pool_[stack_.back()].kind != PickleVal::Dict) {
                        return fail("SETITEM target is not a dict");
                    }
                    if (!account_items(kv.size())) return fail("Container item limit exceeded");
                    auto& dst = pool_[stack_.back()].items;
                    dst.insert(dst.end(), kv.begin(), kv.end());
                    break;
                }
                case 'b': { // BUILD (e.g. OrderedDict _metadata)
                    std::size_t state = 0;
                    if (!pop(state)) return fail("BUILD underflow");
                    if (stack_.empty() || pool_[stack_.back()].kind != PickleVal::Dict) {
                        return fail("BUILD target is not a dict");
                    }
                    break;
                }
                case 'X': case 'T': case 'U': case 0x8C: case 0x8D: case 'B': case 'C': case 0x8E: {
                    const uint32_t w = (op == 0x8C || op == 'C' || op == 'U') ? 1u
                                     : (op == 0x8D || op == 0x8E) ? 8u : 4u;
                    if (!need(w)) return fail("Truncated string length");
                    const uint64_t len = (w == 1u) ? p_[at_]
                                       : (w == 4u) ? rd_u32(p_ + at_) : rd_u64(p_ + at_);
                    at_ += w;
                    st = push_str(len, (op == 'B' || op == 'C' || op == 0x8E) ? PickleVal::Bytes : PickleVal::Str);
                    break;
                }
                case 'J':
                    if (!need(4)) return fail("Truncated BININT");
                    st = push_int(static_cast<int32_t>(rd_u32(p_ + at_)));
                    at_ += 4;
                    break;
                case 'K':
                    if (!need(1)) return fail("Truncated BININT1");
                    st = push_int(p_[at_++]);
                    break;
                case 'M':
                    if (!need(2)) return fail("Truncated BININT2");
                    st = push_int(rd_u16(p_ + at_));
                    at_ += 2;
                    break;
                case 0x8A: { // LONG1
                    if (!need(1)) return fail("Truncated LONG1");
                    const uint64_t k = p_[at_++];
                    if (k > 8 || !need(k)) return fail("Invalid LONG1 width");
                    uint64_t v = 0;
                    for (uint64_t j = 0; j < k; ++j) v |= static_cast<uint64_t>(p_[at_ + j]) << (8u * j);
                    if (k > 0 && k < 8 && (p_[at_ + k - 1] & 0x80u)) v |= ~0ULL << (8u * k);
                    at_ += k;
                    st = push_int(static_cast<int64_t>(v));
                    break;
                }
                case 'G': { // BINFLOAT big-endian
                    if (!need(8)) return fail("Truncated BINFLOAT");
                    uint64_t bits = 0;
                    for (int j = 0; j < 8; ++j) bits = (bits << 8) | p_[at_ + j];
                    at_ += 8;
                    PickleVal fv;
                    fv.kind = PickleVal::Float;
                    std::memcpy(&fv.f, &bits, 8);
                    st = push(add(std::move(fv)));
                    break;
                }
                case 0x88: case 0x89: { // NEWTRUE / NEWFALSE
                    PickleVal bv;
                    bv.kind = PickleVal::Bool;
                    bv.i = (op == 0x88) ? 1 : 0;
                    st = push(add(std::move(bv)));
                    break;
                }
                case 'N':
                    st = push(add(PickleVal{}));
                    break;
                case 'Q':
                    st = handle_persistent_id();
                    break;
                case 'R':
                    st = handle_reduce();
                    break;
                case '.': { // STOP
                    std::size_t r = 0;
                    if (!pop(r)) return fail("STOP with empty stack");
                    root_out = r;
                    return Status::ok();
                }
                default: {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "Unsupported pickle opcode 0x%02X", op);
                    return fail(buf);
                }
            }
            if (!st) return st;
        }
        return fail("Missing STOP opcode");
    }

    const PickleVal& at(std::size_t i) const noexcept { return pool_[i]; }
    std::size_t pool_size() const noexcept { return pool_.size(); }

private:
    static constexpr std::size_t kMaxPool = 1u << 23;
    static constexpr std::size_t kMaxStack = 1u << 20;
    static constexpr uint64_t kMaxStr = 1ULL << 20;
    static constexpr std::size_t kMaxItems = 1u << 20;

    Status fail(const std::string& msg) const {
        return Status::invalid_argument("PyTorch pickle error at byte " + std::to_string(at_) + ": " + msg);
    }
    bool need(uint64_t k) const noexcept { return n_ - at_ >= k; }
    bool account_items(std::size_t c) noexcept {
        if (c > kMaxItems || item_count_ > kMaxItems - c) return false;
        item_count_ += c;
        return true;
    }
    std::size_t add(PickleVal v) {
        pool_.push_back(std::move(v));
        return pool_.size() - 1;
    }
    bool pop(std::size_t& out) noexcept {
        if (stack_.size() <= (marks_.empty() ? 0u : marks_.back())) return false;
        out = stack_.back();
        stack_.pop_back();
        return true;
    }
    bool pop_mark(std::vector<std::size_t>& out) {
        if (marks_.empty()) return false;
        const std::size_t m = marks_.back();
        marks_.pop_back();
        out.assign(stack_.begin() + static_cast<std::ptrdiff_t>(m), stack_.end());
        stack_.resize(m);
        return true;
    }
    Status push(std::size_t idx) {
        if (stack_.size() >= kMaxStack || pool_.size() >= kMaxPool) {
            return fail("Pickle memory/stack bound exceeded");
        }
        stack_.push_back(idx);
        return Status::ok();
    }
    Status push_str(uint64_t len, PickleVal::Kind k) {
        if (len > kMaxStr || !need(len)) return fail("String exceeds bounds");
        PickleVal v;
        v.kind = k;
        v.s.assign(reinterpret_cast<const char*>(p_ + at_), static_cast<std::size_t>(len));
        at_ += len;
        return push(add(std::move(v)));
    }
    Status push_int(int64_t x) {
        PickleVal v;
        v.kind = PickleVal::Int;
        v.i = x;
        return push(add(std::move(v)));
    }
    Status push_global(const std::string& mod, const std::string& name) {
        const std::string g = mod + "." + name;
        if (!allowed_global(g)) {
            return fail("Disallowed pickle global '" + g + "' (weights-only mode)");
        }
        PickleVal v;
        v.kind = PickleVal::Global;
        v.s = g;
        return push(add(std::move(v)));
    }
    Status handle_persistent_id() {
        std::size_t pid = 0;
        if (!pop(pid)) return fail("BINPERSID underflow");
        const PickleVal& t = pool_[pid];
        if (t.kind != PickleVal::Tuple || t.items.size() != 5 ||
            pool_[t.items[0]].kind != PickleVal::Str || pool_[t.items[0]].s != "storage" ||
            pool_[t.items[1]].kind != PickleVal::Global ||
            pool_[t.items[2]].kind != PickleVal::Str ||
            pool_[t.items[4]].kind != PickleVal::Int) {
            return fail("Malformed storage persistent id");
        }
        PickleVal s;
        s.kind = PickleVal::Storage;
        s.storage_cls = pool_[t.items[1]].s;
        s.storage_type = classify_storage(s.storage_cls);
        s.s = pool_[t.items[2]].s;
        s.i = pool_[t.items[4]].i;
        if (s.storage_type == PtStorageType::Invalid || s.i < 0) {
            return fail("Unsupported or negative storage: " + s.storage_cls);
        }
        return push(add(std::move(s)));
    }
    Status handle_reduce() {
        std::size_t args_idx = 0, fn_idx = 0;
        if (!pop(args_idx) || !pop(fn_idx)) return fail("REDUCE underflow");
        if (pool_[fn_idx].kind != PickleVal::Global || pool_[args_idx].kind != PickleVal::Tuple) {
            return fail("Invalid REDUCE operands");
        }
        const std::string g = pool_[fn_idx].s;
        const std::vector<std::size_t> a = pool_[args_idx].items;
        if (g == "collections.OrderedDict") {
            PickleVal d;
            d.kind = PickleVal::Dict;
            return push(add(std::move(d)));
        }
        if (g == "torch._utils._rebuild_tensor_v3" || g == "torch._utils._rebuild_tensor_v2" || g == "torch._utils._rebuild_tensor") {
            if (a.size() < 4 || pool_[a[0]].kind != PickleVal::Storage ||
                pool_[a[1]].kind != PickleVal::Int ||
                pool_[a[2]].kind != PickleVal::Tuple ||
                pool_[a[3]].kind != PickleVal::Tuple) {
                return fail("Invalid _rebuild_tensor arguments");
            }
            PickleVal t;
            t.kind = PickleVal::Tensor;
            t.storage_idx = a[0];
            t.tensor_offset = pool_[a[1]].i;
            for (std::size_t di : pool_[a[2]].items) {
                if (pool_[di].kind != PickleVal::Int || pool_[di].i < 0) return fail("Invalid tensor shape");
                t.shape.push_back(pool_[di].i);
            }
            for (std::size_t si : pool_[a[3]].items) {
                if (pool_[si].kind != PickleVal::Int) return fail("Invalid tensor stride");
                t.stride.push_back(pool_[si].i);
            }
            if (t.shape.size() != t.stride.size() || t.shape.size() > 8) {
                return fail("Tensor shape/stride rank mismatch");
            }
            return push(add(std::move(t)));
        }
        if (g == "torch._utils._rebuild_parameter") {
            if (a.empty() || pool_[a[0]].kind != PickleVal::Tensor) {
                return fail("Invalid _rebuild_parameter operand");
            }
            return push(a[0]);
        }
        return fail("Unsupported REDUCE target: " + g);
    }

    const uint8_t* p_ = nullptr;
    uint64_t n_ = 0;
    uint64_t at_ = 0;
    std::size_t item_count_ = 0;
    std::vector<PickleVal> pool_;
    std::vector<std::size_t> stack_;
    std::vector<std::size_t> marks_;
    std::unordered_map<uint32_t, std::size_t> memo_;
};

Status walk_state_dict(const SafePickleVM& vm, std::size_t idx, const std::string& prefix,
                       int depth, std::vector<uint8_t>& seen,
                       std::vector<std::pair<std::string, std::size_t>>& out) {
    if (depth > 64) {
        return Status::invalid_argument("PyTorch state dict nesting exceeds 64 levels");
    }
    if (seen[idx]) {
        return Status::invalid_argument("Cycle or shared dict in PyTorch state dict");
    }
    seen[idx] = 1;
    const PickleVal& d = vm.at(idx);
    for (std::size_t j = 0; j + 1 < d.items.size(); j += 2) {
        const PickleVal& k = vm.at(d.items[j]);
        if (k.kind != PickleVal::Str) continue;
        const PickleVal& v = vm.at(d.items[j + 1]);
        if (v.kind == PickleVal::Tensor) {
            out.emplace_back(prefix + k.s, d.items[j + 1]);
        } else if (v.kind == PickleVal::Dict) {
            Status st = walk_state_dict(vm, d.items[j + 1], prefix + k.s + ".", depth + 1, seen, out);
            if (!st) return st;
        }
    }
    return Status::ok();
}

Status parse_pytorch_shard(const MmapFile& mm, ModelArchive& archive) {
    std::unordered_map<std::string, ZipEntry> entries;
    Status st = parse_zip_entries(mm.data(), mm.size(), entries);
    if (!st) return st;

    std::string dir_prefix;
    int n_pkl = 0;
    for (const auto& [name, _] : entries) {
        const std::size_t sl = name.find('/');
        if (sl != std::string::npos && name.compare(sl, std::string::npos, "/data.pkl") == 0) {
            dir_prefix = name.substr(0, sl + 1);
            ++n_pkl;
        } else if (name == "data.pkl") {
            dir_prefix.clear();
            ++n_pkl;
        }
    }
    if (n_pkl != 1) {
        return Status::invalid_argument("Expected exactly one data.pkl in PyTorch ZIP: " + mm.path());
    }
    if (auto it = entries.find(dir_prefix + "byteorder"); it != entries.end()) {
        const std::string bo(reinterpret_cast<const char*>(it->second.data),
                             static_cast<std::size_t>(it->second.bytes));
        if (bo != "little") {
            return Status::unimplemented("Big-endian PyTorch checkpoint unsupported: " + mm.path());
        }
    }

    const ZipEntry& pkl = entries.at(dir_prefix + "data.pkl");
    SafePickleVM vm(pkl.data, pkl.bytes);
    std::size_t root = 0;
    st = vm.run(root);
    if (!st) return st;

    std::vector<std::pair<std::string, std::size_t>> found;
    if (vm.at(root).kind == PickleVal::Tensor) {
        std::string nm = dir_prefix.empty() ? "tensor" : dir_prefix.substr(0, dir_prefix.size() - 1);
        found.emplace_back(std::move(nm), root);
    } else if (vm.at(root).kind == PickleVal::Dict) {
        // Unwrap common training wrapper keys ("state_dict" or "model") if top-level has no tensors.
        std::size_t walk_root = root;
        const PickleVal& rd = vm.at(root);
        bool has_direct_tensor = false;
        std::size_t wrapper_dict = std::numeric_limits<std::size_t>::max();
        for (std::size_t j = 0; j + 1 < rd.items.size(); j += 2) {
            const PickleVal& kv = vm.at(rd.items[j]);
            const PickleVal& vv = vm.at(rd.items[j + 1]);
            if (vv.kind == PickleVal::Tensor) has_direct_tensor = true;
            if (kv.kind == PickleVal::Str && vv.kind == PickleVal::Dict &&
                (kv.s == "state_dict" || kv.s == "model" || kv.s == "model_state_dict")) {
                wrapper_dict = rd.items[j + 1];
            }
        }
        if (!has_direct_tensor && wrapper_dict != std::numeric_limits<std::size_t>::max()) {
            walk_root = wrapper_dict;
        }
        std::vector<uint8_t> seen(vm.pool_size(), 0);
        st = walk_state_dict(vm, walk_root, "", 0, seen, found);
        if (!st) return st;
    } else {
        return Status::invalid_argument("PyTorch pickle root is neither a state dict nor a tensor");
    }

    auto push_owned = [&](const std::string& out_name, DType dt,
                          std::vector<int64_t> shape, std::vector<uint8_t>&& buf) {
        archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
        WeightTensor wt;
        wt.name = out_name;
        wt.dtype = dt;
        wt.shape = std::move(shape);
        wt.data = archive.owned_buffers.back()->data();
        wt.nbytes = archive.owned_buffers.back()->size();
        archive.tensors[out_name] = std::move(wt);
    };

    for (const auto& [name, ti] : found) {
        const PickleVal& t = vm.at(ti);
        const PickleVal& s = vm.at(t.storage_idx);
        auto it = entries.find(dir_prefix + "data/" + s.s);
        if (it == entries.end()) {
            return Status::invalid_argument("PyTorch tensor '" + name + "' references missing storage '" + s.s + "'");
        }
        const int64_t esz = static_cast<int64_t>(storage_elem_bytes(s.storage_type));
        int64_t numel = 1;
        bool contig = true;
        bool wraps = false;
        for (std::size_t d = t.shape.size(); d-- > 0;) {
            if (t.shape[d] != 1 && t.stride[d] != numel) contig = false;
            wraps |= __builtin_mul_overflow(numel, t.shape[d], &numel);
        }
        int64_t end_bytes = 0;
        if (!wraps && t.tensor_offset >= 0) {
            wraps = __builtin_add_overflow(t.tensor_offset, numel, &end_bytes) ||
                    __builtin_mul_overflow(end_bytes, esz, &end_bytes);
        }
        if (wraps || t.tensor_offset < 0 || numel > s.i - t.tensor_offset ||
            static_cast<uint64_t>(end_bytes) > it->second.bytes) {
            return Status::invalid_argument("PyTorch tensor '" + name + "' out of storage bounds");
        }
        if (!contig) {
            return Status::unimplemented("Non-contiguous PyTorch tensor unsupported: " + name);
        }
        if (numel == 0) continue;

        const uint8_t* src = it->second.data + static_cast<std::size_t>(t.tensor_offset) * static_cast<std::size_t>(esz);
        const std::size_t nbytes = static_cast<std::size_t>(numel) * static_cast<std::size_t>(esz);

        DType native_dt = DType::F32;
        bool is_native = false;
        switch (s.storage_type) {
            case PtStorageType::F32:  native_dt = DType::F32;  is_native = true; break;
            case PtStorageType::F16:  native_dt = DType::F16;  is_native = true; break;
            case PtStorageType::BF16: native_dt = DType::BF16; is_native = true; break;
            case PtStorageType::I8:       native_dt = DType::I8;       is_native = true; break;
            case PtStorageType::I32:      native_dt = DType::I32;      is_native = true; break;
            case PtStorageType::FP8_E4M3: native_dt = DType::FP8_E4M3; is_native = true; break;
            default: break;
        }

        if (is_native) {
            if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) {
                WeightTensor wt;
                wt.name = name;
                wt.dtype = native_dt;
                wt.shape = t.shape;
                wt.data = src;
                wt.nbytes = nbytes;
                archive.tensors[name] = std::move(wt);
            } else {
                std::vector<uint8_t> buf(src, src + nbytes);
                push_owned(name, native_dt, t.shape, std::move(buf));
            }
        } else if (s.storage_type == PtStorageType::FP8_E5M2) {
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(numel) * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (int64_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(fp8_e5m2_to_f32(src[i]));
            push_owned(name, DType::F16, t.shape, std::move(f16_buf));
        } else {
            // Convert U8 / I16 / I64 / F64 / Bool -> F32
            std::vector<uint8_t> f32_buf(static_cast<std::size_t>(numel) * sizeof(float));
            auto* dst = reinterpret_cast<float*>(f32_buf.data());
            for (int64_t i = 0; i < numel; ++i) {
                if (s.storage_type == PtStorageType::U8 || s.storage_type == PtStorageType::Bool) {
                    dst[i] = static_cast<float>(src[i]);
                } else if (s.storage_type == PtStorageType::I16) {
                    int16_t v = 0;
                    std::memcpy(&v, src + i * 2, 2);
                    dst[i] = static_cast<float>(v);
                } else if (s.storage_type == PtStorageType::I64) {
                    int64_t v = 0;
                    std::memcpy(&v, src + i * 8, 8);
                    dst[i] = static_cast<float>(v);
                } else if (s.storage_type == PtStorageType::F64) {
                    double v = 0.0;
                    std::memcpy(&v, src + i * 8, 8);
                    dst[i] = static_cast<float>(v);
                }
            }
            push_owned(name, DType::F32, t.shape, std::move(f32_buf));
        }
    }
    return Status::ok();
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_pytorch(const std::string& path) {
    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::PyTorch;
    archive->source_path = path;

    fs::path p(path);
    std::vector<fs::path> shard_paths;
    fs::path dir;

    auto load_index_json = [&](const fs::path& idx_path, const fs::path& base_dir) -> Status {
        auto txt = read_text_file(idx_path);
        if (!txt) return txt.status();
        auto j = parse_json(*txt);
        if (!j) return j.status();
        std::set<std::string> unique_files;
        if (const auto* wm = j->find("weight_map"); wm && wm->is_object()) {
            for (const auto& [_, fn] : wm->as_object()) {
                unique_files.insert(fn.as_string());
            }
        }
        for (const auto& fn : unique_files) shard_paths.push_back(base_dir / fn);
        return Status::ok();
    };

    if (fs::is_directory(p)) {
        dir = p;
        fs::path idx_path = dir / "pytorch_model.bin.index.json";
        if (fs::exists(idx_path)) {
            Status ist = load_index_json(idx_path, dir);
            if (!ist) return ist;
        } else if (fs::exists(dir / "pytorch_model.bin")) {
            shard_paths.push_back(dir / "pytorch_model.bin");
        } else {
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (!entry.is_regular_file()) continue;
                const auto ext = entry.path().extension().string();
                if (ext == ".pt" || ext == ".pth" || ext == ".bin") {
                    shard_paths.push_back(entry.path());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
    } else {
        dir = p.parent_path();
        const std::string fn = p.filename().string();
        if (fn.ends_with(".index.json")) {
            Status ist = load_index_json(p, dir);
            if (!ist) return ist;
        } else {
            // Auto-discover sibling shards for *-00001-of-0000N.{bin,pt,pth}.
            const std::string ext = p.extension().string();
            const std::size_t of_pos = fn.rfind("-of-");
            bool discovered = false;
            if (of_pos != std::string::npos && of_pos >= 6 &&
                (ext == ".bin" || ext == ".pt" || ext == ".pth")) {
                const std::string prefix = fn.substr(0, of_pos - 5);
                const std::string total_str = fn.substr(of_pos + 4, fn.size() - (of_pos + 4) - ext.size());
                int total = 0;
                try { total = std::stoi(total_str); } catch (...) { total = 0; }
                if (total > 1 && total <= 512) {
                    std::vector<fs::path> cands;
                    bool all_exist = true;
                    for (int i = 1; i <= total; ++i) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "%05d-of-%05d%s", i, total, ext.c_str());
                        fs::path sp = dir / (prefix + buf);
                        if (!fs::exists(sp)) { all_exist = false; break; }
                        cands.push_back(std::move(sp));
                    }
                    if (all_exist && !cands.empty()) {
                        shard_paths = std::move(cands);
                        discovered = true;
                    }
                }
            }
            if (!discovered) shard_paths.push_back(p);
        }
    }

    if (shard_paths.empty()) {
        return Status::not_found("No PyTorch checkpoint files found at: " + path);
    }

    for (const auto& sp : shard_paths) {
        auto mm_or = MmapFile::open(sp.string());
        if (!mm_or) return mm_or.status();
        archive->mapped_files.push_back(std::move(*mm_or));
        Status st = parse_pytorch_shard(archive->mapped_files.back(), *archive);
        if (!st) return st;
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
        archive->config.name = p.stem().string();
    }

    SI_LOG_INFO("Loaded PyTorch '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->config.vocab_size, archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
