#include "cuda_device.h"
#include "cuda_attn_sm120_common.cuh"

#include <cuda.h>
#include <dlfcn.h>
#include <cstdio>
#include <mutex>

#if defined(SI_HAS_SM120_E0M3_CUBIN)
#include "sm120a_e0m3_cubin.h"
#endif
#if defined(SI_HAS_SM121_E0M3_CUBIN)
#include "sm121a_e0m3_cubin.h"
#endif

namespace si::cuda {

namespace {

template <uint32_t HD_V, uint32_t DT_V, bool HQ>
constexpr std::size_t sm120_fp4_dyn_smem() {
    return si::gpu::sm120_fa2_dyn_smem<HD_V, DT_V, HQ, 0>();
}

struct CuDriverApi {
    using FnModuleLoadData  = CUresult (*)(CUmodule*, const void*);
    using FnModuleGetFunc   = CUresult (*)(CUfunction*, CUmodule, const char*);
    using FnFuncSetAttr     = CUresult (*)(CUfunction, CUfunction_attribute, int);
    using FnLaunchKernel    = CUresult (*)(CUfunction,
                                           unsigned int, unsigned int, unsigned int,
                                           unsigned int, unsigned int, unsigned int,
                                           unsigned int, CUstream, void**, void**);
    FnModuleLoadData  module_load_data = nullptr;
    FnModuleGetFunc   module_get_func  = nullptr;
    FnFuncSetAttr     func_set_attr    = nullptr;
    FnLaunchKernel    launch_kernel    = nullptr;
    bool ready = false;

    static const CuDriverApi& get() {
        static CuDriverApi api = []() {
            CuDriverApi a;
            void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) return a;
            a.module_load_data = reinterpret_cast<FnModuleLoadData>(::dlsym(lib, "cuModuleLoadData"));
            a.module_get_func  = reinterpret_cast<FnModuleGetFunc>(::dlsym(lib, "cuModuleGetFunction"));
            a.func_set_attr    = reinterpret_cast<FnFuncSetAttr>(::dlsym(lib, "cuFuncSetAttribute"));
            a.launch_kernel    = reinterpret_cast<FnLaunchKernel>(::dlsym(lib, "cuLaunchKernel"));
            a.ready = (a.module_load_data && a.module_get_func && a.func_set_attr && a.launch_kernel);
            return a;
        }();
        return api;
    }
};

struct Sm120E0m3DeviceState {
    bool attempted = false;
    bool loaded    = false;
    CUmodule mod   = nullptr;
    // [hd_idx 0..3][dt_idx 0..1 (9,10)][m_idx 0..1 (1,2)][sk 0..1]
    CUfunction pre_fn[4][2][2][2]       = {};
    std::size_t pre_smem[4][2][2]       = {};
    // [hd_idx 0..3][dt_idx 0..1 (9,10)][m_idx 0..1 (1,2)][sk 0..1][r1 0..1]
    CUfunction dec_fn[4][2][2][2][2]    = {};
    std::size_t dec_smem[4][2][2][2]    = {};
    uint32_t dec_threads[4][2]          = {};
};

constexpr int kMaxE0m3Devs = 16;
std::mutex g_e0m3_mu;
Sm120E0m3DeviceState g_e0m3_dev[kMaxE0m3Devs];

inline int hd_to_idx(uint32_t hd) noexcept {
    if (hd == 64u)  return 0;
    if (hd == 128u) return 1;
    if (hd == 256u) return 2;
    if (hd == 512u) return 3;
    return -1;
}

template <uint32_t HD_V, uint32_t DT_V, int M_V>
bool init_e0m3_group(const CuDriverApi& api, Sm120E0m3DeviceState& st, int hi, int di, int mi) {
    constexpr std::size_t kPreSmem = si::gpu::sm120_fa2_dyn_smem<HD_V, DT_V, true, M_V>();
    st.pre_smem[hi][di][mi] = kPreSmem;
    for (int sk = 0; sk < 2; ++sk) {
        char name[64];
        std::snprintf(name, sizeof(name), "si_e0m3_pre_%u_%u_m%d_sk%d", HD_V, DT_V, M_V, sk);
        CUfunction fn = nullptr;
        if (api.module_get_func(&fn, st.mod, name) != CUDA_SUCCESS || !fn) return false;
        if constexpr (kPreSmem > 24576u) {
            (void)api.func_set_attr(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                    CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
            if (api.func_set_attr(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  static_cast<int>(kPreSmem)) != CUDA_SUCCESS) {
                return false;
            }
        }
        st.pre_fn[hi][di][mi][sk] = fn;
    }

    st.dec_threads[hi][di] = si::gpu::sm120_dec_warps<HD_V, DT_V>() * 32u;
    constexpr std::size_t kDecSmem0 = si::gpu::sm120_dec_dyn_smem<HD_V, DT_V, false, M_V>();
    constexpr std::size_t kDecSmem1 = si::gpu::sm120_dec_dyn_smem<HD_V, DT_V, true,  M_V>();
    st.dec_smem[hi][di][mi][0] = kDecSmem0;
    st.dec_smem[hi][di][mi][1] = kDecSmem1;
    for (int sk = 0; sk < 2; ++sk) {
        for (int r1 = 0; r1 < 2; ++r1) {
            const std::size_t smem = (r1 == 0) ? kDecSmem0 : kDecSmem1;
            char name[64];
            std::snprintf(name, sizeof(name), "si_e0m3_dec_%u_%u_m%d_sk%d_r%d", HD_V, DT_V, M_V, sk, r1);
            CUfunction fn = nullptr;
            if (api.module_get_func(&fn, st.mod, name) != CUDA_SUCCESS || !fn) return false;
            if (smem > 24576u) {
                (void)api.func_set_attr(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                        CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
                if (api.func_set_attr(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      static_cast<int>(smem)) != CUDA_SUCCESS) {
                    return false;
                }
            }
            st.dec_fn[hi][di][mi][sk][r1] = fn;
        }
    }
    return true;
}

template <uint32_t HD_V>
bool init_e0m3_hd(const CuDriverApi& api, Sm120E0m3DeviceState& st, int hi) {
    return init_e0m3_group<HD_V, 9u,  1>(api, st, hi, 0, 0) &&
           init_e0m3_group<HD_V, 9u,  2>(api, st, hi, 0, 1) &&
           init_e0m3_group<HD_V, 10u, 1>(api, st, hi, 1, 0) &&
           init_e0m3_group<HD_V, 10u, 2>(api, st, hi, 1, 1);
}

const uint8_t* select_e0m3_cubin(int cc_major, int cc_minor) noexcept {
#if defined(SI_HAS_SM120_E0M3_CUBIN)
    if (cc_major == 12 && cc_minor == 0) return kSm120aE0m3Cubin;
#endif
#if defined(SI_HAS_SM121_E0M3_CUBIN)
    if (cc_major == 12 && cc_minor == 1) return kSm121aE0m3Cubin;
#endif
    (void)cc_major; (void)cc_minor;
    return nullptr;
}

} // namespace

bool prewarm_sm120_e0m3(int dev_id, int cc_major, int cc_minor) {
    if (dev_id < 0 || dev_id >= kMaxE0m3Devs) return false;
    const uint8_t* cubin = select_e0m3_cubin(cc_major, cc_minor);
    if (!cubin) return false;

    std::lock_guard<std::mutex> lk(g_e0m3_mu);
    auto& st = g_e0m3_dev[dev_id];
    if (st.attempted) return st.loaded;
    st.attempted = true;

    const auto& api = CuDriverApi::get();
    if (!api.ready) return false;

    (void)cudaSetDevice(dev_id);
    (void)cudaFree(nullptr);

    CUmodule mod = nullptr;
    if (api.module_load_data(&mod, cubin) != CUDA_SUCCESS || !mod) {
        return false;
    }
    st.mod = mod;

    if (!init_e0m3_hd<64u> (api, st, 0) ||
        !init_e0m3_hd<128u>(api, st, 1) ||
        !init_e0m3_hd<256u>(api, st, 2) ||
        !init_e0m3_hd<512u>(api, st, 3)) {
        return false;
    }
    st.loaded = true;
    return true;
}

bool has_sm120_e0m3_runtime(int dev_id, int cc_major, int cc_minor) {
    if (dev_id < 0 || dev_id >= kMaxE0m3Devs) return false;
    if (g_e0m3_dev[dev_id].loaded) return true;
    if (g_e0m3_dev[dev_id].attempted) return false;
    return prewarm_sm120_e0m3(dev_id, cc_major, cc_minor);
}

bool launch_fa2_sm120_e0m3(
    int dev_id, cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt, uint32_t g_pack,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr) {
    if (dev_id < 0 || dev_id >= kMaxE0m3Devs || !g_e0m3_dev[dev_id].loaded) return false;
    const int hi = hd_to_idx(head_dim);
    if (hi < 0 || kv_dt < 11u || kv_dt > 14u) return false;
    const int di = (kv_dt == 12u || kv_dt == 14u) ? 1 : 0; // 0=Q8 K (9), 1=F16 K (10)
    const int mi = (kv_dt == 13u || kv_dt == 14u) ? 1 : 0; // 0=2P (m1),  1=J2P (m2)
    const int sk = split_k ? 1 : 0;
    const auto& st = g_e0m3_dev[dev_id];
    CUfunction fn = st.pre_fn[hi][di][mi][sk];
    if (!fn) return false;
    const auto smem = static_cast<unsigned int>(st.pre_smem[hi][di][mi]);

    void* params[18] = {
        &q, &k, &v, &out,
        &seq_q, &seq_kv, &n_heads, &n_kv_heads, &pos_offset,
        &scale, &causal, &sliding_window, &logit_softcap, &g_pack,
        &num_splits, &partial_o, &partial_ml, &pos_ptr
    };
    const CUresult cr = CuDriverApi::get().launch_kernel(
        fn, grd.x, grd.y, grd.z, 256u, 1u, 1u, smem,
        reinterpret_cast<CUstream>(stream), params, nullptr);
    return (cr == CUDA_SUCCESS);
}

bool launch_decode_sm120_e0m3(
    int dev_id, cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr) {
    if (dev_id < 0 || dev_id >= kMaxE0m3Devs || !g_e0m3_dev[dev_id].loaded) return false;
    const int hi = hd_to_idx(head_dim);
    if (hi < 0 || kv_dt < 11u || kv_dt > 14u) return false;
    const int di = (kv_dt == 12u || kv_dt == 14u) ? 1 : 0;
    const int mi = (kv_dt == 13u || kv_dt == 14u) ? 1 : 0;
    const uint32_t gqa = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
    const int r1 = ((gqa > 8u) || (seq_q > 1u)) ? 1 : 0;
    const int sk = split_k ? 1 : 0;
    const auto& st = g_e0m3_dev[dev_id];
    CUfunction fn = st.dec_fn[hi][di][mi][sk][r1];
    if (!fn) return false;
    const auto smem    = static_cast<unsigned int>(st.dec_smem[hi][di][mi][r1]);
    const auto threads = static_cast<unsigned int>(st.dec_threads[hi][di]);

    void* params[17] = {
        &q, &k, &v, &out,
        &seq_q, &seq_kv, &n_heads, &n_kv_heads, &pos_offset,
        &scale, &causal, &sliding_window, &logit_softcap,
        &num_splits, &partial_o, &partial_ml, &pos_ptr
    };
    const CUresult cr = CuDriverApi::get().launch_kernel(
        fn, grd.x, grd.y, grd.z, threads, 1u, 1u, smem,
        reinterpret_cast<CUstream>(stream), params, nullptr);
    return (cr == CUDA_SUCCESS);
}

void launch_fa2_sm120_fp4(
    cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt, uint32_t g_pack,
    bool split_k, bool hi_prec_q, int p_levels,
    uint32_t num_splits, float* partial_o, float* partial_ml, const uint32_t* pos_ptr) {

    auto launch_one = [&]<uint32_t HD_V, uint32_t DT_V, bool SK, bool HQ, int PL>() {
        constexpr std::size_t kDynSmem = sm120_fp4_dyn_smem<HD_V, DT_V, HQ>();
        static bool s_attr_set = false;
        if (!s_attr_set) {
            if constexpr (kDynSmem > 24576u) {
                cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_sm120_fp4<HD_V, DT_V, SK, HQ, PL>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_sm120_fp4<HD_V, DT_V, SK, HQ, PL>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kDynSmem));
            }
            s_attr_set = true;
        }
        si::gpu::k_attention_prefill_fa2_sm120_fp4<HD_V, DT_V, SK, HQ, PL><<<grd, 256u, kDynSmem, stream>>>(
            q, k, v, out, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset, scale, causal,
            sliding_window, logit_softcap, g_pack, num_splits, partial_o, partial_ml, pos_ptr);
    };

    auto disp_dp = [&]<uint32_t HD_V, uint32_t DT_V, bool SK, bool HQ>() {
        if      (p_levels >= 4) launch_one.template operator()<HD_V, DT_V, SK, HQ, 4>();
        else if (p_levels == 3) launch_one.template operator()<HD_V, DT_V, SK, HQ, 3>();
        else                    launch_one.template operator()<HD_V, DT_V, SK, HQ, 2>();
    };

    auto disp_hq = [&]<uint32_t HD_V, uint32_t DT_V, bool SK>() {
        if (hi_prec_q) disp_dp.template operator()<HD_V, DT_V, SK, true>();
        else           disp_dp.template operator()<HD_V, DT_V, SK, false>();
    };

    auto disp_sk = [&]<uint32_t HD_V, uint32_t DT_V>() {
        if constexpr (HD_V == 512u && DT_V != 10u) {
            disp_hq.template operator()<HD_V, DT_V, false>();
        } else {
            if (split_k) disp_hq.template operator()<HD_V, DT_V, true>();
            else         disp_hq.template operator()<HD_V, DT_V, false>();
        }
    };

    auto disp_dt = [&]<uint32_t HD_V>() {
        if      (kv_dt == 10u) disp_sk.template operator()<HD_V, 10u>();
        else if (kv_dt == 9u)  disp_sk.template operator()<HD_V, 9u>();
        else                   disp_sk.template operator()<HD_V, 5u>();
    };

    if      (head_dim == 512u) disp_dt.template operator()<512u>();
    else if (head_dim == 256u) disp_dt.template operator()<256u>();
    else if (head_dim == 128u) disp_dt.template operator()<128u>();
    else                       disp_dt.template operator()<64u>();
}


void launch_decode_sm120_fp4(
    cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr) {

    const uint32_t gqa = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
    const bool need_r1 = (gqa > 8u) || (seq_q > 1u);

    auto launch_one = [&]<uint32_t HD_V, uint32_t DT_V, bool SK, bool R1>() {
        constexpr std::size_t kDynSmem = si::gpu::sm120_dec_dyn_smem<HD_V, DT_V, R1>();
        constexpr uint32_t kThreads = si::gpu::sm120_dec_warps<HD_V, DT_V>() * 32u;
        static bool s_attr_set = false;
        if (!s_attr_set) {
            if constexpr (kDynSmem > 24576u) {
                cudaFuncSetAttribute(si::gpu::k_attention_decode_sm120_fp4<HD_V, DT_V, SK, R1>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(si::gpu::k_attention_decode_sm120_fp4<HD_V, DT_V, SK, R1>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kDynSmem));
            }
            s_attr_set = true;
        }
        si::gpu::k_attention_decode_sm120_fp4<HD_V, DT_V, SK, R1><<<grd, kThreads, kDynSmem, stream>>>(
            q, k, v, out, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset, scale, causal,
            sliding_window, logit_softcap, num_splits, partial_o, partial_ml, pos_ptr);
    };

    auto disp_r1 = [&]<uint32_t HD_V, uint32_t DT_V, bool SK>() {
        if (need_r1) launch_one.template operator()<HD_V, DT_V, SK, true>();
        else         launch_one.template operator()<HD_V, DT_V, SK, false>();
    };

    auto disp_sk = [&]<uint32_t HD_V, uint32_t DT_V>() {
        if (split_k) disp_r1.template operator()<HD_V, DT_V, true>();
        else         disp_r1.template operator()<HD_V, DT_V, false>();
    };

    auto disp_dt = [&]<uint32_t HD_V>() {
        if      (kv_dt == 10u) disp_sk.template operator()<HD_V, 10u>();
        else if (kv_dt == 9u)  disp_sk.template operator()<HD_V, 9u>();
        else                   disp_sk.template operator()<HD_V, 5u>();
    };

    if      (head_dim == 512u) disp_dt.template operator()<512u>();
    else if (head_dim == 256u) disp_dt.template operator()<256u>();
    else if (head_dim == 128u) disp_dt.template operator()<128u>();
    else                       disp_dt.template operator()<64u>();
}

} // namespace si::cuda
