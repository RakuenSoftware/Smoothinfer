#include "cuda_device.h"
#include "cuda_attn_sm120_common.cuh"

#include <cuda.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    using FnModuleUnload    = CUresult (*)(CUmodule);
    using FnModuleGetFunc   = CUresult (*)(CUfunction*, CUmodule, const char*);
    using FnFuncSetAttr     = CUresult (*)(CUfunction, CUfunction_attribute, int);
    using FnLaunchKernel    = CUresult (*)(CUfunction,
                                           unsigned int, unsigned int, unsigned int,
                                           unsigned int, unsigned int, unsigned int,
                                           unsigned int, CUstream, void**, void**);
    using FnLaunchKernelEx  = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
    FnModuleLoadData  module_load_data = nullptr;
    FnModuleUnload    module_unload    = nullptr;
    FnModuleGetFunc   module_get_func  = nullptr;
    FnFuncSetAttr     func_set_attr    = nullptr;
    FnLaunchKernel    launch_kernel    = nullptr;
    FnLaunchKernelEx  launch_kernel_ex = nullptr;
    bool ready = false;

    static const CuDriverApi& get() {
        static CuDriverApi api = []() {
            CuDriverApi a;
            void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) return a;
            a.module_load_data = reinterpret_cast<FnModuleLoadData>(::dlsym(lib, "cuModuleLoadData"));
            a.module_unload    = reinterpret_cast<FnModuleUnload>(::dlsym(lib, "cuModuleUnload"));
            a.module_get_func  = reinterpret_cast<FnModuleGetFunc>(::dlsym(lib, "cuModuleGetFunction"));
            a.func_set_attr    = reinterpret_cast<FnFuncSetAttr>(::dlsym(lib, "cuFuncSetAttribute"));
            a.launch_kernel    = reinterpret_cast<FnLaunchKernel>(::dlsym(lib, "cuLaunchKernel"));
            a.launch_kernel_ex = reinterpret_cast<FnLaunchKernelEx>(::dlsym(lib, "cuLaunchKernelEx"));
            a.ready = (a.module_load_data && a.module_get_func && a.func_set_attr && a.launch_kernel);
            return a;
        }();
        return api;
    }
};

inline bool e0m3_sass_disabled_by_env() noexcept {
    const char* v = std::getenv("SI_CUDA_DISABLE_E0M3_SASS");
    return v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T');
}

inline float host_ue4m3_to_f32(uint8_t b) noexcept {
    b &= 0x7Fu;
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    if (e == 15u && m == 7u) return 448.0f;
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}

// Hardware instruction-level verification of patched SM120/SM121 OMMA.SF (E2M1 x E0M3).
// Verifies all 16 E0M3 nibbles (0..15, including -0 and +/-7) and 4 varied UE4M3 block scales
// against exact CPU E2M1 x E0M3, and explicitly rejects unpatched E2M1 x E2M1 execution.
bool verify_sm120_e0m3_selftest(const CuDriverApi& api, CUmodule mod, int dev_id) {
    CUfunction fn = nullptr;
    if (api.module_get_func(&fn, mod, "si_e0m3_selftest") != CUDA_SUCCESS || !fn) {
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: missing si_e0m3_selftest symbol on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    static constexpr float kE0M3[16] = {
         0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
        -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f,
    };
    static constexpr uint8_t kSfA[4] = { 0x30u, 0x38u, 0x3Cu, 0x40u }; // 0.5, 1.0, 1.5, 2.0
    static constexpr uint8_t kSfB[4] = { 0x28u, 0x34u, 0x38u, 0x42u }; // 0.25, 0.75, 1.0, 2.5

    uint8_t matA[16][64], matB[64][8];
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t k = 0u; k < 64u; ++k) {
            matA[r][k] = static_cast<uint8_t>((r * 5u + k * 3u + 1u) & 0x0Fu);
        }
    }
    for (uint32_t k = 0u; k < 64u; ++k) {
        for (uint32_t n = 0u; n < 8u; ++n) {
            matB[k][n] = static_cast<uint8_t>((k * 7u + n * 5u + 3u) & 0x0Fu);
        }
    }

    uint32_t hA[32 * 4] = {}, hB[32 * 2] = {}, hSfa[32] = {}, hSfb[32] = {};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t grp = lane >> 2u;
        const uint32_t tig = lane & 3u;
        const uint32_t r0 = grp, r1 = grp + 8u;
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, b0 = 0u, b1 = 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t k0 = tig * 8u + j;
            const uint32_t k1 = 32u + tig * 8u + j;
            w0 |= static_cast<uint32_t>(matA[r0][k0]) << (j * 4u);
            w1 |= static_cast<uint32_t>(matA[r1][k0]) << (j * 4u);
            w2 |= static_cast<uint32_t>(matA[r0][k1]) << (j * 4u);
            w3 |= static_cast<uint32_t>(matA[r1][k1]) << (j * 4u);
            b0 |= static_cast<uint32_t>(matB[k0][grp]) << (j * 4u);
            b1 |= static_cast<uint32_t>(matB[k1][grp]) << (j * 4u);
        }
        hA[lane * 4u + 0u] = w0; hA[lane * 4u + 1u] = w1;
        hA[lane * 4u + 2u] = w2; hA[lane * 4u + 3u] = w3;
        hB[lane * 2u + 0u] = b0; hB[lane * 2u + 1u] = b1;
        const uint32_t r_sf = grp + ((tig & 1u) << 3u);
        uint32_t sa = 0u, sb = 0u;
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            sa |= static_cast<uint32_t>(kSfA[(kb + r_sf) & 3u]) << (kb * 8u);
            sb |= static_cast<uint32_t>(kSfB[(kb + grp)  & 3u]) << (kb * 8u);
        }
        hSfa[lane] = sa;
        hSfb[lane] = sb;
    }

    uint32_t *dA = nullptr, *dB = nullptr, *dSfa = nullptr, *dSfb = nullptr;
    float* dD = nullptr;
    auto cleanup = [&]() {
        if (dA)   cudaFree(dA);
        if (dB)   cudaFree(dB);
        if (dSfa) cudaFree(dSfa);
        if (dSfb) cudaFree(dSfb);
        if (dD)   cudaFree(dD);
    };
    if (cudaMalloc(&dA,   sizeof(hA))   != cudaSuccess ||
        cudaMalloc(&dB,   sizeof(hB))   != cudaSuccess ||
        cudaMalloc(&dSfa, sizeof(hSfa)) != cudaSuccess ||
        cudaMalloc(&dSfb, sizeof(hSfb)) != cudaSuccess ||
        cudaMalloc(&dD,   128u * sizeof(float)) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: cudaMalloc failed on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }
    if (cudaMemcpy(dA,   hA,   sizeof(hA),   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dB,   hB,   sizeof(hB),   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dSfa, hSfa, sizeof(hSfa), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dSfb, hSfb, sizeof(hSfb), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(dD,   0,    128u * sizeof(float))                 != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: cudaMemcpy failed on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }

    void* args[5] = { &dA, &dB, &dSfa, &dSfb, &dD };
    if (api.launch_kernel(fn, 1u, 1u, 1u, 32u, 1u, 1u, 0u, nullptr, args, nullptr) != CUDA_SUCCESS ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: kernel execution failed on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }

    float hD[128] = {};
    const bool cp_ok = (cudaMemcpy(hD, dD, sizeof(hD), cudaMemcpyDeviceToHost) == cudaSuccess);
    cleanup();
    if (!cp_ok) {
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: D2H copy failed on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }

    float max_err_e0m3 = 0.0f;
    float max_ref_e0m3 = 0.0f;
    float max_diff_e2m1 = 0.0f;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t grp = lane >> 2u;
        const uint32_t tig = lane & 3u;
        const uint32_t rows[4] = { grp, grp, grp + 8u, grp + 8u };
        const uint32_t cols[4] = { tig * 2u, tig * 2u + 1u, tig * 2u, tig * 2u + 1u };
        for (uint32_t idx = 0u; idx < 4u; ++idx) {
            const uint32_t r = rows[idx];
            const uint32_t n = cols[idx];
            double ref_e0m3 = 0.0, ref_e2m1 = 0.0;
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
                const double s = static_cast<double>(host_ue4m3_to_f32(kSfA[(kb + r) & 3u])) *
                                 static_cast<double>(host_ue4m3_to_f32(kSfB[(kb + n) & 3u]));
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint32_t k = kb * 16u + j;
                    const double a = static_cast<double>(kE2M1[matA[r][k]]);
                    ref_e0m3 += s * a * static_cast<double>(kE0M3[matB[k][n]]);
                    ref_e2m1 += s * a * static_cast<double>(kE2M1[matB[k][n]]);
                }
            }
            const float got = hD[lane * 4u + idx];
            if (!std::isfinite(got)) {
                std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test: non-finite output on cuda:%d (r=%u n=%u); falling back to non-SASS path\n", dev_id, r, n);
                return false;
            }
            max_err_e0m3  = std::fmax(max_err_e0m3,  std::fabs(got - static_cast<float>(ref_e0m3)));
            max_ref_e0m3  = std::fmax(max_ref_e0m3,  std::fabs(static_cast<float>(ref_e0m3)));
            max_diff_e2m1 = std::fmax(max_diff_e2m1, std::fabs(got - static_cast<float>(ref_e2m1)));
        }
    }
    const float rel_err = (max_ref_e0m3 > 0.0f) ? (max_err_e0m3 / max_ref_e0m3) : max_err_e0m3;
    if (!(rel_err < 1.0e-5f && max_diff_e2m1 > 1.0f)) {
        std::fprintf(stderr, "[WARN ] SM120 E0M3 self-test FAILED on cuda:%d (max_err=%.6e rel=%.6e diff_vs_e2m1=%.4f); falling back to non-SASS path\n",
                    dev_id, max_err_e0m3, rel_err, max_diff_e2m1);
        return false;
    }
    std::fprintf(stderr, "[INFO ] SM120 E0M3 OMMA.SF hardware self-test PASSED on cuda:%d (rel_err=%.2e, diff_vs_e2m1=%.2f)\n",
                dev_id, rel_err, max_diff_e2m1);
    return true;
}

struct Sm120E0m3DeviceState {
    bool attempted = false;
    bool loaded    = false;
    CUmodule mod   = nullptr;
    // [hd_idx 0..3][dt_idx 0..1 (9,10)][m_idx 0..2 (1=2P, 2=J2P, 3=Affine1P)][sk 0..1]
    CUfunction pre_fn[4][2][3][2]       = {};
    std::size_t pre_smem[4][2][3]       = {};
    // [hd_idx 0..3][dt_idx 0..1 (9,10)][m_idx 0..2 (1=2P, 2=J2P, 3=Affine1P)][sk 0..1][r1 0..1]
    CUfunction dec_fn[4][2][3][2][2]    = {};
    std::size_t dec_smem[4][2][3][2]    = {};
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
           init_e0m3_group<HD_V, 9u,  3>(api, st, hi, 0, 2) &&
           init_e0m3_group<HD_V, 10u, 1>(api, st, hi, 1, 0) &&
           init_e0m3_group<HD_V, 10u, 2>(api, st, hi, 1, 1) &&
           init_e0m3_group<HD_V, 10u, 3>(api, st, hi, 1, 2);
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

    if (e0m3_sass_disabled_by_env()) {
        std::fprintf(stderr, "[INFO ] SM120 E0M3 SASS disabled via SI_CUDA_DISABLE_E0M3_SASS on cuda:%d; using supported non-SASS fallback\n", dev_id);
        return false;
    }

    const auto& api = CuDriverApi::get();
    if (!api.ready) return false;

    (void)cudaSetDevice(dev_id);
    (void)cudaFree(nullptr);

    CUmodule mod = nullptr;
    if (api.module_load_data(&mod, cubin) != CUDA_SUCCESS || !mod) {
        std::fprintf(stderr, "[WARN ] SM120 E0M3 cuModuleLoadData failed on cuda:%d; falling back to non-SASS path\n", dev_id);
        return false;
    }
    if (!verify_sm120_e0m3_selftest(api, mod, dev_id)) {
        if (api.module_unload) (void)api.module_unload(mod);
        return false;
    }
    st.mod = mod;

    if (!init_e0m3_hd<64u> (api, st, 0) ||
        !init_e0m3_hd<128u>(api, st, 1) ||
        !init_e0m3_hd<256u>(api, st, 2) ||
        !init_e0m3_hd<512u>(api, st, 3)) {
        std::fprintf(stderr, "[WARN ] SM120 E0M3 kernel init failed on cuda:%d; unloading and falling back to non-SASS path\n", dev_id);
        if (api.module_unload) (void)api.module_unload(mod);
        st.mod = nullptr;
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
    if (hi < 0 || kv_dt < 11u || kv_dt > 16u) return false;
    const int di = (kv_dt == 12u || kv_dt == 14u || kv_dt == 16u) ? 1 : 0; // 0=Q8 K (9), 1=F16 K (10)
    const int mi = (kv_dt >= 15u) ? 2 : ((kv_dt == 13u || kv_dt == 14u) ? 1 : 0); // 0=2P, 1=J2P, 2=Affine1P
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
    const uint32_t* pos_ptr, bool use_pdl) {
    if (dev_id < 0 || dev_id >= kMaxE0m3Devs || !g_e0m3_dev[dev_id].loaded) return false;
    const int hi = hd_to_idx(head_dim);
    if (hi < 0 || kv_dt < 11u || kv_dt > 16u) return false;
    const int di = (kv_dt == 12u || kv_dt == 14u || kv_dt == 16u) ? 1 : 0;
    const int mi = (kv_dt >= 15u) ? 2 : ((kv_dt == 13u || kv_dt == 14u) ? 1 : 0);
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
    const auto& api = CuDriverApi::get();
#if defined(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
    if (use_pdl && api.launch_kernel_ex) {
        CUlaunchAttribute attr{};
        attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        CUlaunchConfig cfg{};
        cfg.gridDimX = grd.x; cfg.gridDimY = grd.y; cfg.gridDimZ = grd.z;
        cfg.blockDimX = threads; cfg.blockDimY = 1u; cfg.blockDimZ = 1u;
        cfg.sharedMemBytes = smem;
        cfg.hStream = reinterpret_cast<CUstream>(stream);
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
        return (api.launch_kernel_ex(&cfg, fn, params, nullptr) == CUDA_SUCCESS);
    }
#else
    (void)use_pdl;
#endif
    const CUresult cr = api.launch_kernel(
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
