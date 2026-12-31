#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"
#include "../common/gpu_primitives.h"

namespace si::cuda {

inline bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

template <uint32_t Lo, uint32_t Hi, typename Fn>
inline auto dispatch_const_range(uint32_t v, Fn&& fn) {
    if constexpr (Lo == Hi) {
        return fn.template operator()<Lo>();
    } else {
        if (v == Lo) return fn.template operator()<Lo>();
        return dispatch_const_range<Lo + 1u, Hi>(v, std::forward<Fn>(fn));
    }
}

inline std::string cuda_err_str(cudaError_t e) {
    return std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
}

class CudaDevice;

class CudaBuffer final : public Buffer {
public:
    CudaBuffer(CudaDevice& dev, int dev_id, void* ptr, std::size_t size, MemDomain dom,
               bool host_visible, bool async_alloc = false, cudaStream_t free_stream = nullptr,
               bool owned = true)
        : dev_(dev), dev_id_(dev_id), ptr_(ptr), size_(size), domain_(dom),
          host_visible_(host_visible), async_alloc_(async_alloc), free_stream_(free_stream),
          owned_(owned) {}

    ~CudaBuffer() override {
        if (!ptr_ || !owned_) return;
        cudaSetDevice(dev_id_);
        if (domain_ == MemDomain::HostPinned) {
            cudaFreeHost(ptr_);
        } else if (async_alloc_) {
            (void)cudaFreeAsync(ptr_, free_stream_);
        } else {
            cudaFree(ptr_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_visible_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }
    int cuda_dev_id() const noexcept { return dev_id_; }

    struct Nvfp4PlanarMeta {
        bool active = false;
        uint32_t N = 0;
        uint32_t N_pad = 0;
        uint32_t K = 0;
        std::size_t sf_offset = 0;
        float scale2 = 1.0f;
    };
    const Nvfp4PlanarMeta& nvfp4_meta() const noexcept { return nvfp4_; }
    void set_nvfp4_meta(const Nvfp4PlanarMeta& m) noexcept { nvfp4_ = m; }
    const uint2* nvfp4_qs_ptr() const noexcept { return static_cast<const uint2*>(ptr_); }
    const uint32_t* nvfp4_sf_ptr() const noexcept {
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr_) + nvfp4_.sf_offset);
    }
    const void* nvfp4_sf_raw() const noexcept {
        return static_cast<const uint8_t*>(ptr_) + nvfp4_.sf_offset;
    }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_visible_ = false;
    bool async_alloc_ = false;
    cudaStream_t free_stream_ = nullptr;
    bool owned_ = true;
    BufferPtr parent_;
    Nvfp4PlanarMeta nvfp4_{};
public:
    void set_parent(BufferPtr p) noexcept { parent_ = std::move(p); }
};

class CudaStream final : public Stream {
public:
    CudaStream(CudaDevice& dev, int dev_id, cudaStream_t stream)
        : dev_(dev), dev_id_(dev_id), stream_(stream) {}
    ~CudaStream() override {
        if (stream_) {
            cudaSetDevice(dev_id_);
            cudaStreamDestroy(stream_);
        }
    }
    Device& device() const noexcept override;
    cudaStream_t handle() const noexcept { return stream_; }
    Status synchronize() override {
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaStreamSynchronize(stream_);
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    cudaStream_t stream_ = nullptr;
};

class CudaDevice final : public Device {
public:
    explicit CudaDevice(int dev_id) : dev_id_(dev_id) {}

    Status init();
    ~CudaDevice() override;
    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    QsBackendCaps qs_caps() const noexcept override;
    void set_qs_policy(const QsPolicy& policy) noexcept override {
        if (qs_policy_.policy_id != policy.policy_id ||
            qs_policy_.act_levels != policy.act_levels) {
            nvfp4_a_invalidate();
            qs_a_i8_src_ = nullptr;
        }
        qs_policy_ = policy;
    }
    uint64_t query_free_mem_bytes() const noexcept override;
    uint64_t reusable_scratch_bytes() const noexcept override {
        uint64_t tot = 0u;
        auto add = [&](const BufferPtr& bp) {
            if (bp && bp->domain() == MemDomain::DeviceLocal) tot += bp->size_bytes();
        };
        add(nvfp4_a_); add(nvfp4_a_sf_); add(nvfp4_b_); add(nvfp4_b_sf_);
        add(nvfp4_c_pad_); add(cublaslt_ws_); add(q8_act_); add(phase_arena_);
        add(cublas_a_f16_); add(cublas_b_f16_); add(cublas_b_f32_);
        return tot;
    }
    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override;
    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override;
    Status copy_to_device_async(Stream&, Buffer& dst, std::size_t dst_offset,
                                const void* src, std::size_t bytes) override;
    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override;
    Status copy_from_device_async(Stream&, void* dst, const Buffer& src,
                                  std::size_t src_offset, std::size_t bytes) override;
    bool register_host_memory(void* ptr, std::size_t bytes) override;
    void unregister_host_memory(void* ptr) override;
    Status copy_to_device_bg_async(Buffer& dst, std::size_t dst_offset,
                                   const void* src, std::size_t bytes,
                                   uint32_t event_slot, bool src_is_pinned = false) override;
    Status wait_bg_copy_on_stream(Stream&, uint32_t event_slot) override;
    Status record_compute_event(Stream&, uint32_t event_slot) override;
    Status wait_compute_event_on_bg(uint32_t event_slot) override;
    Status wait_compute_event_host(uint32_t event_slot) override;
    Status copy_to_device_bg(Buffer& dst, std::size_t dst_offset,
                             const void* src, std::size_t bytes,
                             bool src_is_pinned = false) override;
    bool can_access_peer(const Device& other) const noexcept override;
    Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                          const Buffer& src, std::size_t src_offset,
                          std::size_t bytes) override;
    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override;
    Status copy_buffer_2d(Stream&,
                          const Buffer& src, std::size_t src_offset, std::size_t src_pitch,
                          Buffer& dst, std::size_t dst_offset, std::size_t dst_pitch,
                          std::size_t width_bytes, std::size_t height) override;
    Stream& default_stream() noexcept override { return *stream_; }
    Status synchronize() override { return stream_->synchronize(); }
    Status fill_zero(Stream&, Buffer& dst, std::size_t offset, std::size_t bytes) override;
    Status check_launch() {
        cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }
    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override;
    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override;
    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override;
    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override;
    StatusOr<BufferPtr> upload_quantized_weight(DType dt, const void* src,
                                                uint64_t rows, uint64_t cols,
                                                MemDomain domain = MemDomain::DeviceLocal) override;
    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override;
    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                          const Buffer& w, Buffer& h_out, Buffer& y_norm,
                          const RmsNormParams& p) override;
    Status op_postnorm_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                                   const Buffer& w_post, const Buffer& w_next,
                                   Buffer& h_out, Buffer& y_norm,
                                   uint32_t rows, uint32_t cols,
                                   float post_eps, bool post_add_one,
                                   float next_eps, bool next_add_one) override;
    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override;
    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override;
    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override;
    Status op_gemm_multi(Stream&, const Buffer& a,
                         const GemmMultiOut* outs, uint32_t count,
                         uint32_t M, uint32_t K) override;
    Status op_silu_mul_gemm(Stream&, const Buffer& gate, const Buffer& up,
                            const Buffer& w_down, Buffer& out,
                            uint32_t M, uint32_t N, uint32_t K,
                            DType down_dt, float alpha, bool gelu) override;
    StatusOr<BufferPtr> upload_concat_nvfp4_weights(const void* const* srcs, const uint64_t* rows,
                                                    uint32_t count, uint64_t cols, MemDomain domain,
                                                    std::vector<BufferPtr>& out_views,
                                                    std::vector<float>& out_rel_scales) override;
    Status op_fused_ffn_nvfp4(Stream&, const Buffer& x,
                              const Buffer& w_gate_up_cat, const Buffer& w_down,
                              Buffer& scratch_gu, Buffer& out,
                              uint32_t M, uint32_t FF, uint32_t H,
                              float rel_g, float rel_u, float alpha_d, bool gelu) override;
    Status op_fused_qkvg_cat_nvfp4(Stream&, const Buffer& x,
                                   const Buffer& w_cat, Buffer& scratch_cat,
                                   Buffer* const* outs, const uint32_t* ns,
                                   const float* rel_scales, uint32_t count,
                                   uint32_t M, uint32_t K) override;
    Status op_sigmoid_mul_gemm(Stream&, const Buffer& gate, const Buffer& y,
                               const Buffer& w_out, Buffer& out,
                               uint32_t M, uint32_t N, uint32_t K,
                               DType w_dt, float alpha) override;
    Status op_fused_gate_up_silu(Stream&, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override;
    Status op_fused_qkv(Stream& s, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override;
    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override;
    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override;
    Status op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override;
    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override;
    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override;
    Status op_attention_impl(const Buffer& q, const Buffer& k, const Buffer& v,
                             Buffer& out, const AttentionParams& p);
    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override;
    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override;
    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override;
    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override;
    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override;
    Status op_hc_static_read(Stream&, const Buffer& h_streams,
                             const Buffer& w_read, const Buffer& norm_w,
                             Buffer& x_out, const HcParams& p) override;
    Status op_hc_static_write(Stream&, Buffer& h_streams,
                              const Buffer& mix_w, const Buffer& w_write,
                              const Buffer& y, const HcParams& p) override;
    Status op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) override;
    bool try_nvfp4_gemm_raw(const void* a_ptr, bool a_is_f16,
                            const void* b_ptr, DType b_dtype,
                            void* c_ptr, bool c_is_f16,
                            uint32_t M, uint32_t N, uint32_t K,
                            float alpha_v, float beta_v,
                            bool a_already_nvfp4 = false,
                            uint32_t c_row_stride = 0u);
    Status op_hc_read_fused(Stream& s, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override;
    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override;
    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override;
    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override;
    Status op_ple_gate_conv_add(Stream&,
                                const Buffer& k_proj, const Buffer& v_proj,
                                const Buffer& w_norm_key, const Buffer& w_norm_query,
                                const Buffer& w_norm_conv, const Buffer& w_conv1d,
                                Buffer& conv_hist, Buffer& h_stream,
                                const PleGpuParams& p) override;
    Status op_moe_router_topk(Stream&, const Buffer& x, const Buffer& router_w,
                              Buffer& top_ids, Buffer& top_w,
                              uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                              DType router_dtype, float router_scale,
                              bool norm_topk, const Buffer* post_scale,
                              uint32_t ep_start, uint32_t ep_count) override;
    Status op_moe_fused_ffn(Stream&,
                            const Buffer& x, const Buffer& router_logits,
                            const Buffer& gate_exps, const Buffer& up_exps,
                            const Buffer& down_exps, Buffer& out,
                            const MoeFusedParams& p,
                            const Buffer* shexp_gate = nullptr,
                            const Buffer* shexp_up = nullptr,
                            const Buffer* shexp_down = nullptr,
                            const Buffer* shexp_gate_inp = nullptr,
                            const Buffer* router_bias = nullptr,
                            const Buffer* expert_slot_map = nullptr,
                            const Buffer* host_up_exps = nullptr,
                            const Buffer* host_down_exps = nullptr,
                            void* cputail_slot_dev = nullptr,
                            uint32_t* cputail_dseq = nullptr,
                            uint32_t* cputail_hits = nullptr,
                            const Buffer* host_gate_exps = nullptr) override;
    bool supports_decode_graph() const noexcept override {
        return d_pos_ != nullptr && h_pos_pinned_ != nullptr;
    }
    Status begin_decode_graph_capture(uint32_t pos_offset, uint32_t slot = 0u) override;
    Status end_decode_graph_capture(uint32_t slot = 0u) override;
    Status launch_decode_graph(uint32_t pos_offset, uint32_t slot = 0u) override;
    void invalidate_decode_graph(uint32_t slot = 0xFFFFFFFFu) noexcept override;
    void trim_prefill_scratch() noexcept override;
    Status op_build_draft_head_1bit(Stream&, const Buffer& lm_head_w, DType w_dtype,
                                    uint32_t vocab, uint32_t K,
                                    Buffer& out_signs, Buffer& out_scales) override;
    Status op_draft_head_1bit_argmax_launch(Stream&, const Buffer& x,
                                            const Buffer& signs, const Buffer& scales,
                                            const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K) override;
    StatusOr<int32_t> op_draft_head_1bit_argmax(Stream& s, const Buffer& x,
                                                const Buffer& signs, const Buffer& scales,
                                                const Buffer& lm_head_w, DType w_dtype,
                                                uint32_t vocab, uint32_t K) override;
    Status op_argmax_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t count) override;
    Status op_argmax_batch_read(Stream&, uint32_t rows, int32_t* out_ids, float* out_vals) override;
    Status read_argmax_results(Stream&, int32_t* dst, uint32_t rows) override;
    StatusOr<std::vector<int32_t>> op_argmax_rows(Stream& s, const Buffer& x,
                                                  uint32_t rows, uint32_t cols) override;
    Status op_logit_filter_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t cols,
                                        float inv_temp, float keep_delta, float tail_delta,
                                        float softcap) override;
    Status op_logit_filter_batch_read(Stream&, uint32_t rows, LogitFilterRow* out_rows) override;
    StatusOr<int32_t> op_argmax(Stream& s, const Buffer& x, uint32_t count) override;
    StatusOr<int32_t> op_argmax_offset(Stream&, const Buffer& x,
                                       std::size_t elem_offset, uint32_t count) override;
    StatusOr<Nvfp4PlanarInfo> get_nvfp4_planar_info(const Buffer& buf) const override {
        const auto& cb = static_cast<const CudaBuffer&>(buf);
        const auto& m = cb.nvfp4_meta();
        Nvfp4PlanarInfo out{};
        out.active = m.active;
        out.N = m.N;
        out.N_pad = m.N_pad;
        out.K = m.K;
        out.sf_offset = m.sf_offset;
        out.scale2 = m.scale2;
        return out;
    }

    Status set_nvfp4_planar_info(Buffer& buf, const Nvfp4PlanarInfo& pinfo) override {
        auto& cb = static_cast<CudaBuffer&>(buf);
        cb.set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
            pinfo.active, pinfo.N, pinfo.N_pad, pinfo.K, pinfo.sf_offset, pinfo.scale2});
        return Status::ok();
    }

    Status op_dflash_tap_copy(Stream&, const Buffer& residual, Buffer& tap_src,
                              uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                              uint32_t tap_idx, uint32_t n_taps) override;
    Status op_dflash_conv(Stream&, const Buffer& x, const Buffer& coef,
                          const Buffer& base_kernel, Buffer& out,
                          uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                          uint32_t coef_col_off, uint32_t base_row_off,
                          uint32_t taps, uint32_t group_size, uint32_t block_size) override;
    Status op_dflash_conv_add_rmsnorm(Stream&, const Buffer& h, const Buffer& coef,
                                      const Buffer& base_kernel, Buffer& x_res,
                                      const Buffer& norm_w, Buffer& y_norm,
                                      uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                      uint32_t coef_col_off, uint32_t base_row_off,
                                      uint32_t taps, uint32_t group_size, uint32_t block_size,
                                      float eps) override;
    Status op_dflash_kv_store(Stream&, const Buffer& k_f32, const Buffer& v_f32,
                              Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                              uint32_t rows, uint32_t kv_dim,
                              uint32_t pos_start, uint32_t window) override;
    Status op_dflash_attn(Stream&, const Buffer& q_f32,
                          const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                          const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                          Buffer& out_f32, uint32_t rows,
                          uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                          uint32_t q_pos_start, uint32_t window,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          float scale) override;
    Status op_row_topk(Stream&, const Buffer& logits,
                       Buffer& out_ids, Buffer& out_vals,
                       uint32_t rows, uint32_t cols, uint32_t k) override;
    Status op_gemm_nf2g32(Stream&, const Buffer& a, const Buffer& b_nf2,
                          Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                          std::size_t sc_offset, float alpha = 1.0f) override;
    Status op_fused_gate_up_silu_nf2g32(Stream& s, const Buffer& a,
                                        const Buffer& w_gate, std::size_t sc_off_g,
                                        const Buffer& w_up, std::size_t sc_off_u,
                                        Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) override;
    Status op_inkling2_attn_res_mix(Stream&, const Buffer* const* states, uint32_t n_states,
                                    const Buffer& query, Buffer& out,
                                    uint32_t M, uint32_t n_queries, uint32_t H, float eps) override;
    Status op_inkling2_sconv_res(Stream&, const Buffer& x, const Buffer& taps,
                                 const Buffer* dyn_taps, Buffer& state, Buffer& out,
                                 uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                                 bool advance_state) override;
    Status op_inkling2_l2clip_vnorm_kv_store(Stream&,
                                             Buffer& q, const Buffer& q_scale,
                                             const Buffer& k_src, const Buffer& v_src,
                                             Buffer& r, const Buffer& r_scale,
                                             Buffer& k_dst, Buffer& v_dst,
                                             uint32_t M, uint32_t pos_offset,
                                             uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                             float qk_clip, float rel_clip,
                                             float log_n_floor, float log_alpha, float eps,
                                             KVDType kv_dtype) override;
    Status op_inkling2_attn_rel_sink(Stream&, const Buffer& q,
                                     const Buffer& k_cache, const Buffer& v_cache,
                                     const Buffer& r, const Buffer& rel_proj,
                                     const Buffer& sink, const Buffer& gate, Buffer& out,
                                     uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                     uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                     uint32_t extent, uint32_t window, KVDType kv_dtype) override;
    Status op_inkling2_rms_concat(Stream&, const Buffer& x, const Buffer& msg,
                                  Buffer& out, uint32_t M, uint32_t H, float eps) override;
    Status op_inkling2_controller_blend(Stream&, const Buffer& x, const Buffer& msg,
                                        const Buffer& forget_in, const Buffer& gain_in,
                                        Buffer& out, uint32_t M, uint32_t H) override;
    Status op_inkling2_situ_mul(Stream&, const Buffer& gate, const Buffer& up,
                                Buffer& out, std::size_t count,
                                float gate_cap, float up_cap) override;

    struct ProfRec { int tag; cudaEvent_t s; cudaEvent_t e; };
    struct ScopedEv {
        CudaDevice& d;
        uint32_t idx;
        bool active;
        ScopedEv(CudaDevice& dev, int tag, bool want) : d(dev), idx(0u), active(false) {
            if (!dev.prof_ops_ || !want || dev.capturing_graph_) return;
            if (dev.prof_recs_.empty()) {
                dev.prof_recs_.resize(kMaxProfRecs);
                for (auto& r : dev.prof_recs_) {
                    cudaEventCreate(&r.s);
                    cudaEventCreate(&r.e);
                }
            }
            if (dev.prof_count_ >= kMaxProfRecs) return;
            idx = dev.prof_count_++;
            dev.prof_recs_[idx].tag = tag;
            cudaEventRecord(dev.prof_recs_[idx].s, dev.stream_->handle());
            active = true;
        }
        ~ScopedEv() {
            if (active) cudaEventRecord(d.prof_recs_[idx].e, d.stream_->handle());
        }
    };

    void prof_flush() {
        if (!prof_ops_ || prof_count_ == 0u) return;
        cudaStreamSynchronize(stream_->handle());
        double ms[8]{};
        uint32_t cnt[8]{};
        for (uint32_t i = 0u; i < prof_count_; ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, prof_recs_[i].s, prof_recs_[i].e);
            const int t = prof_recs_[i].tag;
            if (t >= 0 && t < 8) { ms[t] += dt; cnt[t]++; }
        }
        prof_count_ = 0u;
        ++prof_tokens_;
        if (prof_tokens_ <= 4u || (prof_tokens_ % 16u) == 0u) {
            double tot = 0.0;
            for (int i = 0; i < 8; ++i) tot += ms[i];
            std::fprintf(stderr,
                "[cuda-ops tok=%u] sum=%.3fms (%.1f tok/s) | hc=%.3f(%u) q8=%.3f(%u) q5=%.3f(%u) f32=%.3f(%u) moe=%.3f(%u) lm=%.3f(%u) gdn=%.3f(%u) attn=%.3f(%u)\n",
                prof_tokens_, tot, tot > 0.0 ? 1000.0 / tot : 0.0,
                ms[0], cnt[0], ms[1], cnt[1], ms[2], cnt[2], ms[3], cnt[3],
                ms[4], cnt[4], ms[5], cnt[5], ms[6], cnt[6], ms[7], cnt[7]);
        }
    }


private:
    static constexpr std::size_t kPinnedH2DBytes = 64u * 1024u;
    static constexpr std::size_t kLargePinnedH2DBytes = 2u * 1024u * 1024u;
    static constexpr std::size_t kBgPinnedH2DBytes = 4u * 1024u * 1024u;
    static constexpr uint32_t kH2DRingSlots = 8u;
    static constexpr std::size_t kPinnedD2HBytes = 1024u * 1024u;
    int dev_id_ = 0;
    int cc_major_ = 0;
    int cc_minor_ = 0;
    std::size_t max_optin_smem_ = 49152u;
    std::size_t max_deq_scratch_bytes_ = 96ull * 1024ull * 1024ull;
    bool has_fast_fp16_ = false;
    bool has_cublas_fp16_tc_ = false;
    bool has_tensor_cores_ = false;
    bool has_int8_mma_ = false;
    bool has_fp4_tc_ = false;
    bool has_fp4_mma_ = false;
    bool has_pdl_ = false;
    bool has_coop_launch_ = false;
    uint32_t num_sms_ = 0u;
    uint32_t gdn_coop_grd_ = 0u;
    uint32_t gdn_coop_grd_r_ = 0u;
    uint32_t gdn_mb_coop_grd_ = 0u;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublaslt_ = nullptr;
    bool use_mem_pool_ = false;
    void* pinned_h2d_ = nullptr;
    cudaEvent_t h2d_ev_[kH2DRingSlots]{};
    bool h2d_in_flight_[kH2DRingSlots]{};
    uint32_t h2d_slot_ = 0u;
    void* large_pinned_h2d_ = nullptr;
    cudaEvent_t large_h2d_ev_[kH2DRingSlots]{};
    bool large_h2d_in_flight_[kH2DRingSlots]{};
    uint32_t large_h2d_slot_ = 0u;
    std::mutex bg_h2d_mu_;
    cudaStream_t bg_h2d_stream_ = nullptr;
    cudaEvent_t bg_ev_[4]{};
    cudaEvent_t bg_compute_ev_[4]{};
    cudaEvent_t bg_sync_ev_ = nullptr;
    void* bg_pinned_h2d_ = nullptr;
    void* pinned_d2h_ = nullptr;
    DeviceInfo info_{};
    std::unique_ptr<CudaStream> stream_;
    BufferPtr q8_act_;
    BufferPtr q8_preq_buf_;
    const void* q8_preq_src_ = nullptr;
    uint32_t q8_preq_elems_ = 0u;

    void cublas_a_invalidate() noexcept {
        cublas_a_last_ptr_ = nullptr;
        cublas_a_last_m_ = 0u;
        cublas_a_last_k_ = 0u;
        cublas_a_last_bf16_ = false;
    }
    void nvfp4_a_invalidate() noexcept {
        nvfp4_a_src_ = nullptr;
        nvfp4_a_m_ = 0u;
        nvfp4_a_k_ = 0u;
        nvfp4_a_swizzled_ = true;
        nvfp4_a_levels_ = 0u;
    }
    void nvfp4_a_commit(const Buffer& a, uint32_t M, uint32_t K, bool swizzled = true, uint32_t levels = 0u) noexcept {
        nvfp4_a_src_ = a.native_handle();
        nvfp4_a_m_ = M;
        nvfp4_a_k_ = K;
        nvfp4_a_swizzled_ = swizzled;
        nvfp4_a_levels_ = levels;
    }
    bool nvfp4_a_match(const Buffer& a, uint32_t M, uint32_t K, bool swizzled = true, uint32_t levels = 0u) const noexcept {
        return nvfp4_a_ && nvfp4_a_sf_ && nvfp4_a_src_ &&
               nvfp4_a_src_ == a.native_handle() &&
               nvfp4_a_m_ == M && nvfp4_a_k_ == K &&
               nvfp4_a_swizzled_ == swizzled &&
               (levels == 0u || nvfp4_a_levels_ == levels);
    }
    void q8_preq_invalidate_all() noexcept {
        q8_preq_src_ = nullptr;
        q8_preq_elems_ = 0u;
        nvfp4_a_invalidate();
        cublas_a_invalidate();
        qs_a_i8_src_ = nullptr;
    }
    void q8_preq_invalidate_ptr(const void* ptr, std::size_t bytes = 1u) noexcept {
        if (!ptr) { q8_preq_invalidate_all(); return; }
        const auto d_beg = reinterpret_cast<uintptr_t>(ptr);
        const auto d_end = d_beg + (bytes > 0u ? bytes : 1u);
        if (q8_preq_src_) {
            const auto s_beg = reinterpret_cast<uintptr_t>(q8_preq_src_);
            const auto s_end = s_beg + static_cast<std::size_t>(q8_preq_elems_) * sizeof(float);
            if (d_beg < s_end && s_beg < d_end) {
                q8_preq_src_ = nullptr;
                q8_preq_elems_ = 0u;
            }
        }
        if (nvfp4_a_src_) {
            const auto s_beg = reinterpret_cast<uintptr_t>(nvfp4_a_src_);
            const auto s_end = s_beg + static_cast<std::size_t>(nvfp4_a_m_) * nvfp4_a_k_ * sizeof(float);
            if (d_beg < s_end && s_beg < d_end) nvfp4_a_invalidate();
        }
        if (cublas_a_last_ptr_) {
            const auto s_beg = reinterpret_cast<uintptr_t>(cublas_a_last_ptr_);
            const auto s_end = s_beg + static_cast<std::size_t>(cublas_a_last_m_) * cublas_a_last_k_ * sizeof(float);
            if (d_beg < s_end && s_beg < d_end) cublas_a_invalidate();
        }
        if (w8a8_a_src_) {
            const auto s_beg = reinterpret_cast<uintptr_t>(w8a8_a_src_);
            const auto s_end = s_beg + static_cast<std::size_t>(w8a8_a_m_) * w8a8_a_k_ * sizeof(float);
            if (d_beg < s_end && s_beg < d_end) w8a8_a_src_ = nullptr;
        }
    }
    void q8_preq_invalidate(const Buffer& buf) noexcept {
        q8_preq_invalidate_ptr(buf.native_handle(), buf.size_bytes());
    }
    bool q8_preq_match(const Buffer& a, uint32_t elems) const noexcept {
        if (!q8_preq_buf_ || !q8_preq_src_ || q8_preq_src_ != a.native_handle() ||
            q8_preq_elems_ != elems || elems == 0u || (elems & 31u) != 0u) {
            return false;
        }
        const std::size_t need = static_cast<std::size_t>(elems >> 5u) * sizeof(RadGgmlQ8_1);
        return q8_preq_buf_->size_bytes() >= need;
    }
    struct ScopedQ8Invalidate {
        CudaDevice* dev;
        const Buffer* b0;
        const Buffer* b1 = nullptr;
        const Buffer* b2 = nullptr;
        ~ScopedQ8Invalidate() {
            if (b0) dev->q8_preq_invalidate(*b0);
            if (b1) dev->q8_preq_invalidate(*b1);
            if (b2) dev->q8_preq_invalidate(*b2);
        }
    };
    Status ensure_dev_buf(BufferPtr& slot, std::size_t need_bytes,
                          std::size_t alloc_bytes = 0u,
                          const char* graph_err = nullptr,
                          bool reset_first = false) {
        if (slot && slot->size_bytes() >= need_bytes) return Status::ok();
        if (graph_err && capturing_graph_) return Status::unimplemented(graph_err);
        if (reset_first) slot.reset();
        auto b = allocate(std::max(need_bytes, alloc_bytes), MemDomain::DeviceLocal);
        if (!b) return b.status();
        slot = std::move(*b);
        return Status::ok();
    }
    bool ensure_dev_buf_opt(BufferPtr& slot, std::size_t need_bytes,
                            std::size_t alloc_bytes = 0u,
                            bool invalidate_graph = false) {
        if (slot && slot->size_bytes() >= need_bytes) return true;
        if (capturing_graph_) return false;
        if (invalidate_graph && slot) invalidate_decode_graph();
        auto b = allocate(std::max(need_bytes, alloc_bytes), MemDomain::DeviceLocal);
        if (!b) return false;
        slot = std::move(*b);
        return true;
    }
    RadGgmlQ8_1* q8_preq_prepare(uint32_t elems) {
        if (elems == 0u || (elems & 31u) != 0u) return nullptr;
        const std::size_t need = static_cast<std::size_t>(elems >> 5u) * sizeof(RadGgmlQ8_1);
        if (!ensure_dev_buf_opt(q8_preq_buf_, need,
                                static_cast<std::size_t>(12u) * 1024u * sizeof(RadGgmlQ8_1))) {
            return nullptr;
        }
        return static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    }
    void q8_preq_commit(const Buffer& src, uint32_t elems) noexcept {
        q8_preq_src_ = src.native_handle();
        q8_preq_elems_ = elems;
    }
    BufferPtr moe_rtr_logits_;
    BufferPtr moe_rtr_done_;
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
    BufferPtr rht_q_buf_;
    BufferPtr fa2_splitk_po_;
    BufferPtr fa2_splitk_ml_;
    BufferPtr gdn_conv_out_;
    BufferPtr gdn_c16_ws_;
    BufferPtr w8a8_a_i8_;
    BufferPtr w8a8_a_sc_;
    const void* w8a8_a_src_ = nullptr;
    uint32_t w8a8_a_m_ = 0u;
    uint32_t w8a8_a_k_ = 0u;
    W8A8ActMode w8a8_a_mode_ = W8A8ActMode::None;
    uint32_t w8a8_a_policy_ = 0u;
    uint32_t w8a8_a_sbits_ = 0u;
    BufferPtr qs_a_i8_q_;
    BufferPtr qs_a_i8_d_;
    const void* qs_a_i8_src_ = nullptr;
    uint32_t qs_a_i8_m_ = 0u;
    uint32_t qs_a_i8_k_ = 0u;
    uint32_t qs_a_i8_planes_ = 0u;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_gate_tmp_;
    BufferPtr moe_act_;
    BufferPtr moe_q8_act_;
    BufferPtr moe_exp_off_;
    BufferPtr moe_sorted_pair_;
    BufferPtr hc_n_;
    BufferPtr hc_lo_;
    BufferPtr hc_lo_inj_;
    BufferPtr hc_gate_;
    BufferPtr cublas_a_f16_;
    const void* cublas_a_last_ptr_ = nullptr;
    uint32_t cublas_a_last_m_ = 0u;
    uint32_t cublas_a_last_k_ = 0u;
    bool cublas_a_last_bf16_ = false;
    BufferPtr cublas_b_f16_;
    BufferPtr cublas_b_f32_;
    BufferPtr nf2_up_scratch_;
    BufferPtr nvfp4_a_;
    BufferPtr nvfp4_a_sf_;
    const void* nvfp4_a_src_ = nullptr;
    uint32_t nvfp4_a_m_ = 0u;
    uint32_t nvfp4_a_k_ = 0u;
    bool nvfp4_a_swizzled_ = true;
    uint32_t nvfp4_a_levels_ = 0u;
    bool has_nvfp4_planar_weights_ = false;
    BufferPtr nvfp4_b_;
    BufferPtr nvfp4_b_sf_;
    BufferPtr nvfp4_c_pad_;
    BufferPtr cublaslt_ws_;
    struct Nvfp4Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr;
        cublasLtMatrixLayout_t layB = nullptr;
        cublasLtMatrixLayout_t layC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        const void* a_sf_ptr = nullptr;
        const void* b_sf_ptr = nullptr;
        bool valid = false;
    };
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static constexpr uint32_t kNvfp4LtMinM = 3u;
    static constexpr std::size_t kNvfp4LtWsBytes = 8ull * 1024ull * 1024ull;

    // Use Blackwell cuBLASLt FP4 TC for M >= 13 (any N >= 16) and for small batches M >= 3
    // on real LLM matrices (N >= 256 && K >= 2048) where FP32 SIMT GEMV is 2-4.6x slower,
    // while keeping tiny models/tests (K < 2048) on exact-FP32-activation SIMT for M <= 12.
    static constexpr bool nvfp4_lt_eligible(uint32_t M, uint32_t N, uint32_t K) noexcept {
        return (M >= 13u && N >= 16u) ||
               (M >= kNvfp4LtMinM && N >= 256u && K >= 2048u &&
                static_cast<uint64_t>(N) * K >= (1ull << 20));
    }

    static bool nvfp4_lt_disabled() noexcept {
        static const bool dis = env_flag_enabled("SI_DISABLE_NVFP4_GEMM");
        return dis;
    }

    uint32_t resolve_qs_levels(uint32_t M, QsGemmRole role = QsGemmRole::General,
                               uint32_t N = 0u, uint8_t explicit_levels = 0u) const noexcept {
        return qs_resolve_act_levels(qs_policy_, M, role, N, explicit_levels);
    }
    uint32_t resolve_qs_max_levels(uint32_t min_levels = 0u) const noexcept {
        return std::max<uint32_t>(qs_resolve_max_act_levels(qs_policy_), min_levels);
    }
    bool ensure_nvfp4_lt_scratch(uint32_t M_pad, uint32_t K, std::size_t c_pad_b, uint32_t min_levels = 0u);
    bool try_postnorm_add_rmsnorm_nvfp4(const Buffer& a, const Buffer& b,
                                        const Buffer& w_post, const Buffer& w_next,
                                        Buffer& h_out, Buffer& y_norm,
                                        uint32_t rows, uint32_t cols,
                                        float post_eps, bool post_add_one,
                                        float next_eps, bool next_add_one);
    bool try_add_rmsnorm_nvfp4(const Buffer& a, const Buffer& b, const Buffer& w,
                               Buffer& h_out, Buffer& y_norm, const RmsNormParams& p);
    bool try_rmsnorm_nvfp4(const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p);
    bool ensure_nvfp4_ab_scratch(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                 bool need_pad, std::size_t ws_bytes,
                                 uint32_t act_levels = 0u);

    static uint32_t nvfp4_m_bucket(uint32_t M_pad) noexcept {
        if (M_pad <= 16u)  return 0u;
        if (M_pad <= 32u)  return 1u;
        if (M_pad <= 64u)  return 2u;
        if (M_pad <= 128u) return 3u;
        if (M_pad <= 256u) return 4u;
        if (M_pad <= 512u) return 5u;
        return 6u;
    }

    Nvfp4Plan* get_or_create_nvfp4_plan(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                        bool c_is_f16,
                                        const void* a_mat, const void* a_sc_ptr,
                                        const void* b_mat, const void* b_sc_ptr,
                                        void* c_mat, std::size_t ws_bytes,
                                        bool can_autotune, uint32_t act_levels = 0u);
    bool execute_nvfp4_plan(uint32_t M, uint32_t M_pad, uint32_t N, uint32_t N_pad, uint32_t K,
                            bool c_is_f16,
                            const void* a_mat, const void* a_sc_ptr,
                            const void* b_mat, const void* b_sc_ptr,
                            void* c_ptr, float alpha_v, float beta_v,
                            bool need_pad, std::size_t ws_bytes, uint32_t act_levels = 0u,
                            bool act_prescaled = true);
#endif
    static inline void prewarm_cuda_kernel(const void* fn) noexcept {
        cudaFuncAttributes attr{};
        (void)cudaFuncGetAttributes(&attr, fn);
    }
    void init_gemm_runtime();
    void init_moe_gdn_runtime();
    void init_attn_runtime();
    void launch_quantize_q8_1(const float* src, RadGgmlQ8_1* dst, uint32_t slabs, bool use_pdl = false);
    void launch_q8_0_int8_mma_preq_raw(const RadGgmlQ8_1* a_q8, const uint8_t* b_q8, float* c,
                                       uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                                       float alpha = 1.0f, float beta = 0.0f);
    bool launch_cublas_gemm_ex(const void* b_ptr, cudaDataType_t b_type,
                               const void* a_ptr, cudaDataType_t a_type,
                               void* c_ptr, const GemmParams& p, cublasGemmAlgo_t algo) const;
    bool try_gemm_w8a8(const Buffer& a, const Buffer& b, Buffer& c,
                       const GemmParams& p, Status& out_st);
    bool try_gemm_nvfp4_planar(const Buffer& a, const Buffer& b, Buffer& c,
                               const GemmParams& p, Status& out_st);
    bool ensure_cublas_a_dt16(const Buffer& a, const Buffer& c, uint32_t M, uint32_t K,
                              bool is_bf16, bool reuse_a_preq);
    bool try_gemm_cublas_dt16(const Buffer& a, const Buffer& b, Buffer& c,
                              const GemmParams& p, Status& out_st);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    bool try_gemm_nvfp4_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                const GemmParams& p, Status& out_st);
    bool try_gemm_nvfp4_qs_i8(const Buffer& a, const Buffer& b, Buffer& c,
                              const GemmParams& p, Status& out_st);
    bool try_hc_read_fused_nvfp4_prefill(Stream& s, Buffer& h,
                                         const Buffer* prev_y, const Buffer* prev_inj,
                                         const Buffer& w_norm, const Buffer& w_down_inj,
                                         const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                         const HcParams& p, uint32_t hn, uint32_t out_cols,
                                         Status& out_st);
#endif
    bool try_gemm_cublas_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                 const GemmParams& p, Status& out_st);
    Status hc_read_fused_q8_mb(Buffer& h, const Buffer* prev_y, const Buffer* prev_inj,
                               const Buffer& w_norm, const Buffer& w_down_inj,
                               const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                               const HcParams& p, uint32_t hn, uint32_t out_cols);
    Status hc_read_fused_batched_fallback(Stream& s, Buffer& h,
                                          const Buffer* prev_y, const Buffer* prev_inj,
                                          const Buffer& w_norm, const Buffer& w_down_inj,
                                          const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                          const HcParams& p, uint32_t hn, uint32_t out_cols);
    Status hc_read_fused_m1(Buffer& h, const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj,
                            const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                            const HcParams& p);
    static std::size_t gdn_c16_ws_bytes(uint32_t slice_len, uint32_t R,
                                        uint32_t n_v_heads, uint32_t head_v_dim) noexcept;
    Status launch_gdn_conv1d(const float* qkvz_ptr, const Buffer& conv_w, Buffer& conv_state,
                             float* co_ptr, uint32_t seq_len, const GdnGpuParams& p);
    bool try_gdn_coop(const Buffer& qkvz, const Buffer* z_sep, const Buffer& ba,
                      const Buffer* alpha_sep, const Buffer& conv_w, const Buffer* a_log,
                      const Buffer* dt_bias, const Buffer* norm_w, Buffer& conv_state,
                      Buffer& ssm_state, Buffer& out, float* co_ptr, const GdnGpuParams& p);
    bool try_gdn_chunk16(const Buffer& qkvz, const Buffer* z_sep, const Buffer& ba,
                         const Buffer* alpha_sep, const Buffer& conv_w, const Buffer* a_log,
                         const Buffer* dt_bias, const Buffer* norm_w, Buffer& conv_state,
                         Buffer& ssm_state, Buffer& out, float* co_ptr, uint8_t* c16_ws_base,
                         uint32_t gdn_slice_len, uint32_t R, const GdnGpuParams& p, Status& out_st);
    void zero_out_if_needed(Buffer& out, uint32_t M, uint32_t H, bool accumulate_out);
    Status run_moe_grouped(const Buffer& x, const Buffer& gate_exps, const Buffer& up_exps,
                           const Buffer& down_exps, Buffer& out, const MoeFusedParams& p,
                           const int32_t* top_ids, const float* top_w, float* act_ptr,
                           RadGgmlQ8_1* x_q8_ptr, bool nvfp4_grouped, std::size_t act_bytes);
    Status run_moe_ungrouped(const Buffer& x, const Buffer& gate_exps, const Buffer& up_exps,
                             const Buffer& down_exps, Buffer& out, const MoeFusedParams& p,
                             const Buffer* shexp_gate, const Buffer* shexp_up,
                             const Buffer* shexp_down, const Buffer* shexp_gate_inp,
                             const int32_t* top_ids, const float* top_w, float* act_ptr,
                             RadGgmlQ8_1* x_q8_ptr, int d_rad, bool want_shexp,
                             uint32_t small_dedup_min_m, std::size_t act_bytes, bool& shexp_handled);
    Status run_moe_shexp_tail(const Buffer& x, Buffer& out, const MoeFusedParams& p,
                              const Buffer* shexp_gate, const Buffer* shexp_up,
                              const Buffer* shexp_down, const Buffer* shexp_gate_inp,
                              RadGgmlQ8_1* x_q8_ptr);
    Status launch_f32_gemm(const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p);
    Status launch_mxfp8_gemm(const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p);
    Status launch_argmax_stage2(uint32_t k_cands);
    bool try_attention_splitk_fa2_i8(const Buffer& q, const Buffer& k, const Buffer& v,
                                     Buffer& out, const AttentionParams& p,
                                     float scale, uint32_t kv_dt, Status& out_st);
    bool try_attention_decode_splitk(const Buffer& q, const Buffer& k, const Buffer& v,
                                     Buffer& out, const AttentionParams& p,
                                     float scale, uint32_t kv_dt, Status& out_st);
    bool try_attention_prefill_hd512(const Buffer& q, const Buffer& k, const Buffer& v,
                                     Buffer& out, const AttentionParams& p,
                                     float scale, uint32_t kv_dt, Status& out_st);
    bool try_attention_prefill_tc(const Buffer& q, const Buffer& k, const Buffer& v,
                                  Buffer& out, const AttentionParams& p,
                                  float scale, uint32_t kv_dt, Status& out_st);
    Status launch_attention_reduce(const Buffer& po, const Buffer& ml, Buffer& out,
                                   uint32_t n_heads, uint32_t seq_q, uint32_t head_dim,
                                   uint32_t num_splits, uint32_t kv_dt,
                                   uint32_t red_blk, bool use_pdl,
                                   RadGgmlQ8_1* out_q8 = nullptr);
    std::unordered_map<uint64_t, Nvfp4Plan> nvfp4_plan_cache_;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> nvfp4_algo_cache_;
    BufferPtr phase_arena_;
    BufferPtr shexp_act_;
    BufferPtr shexp_scale_;
    BufferPtr ple_gv_;
    BufferPtr ple_gvn_;
    BufferPtr topk_part_ids_;
    BufferPtr topk_part_vals_;
    static constexpr uint32_t kMaxGraphSlots = 16u;
    cudaGraphExec_t decode_graph_exec_[kMaxGraphSlots]{};
    bool capturing_graph_ = false;
    uint32_t* d_pos_ = nullptr;
    uint32_t* h_pos_pinned_ = nullptr;
    uint32_t pos_slot_ = 0u;
    float* d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_argmax_out_ = nullptr;
    float* d_argmax_out_val_ = nullptr;
    int32_t* h_argmax_pinned_ = nullptr;
    float* h_argmax_val_pinned_ = nullptr;
    LogitFilterRow* d_lf_rows_ = nullptr;
    LogitFilterRow* h_lf_rows_pinned_ = nullptr;
    static constexpr uint32_t kMaxProfRecs = 1024u;
    bool prof_ops_ = env_flag_enabled("SI_PROFILE_CUDA_OPS");
    uint32_t prof_m_ = []() {
        const char* v = std::getenv("SI_PROFILE_CUDA_OPS_M");
        int m = v ? std::atoi(v) : 1;
        return (m >= 1 && m <= 2048) ? static_cast<uint32_t>(m) : 1u;
    }();
    std::vector<ProfRec> prof_recs_;
    uint32_t prof_count_ = 0u;
    uint32_t prof_tokens_ = 0u;
};

inline Device& CudaBuffer::device() const noexcept { return dev_; }
inline Device& CudaStream::device() const noexcept { return dev_; }

} // namespace si::cuda
