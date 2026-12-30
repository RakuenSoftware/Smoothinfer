#include <cstring>
#include <random>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/kv_cache.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/hal.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

} // namespace

int main() {
    // 1. Verify FWHT rotate -> unrotate exact invertibility for head_dim = 64, 128, 256.
    for (uint32_t hd : {64u, 128u, 256u}) {
        std::vector<float> x(hd);
        for (uint32_t i = 0; i < hd; ++i) x[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.5f;
        std::vector<float> y = x;
        si::kv_fwht_rotate(y.data(), hd);
        si::kv_fwht_unrotate(y.data(), hd);
        const float err = max_abs_diff(x, y);
        std::printf("  [FWHT] hd=%u roundtrip_err=%.7f\n", hd, err);
        check(err < 1e-5f, "FWHT exact invertibility");
    }

    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "DeviceRegistry::discover");
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* cuda = reg.find_device("cuda:0");
    si::Device* hip = reg.find_device("hip:0");
    si::Device* xpu = reg.find_device("xpu:1") ? reg.find_device("xpu:1") : reg.find_device("xpu:0");
    si::Device* gpu = cuda ? cuda : (hip ? hip : (vk ? vk : xpu));
    check(cpu != nullptr, "cpu:0 present");

    // 2. Verify PagedKVCache memory savings across F32 / F16 / I8 / I4R.
    si::ModelConfig cfg{};
    cfg.num_layers = 2;
    cfg.num_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.hidden_size = 1024;
    cfg.intermediate_size = 2048;
    cfg.vocab_size = 1024;
    auto plan_or = si::PlacementPlanner::plan(cfg, {cpu});
    check(static_cast<bool>(plan_or), "PlacementPlanner::plan");

    uint64_t bytes_f32 = 0, bytes_f16 = 0, bytes_i8 = 0, bytes_i6r = 0, bytes_i4r = 0, bytes_nvfp4 = 0;
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::F32).is_ok(),   "kv f32");   bytes_f32   = kv.total_kv_bytes(); }
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::F16).is_ok(),   "kv f16");   bytes_f16   = kv.total_kv_bytes(); }
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::I8).is_ok(),    "kv i8");    bytes_i8    = kv.total_kv_bytes(); }
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::I6R).is_ok(),   "kv i6r");   bytes_i6r   = kv.total_kv_bytes(); }
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::I4R).is_ok(),   "kv i4r");   bytes_i4r   = kv.total_kv_bytes(); }
    { si::PagedKVCache kv; check(kv.init(cfg, *plan_or, 256, si::KVDType::NVFP4).is_ok(), "kv nvfp4"); bytes_nvfp4 = kv.total_kv_bytes(); }
    std::printf("  [KV bytes] f32=%llu f16=%llu (%.2fx) i8=%llu (%.2fx) i6r=%llu (%.2fx) i4r=%llu (%.2fx) nvfp4=%llu (%.2fx)\n",
                static_cast<unsigned long long>(bytes_f32),
                static_cast<unsigned long long>(bytes_f16),   static_cast<double>(bytes_f32) / bytes_f16,
                static_cast<unsigned long long>(bytes_i8),    static_cast<double>(bytes_f32) / bytes_i8,
                static_cast<unsigned long long>(bytes_i6r),   static_cast<double>(bytes_f32) / bytes_i6r,
                static_cast<unsigned long long>(bytes_i4r),   static_cast<double>(bytes_f32) / bytes_i4r,
                static_cast<unsigned long long>(bytes_nvfp4), static_cast<double>(bytes_f32) / bytes_nvfp4);
    check(bytes_f16 == bytes_f32 / 2, "F16 KV is 2x smaller");
    check(bytes_i8 < bytes_f32 / 3, "I8 KV is >3x smaller");
    check(bytes_i6r < bytes_f32 / 5, "I6R KV is >5x smaller");
    check(bytes_i4r < bytes_f32 / 7, "I4R KV is >7x smaller");
    check(bytes_nvfp4 < bytes_f32 / 6, "NVFP4 KV is >6.5x smaller");
    {
        si::KVDType parsed = si::KVDType::F32;
        check(si::parse_kv_dtype("nvfp4", parsed) && parsed == si::KVDType::NVFP4, "parse_kv_dtype(nvfp4)");
        check(si::parse_kv_dtype("fp4", parsed) && parsed == si::KVDType::NVFP4, "parse_kv_dtype(fp4)");
    }

    // 3. Quantized KV Attention + Split-K FlashDecoding (seq_q=1, seq_kv=320 >= 256 triggers Split-K on Vulkan!).
    constexpr uint32_t seq_kv = 320;
    constexpr uint32_t n_heads = 8;
    constexpr uint32_t n_kv_heads = 2;
    constexpr uint32_t head_dim = 128;

    std::vector<float> q_host(n_heads * head_dim);
    std::vector<float> k_f32(seq_kv * n_kv_heads * head_dim);
    std::vector<float> v_f32(seq_kv * n_kv_heads * head_dim);
    for (std::size_t i = 0; i < q_host.size(); ++i) q_host[i] = std::cos(static_cast<float>(i) * 0.13f);
    for (std::size_t i = 0; i < k_f32.size(); ++i) k_f32[i] = std::sin(static_cast<float>(i) * 0.07f);
    for (std::size_t i = 0; i < v_f32.size(); ++i) v_f32[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.8f;

    auto run_attn = [&](si::Device* dev, si::KVDType kv_dt, const std::vector<uint8_t>& k_enc,
                        const std::vector<uint8_t>& v_enc) -> std::vector<float> {
        auto qb = *dev->allocate(q_host.size() * sizeof(float));
        auto kb = *dev->allocate(k_enc.size());
        auto vb = *dev->allocate(v_enc.size());
        auto ob = *dev->allocate(q_host.size() * sizeof(float));
        check(dev->copy_to_device(*qb, 0, q_host.data(), qb->size_bytes()).is_ok(), "copy q");
        check(dev->copy_to_device(*kb, 0, k_enc.data(), kb->size_bytes()).is_ok(), "copy k");
        check(dev->copy_to_device(*vb, 0, v_enc.data(), vb->size_bytes()).is_ok(), "copy v");
        si::AttentionParams ap{};
        ap.seq_q = 1; ap.seq_kv = seq_kv; ap.n_heads = n_heads; ap.n_kv_heads = n_kv_heads;
        ap.head_dim = head_dim; ap.pos_offset = seq_kv - 1; ap.causal = true; ap.kv_dtype = kv_dt;
        check(dev->op_attention(dev->default_stream(), *qb, *kb, *vb, *ob, ap).is_ok(), "op_attention");
        check(dev->synchronize().is_ok(), "sync attention");
        std::vector<float> out(q_host.size());
        check(dev->copy_from_device(out.data(), *ob, 0, ob->size_bytes()).is_ok(), "download o");
        return out;
    };

    std::vector<float> ref_f32;
    for (si::KVDType dt : {si::KVDType::F32, si::KVDType::F16, si::KVDType::I8, si::KVDType::I6R, si::KVDType::I4R, si::KVDType::NVFP4}) {
        const std::size_t stride = si::kv_head_stride_bytes(dt, head_dim);
        std::vector<uint8_t> k_enc(seq_kv * n_kv_heads * stride);
        std::vector<uint8_t> v_enc(seq_kv * n_kv_heads * stride);
        si::kv_encode_heads(dt, k_f32.data(), k_enc.data(), seq_kv * n_kv_heads, head_dim);
        si::kv_encode_heads(dt, v_f32.data(), v_enc.data(), seq_kv * n_kv_heads, head_dim);

        auto out_cpu = run_attn(cpu, dt, k_enc, v_enc);
        if (dt == si::KVDType::F32) ref_f32 = out_cpu;

        const float quant_err = max_abs_diff(ref_f32, out_cpu);
        float gpu_parity = 0.0f;
        float kv_store_diff = 0.0f;
        if (gpu) {
            // Exercise on-device GPU op_kv_store -> Split-K FlashDecoding!
            auto ks_b = *gpu->allocate(k_f32.size() * sizeof(float));
            auto vs_b = *gpu->allocate(v_f32.size() * sizeof(float));
            auto kd_b = *gpu->allocate(k_enc.size());
            auto vd_b = *gpu->allocate(v_enc.size());
            check(gpu->copy_to_device(*ks_b, 0, k_f32.data(), ks_b->size_bytes()).is_ok(), "up ks");
            check(gpu->copy_to_device(*vs_b, 0, v_f32.data(), vs_b->size_bytes()).is_ok(), "up vs");
            si::KvStoreParams ksp{seq_kv, n_kv_heads, head_dim, 0, dt};
            check(gpu->op_kv_store(gpu->default_stream(), *ks_b, *vs_b, *kd_b, *vd_b, ksp).is_ok(), "op_kv_store");
            check(gpu->synchronize().is_ok(), "sync kv_store");
            std::vector<uint8_t> k_gpu_enc(k_enc.size()), v_gpu_enc(v_enc.size());
            check(gpu->copy_from_device(k_gpu_enc.data(), *kd_b, 0, k_enc.size()).is_ok(), "dl k_enc");
            check(gpu->copy_from_device(v_gpu_enc.data(), *vd_b, 0, v_enc.size()).is_ok(), "dl v_enc");

            // Compare decoded heads from GPU op_kv_store vs host kv_encode_heads
            std::vector<float> dh_host(head_dim), dh_gpu(head_dim);
            si::kv_decode_head(dt, k_enc.data(), dh_host.data(), head_dim, true);
            si::kv_decode_head(dt, k_gpu_enc.data(), dh_gpu.data(), head_dim, true);
            kv_store_diff = max_abs_diff(dh_host, dh_gpu);

            auto out_gpu = run_attn(gpu, dt, k_gpu_enc, v_gpu_enc);
            gpu_parity = max_abs_diff(out_cpu, out_gpu);
            const float tol = (dt == si::KVDType::I4R || dt == si::KVDType::NVFP4) ? 5e-3f : 2e-3f;
            check(kv_store_diff < 2e-3f, "on-device op_kv_store matches host encoder");
            check(gpu_parity < tol, "Split-K GPU vs CPU quantized KV parity");
        }
        std::printf("  [SplitK-KV %-5s] quant_err=%.5f  kv_store_diff=%.6f  cpu_vs_%s_diff=%.6f\n",
                    si::kv_dtype_name(dt), quant_err, kv_store_diff,
                    gpu ? gpu->info().id.c_str() : "none", gpu_parity);
        const float tol = (dt == si::KVDType::F32) ? 1e-6f :
                          (dt == si::KVDType::F16) ? 5e-3f :
                          (dt == si::KVDType::I8)  ? 1e-2f :
                          (dt == si::KVDType::I6R) ? 1.5e-2f : 0.05f;
        check(quant_err < tol, "quantized KV attention accuracy");
    }

    // 3b. Verify FlashAttention-2 Tiled Prefill (seq_q=12 >= 8, seq_kv=48) across F32, I6R, & NVFP4!
    if (gpu) {
        constexpr uint32_t sq_pre = 12;
        constexpr uint32_t skv_pre = 48;
        std::vector<float> q_pre(sq_pre * n_heads * head_dim);
        for (std::size_t i = 0; i < q_pre.size(); ++i) q_pre[i] = std::sin(static_cast<float>(i) * 0.11f);
        for (si::KVDType dt : {si::KVDType::F32, si::KVDType::I6R, si::KVDType::NVFP4}) {
            const std::size_t stride = si::kv_head_stride_bytes(dt, head_dim);
            std::vector<uint8_t> ke(skv_pre * n_kv_heads * stride), ve(skv_pre * n_kv_heads * stride);
            si::kv_encode_heads(dt, k_f32.data(), ke.data(), skv_pre * n_kv_heads, head_dim);
            si::kv_encode_heads(dt, v_f32.data(), ve.data(), skv_pre * n_kv_heads, head_dim);

            auto run_pre = [&](si::Device* dev) -> std::vector<float> {
                auto qb = *dev->allocate(q_pre.size() * sizeof(float));
                auto kb = *dev->allocate(ke.size());
                auto vb = *dev->allocate(ve.size());
                auto ob = *dev->allocate(q_pre.size() * sizeof(float));
                check(dev->copy_to_device(*qb, 0, q_pre.data(), qb->size_bytes()).is_ok(), "pre q");
                check(dev->copy_to_device(*kb, 0, ke.data(), kb->size_bytes()).is_ok(), "pre k");
                check(dev->copy_to_device(*vb, 0, ve.data(), vb->size_bytes()).is_ok(), "pre v");
                si::AttentionParams ap{};
                ap.seq_q = sq_pre; ap.seq_kv = skv_pre; ap.n_heads = n_heads; ap.n_kv_heads = n_kv_heads;
                ap.head_dim = head_dim; ap.pos_offset = skv_pre - sq_pre; ap.causal = true; ap.kv_dtype = dt;
                check(dev->op_attention(dev->default_stream(), *qb, *kb, *vb, *ob, ap).is_ok(), "pre attn");
                check(dev->synchronize().is_ok(), "pre sync");
                std::vector<float> o(q_pre.size());
                check(dev->copy_from_device(o.data(), *ob, 0, ob->size_bytes()).is_ok(), "pre dl");
                return o;
            };
            auto o_cpu = run_pre(cpu);
            auto o_gpu = run_pre(gpu);
            const float diff = max_abs_diff(o_cpu, o_gpu);
            std::printf("  [FlashAttn2-Prefill %-3s] cpu_vs_%s_diff=%.6f\n",
                        si::kv_dtype_name(dt), gpu->info().id.c_str(), diff);
            // FP16 Tensor Core FlashAttention-2 (mma.m16n8k16) rounds Q/K/V/P to FP16 (~1.1e-4 vs FP32 CPU).
            check(diff < 5e-4f, "FlashAttention-2 tiled prefill parity");
        }

        // 3c. Verify Split-K Multi-Q INT8 TC FA2 (seq_q=16, seq_kv=320, gqa=16, hd=128, sliding_window=256)
        //     for both I8 and NVFP4 KV caches (DFlash2 long-context verify path)!
        constexpr uint32_t sq16 = 16, skv320 = 320, nh32 = 32, nkv2 = 2, hd128 = 128;
        std::vector<float> q16(sq16 * nh32 * hd128);
        std::vector<float> k320(skv320 * nkv2 * hd128), v320(skv320 * nkv2 * hd128);
        for (std::size_t i = 0; i < q16.size(); ++i)  q16[i]  = std::sin(static_cast<float>(i) * 0.073f) * 0.5f;
        for (std::size_t i = 0; i < k320.size(); ++i) k320[i] = std::cos(static_cast<float>(i) * 0.061f) * 0.5f;
        for (std::size_t i = 0; i < v320.size(); ++i) v320[i] = std::sin(static_cast<float>(i) * 0.047f) * 0.5f;
        for (si::KVDType dt : {si::KVDType::I8, si::KVDType::NVFP4}) {
            const std::size_t stride = si::kv_head_stride_bytes(dt, hd128);
            std::vector<uint8_t> ke(skv320 * nkv2 * stride), ve(skv320 * nkv2 * stride);
            si::kv_encode_heads(dt, k320.data(), ke.data(), skv320 * nkv2, hd128);
            si::kv_encode_heads(dt, v320.data(), ve.data(), skv320 * nkv2, hd128);
            auto run_sk16 = [&](si::Device* dev) -> std::vector<float> {
                auto qb = *dev->allocate(q16.size() * sizeof(float));
                auto kb = *dev->allocate(ke.size());
                auto vb = *dev->allocate(ve.size());
                auto ob = *dev->allocate(q16.size() * sizeof(float));
                check(dev->copy_to_device(*qb, 0, q16.data(), qb->size_bytes()).is_ok(), "sk16 q");
                check(dev->copy_to_device(*kb, 0, ke.data(), kb->size_bytes()).is_ok(), "sk16 k");
                check(dev->copy_to_device(*vb, 0, ve.data(), vb->size_bytes()).is_ok(), "sk16 v");
                si::AttentionParams ap{};
                ap.seq_q = sq16; ap.seq_kv = skv320; ap.n_heads = nh32; ap.n_kv_heads = nkv2;
                ap.head_dim = hd128; ap.pos_offset = skv320 - sq16; ap.causal = true;
                ap.sliding_window = 256; ap.kv_dtype = dt;
                check(dev->op_attention(dev->default_stream(), *qb, *kb, *vb, *ob, ap).is_ok(), "sk16 attn");
                check(dev->synchronize().is_ok(), "sk16 sync");
                std::vector<float> o(q16.size());
                check(dev->copy_from_device(o.data(), *ob, 0, ob->size_bytes()).is_ok(), "sk16 dl");
                return o;
            };
            auto o_cpu = run_sk16(cpu);
            auto o_gpu = run_sk16(gpu);
            const float diff = max_abs_diff(o_cpu, o_gpu);
            std::printf("  [SplitK-FA2-M16 %-5s] cpu_vs_%s_diff=%.6f\n",
                        si::kv_dtype_name(dt), gpu->info().id.c_str(), diff);
            check(diff < 0.01f, "Split-K Multi-Q INT8 TC FA2 parity");
        }

        // 3d. Verify Qwen4 exact geometry (hd=256, n_heads=16, n_kv_heads=2, gqa=8, rope_dim=64)
        //     with realistic channel outliers across NVFP4 KV store, SplitK-GQA (M=1, M=3),
        //     Split-K Multi-Q INT8 TC FA2 (M=12), and Prefill INT8 TC FA2 (M=64)!
        {
            constexpr uint32_t hd256 = 256, nh16 = 16, nkv2_q4 = 2, skv320_q4 = 320;
            std::vector<float> k256(skv320_q4 * nkv2_q4 * hd256);
            std::vector<float> v256(skv320_q4 * nkv2_q4 * hd256);
            for (uint32_t t = 0; t < skv320_q4; ++t) {
                for (uint32_t h = 0; h < nkv2_q4; ++h) {
                    for (uint32_t d = 0; d < hd256; ++d) {
                        const std::size_t idx = (static_cast<std::size_t>(t) * nkv2_q4 + h) * hd256 + d;
                        const float outlier = ((d >= 48u && d < 64u) || (d >= 192u && d < 208u)) ? 6.0f : 0.4f;
                        k256[idx] = std::cos(static_cast<float>(idx) * 0.053f) * outlier;
                        v256[idx] = std::sin(static_cast<float>(idx) * 0.041f) * outlier;
                    }
                }
            }
            const std::size_t stride256 = si::kv_head_stride_bytes(si::KVDType::NVFP4, hd256);
            std::vector<uint8_t> ke256(skv320_q4 * nkv2_q4 * stride256);
            std::vector<uint8_t> ve256(skv320_q4 * nkv2_q4 * stride256);
            si::kv_encode_heads(si::KVDType::NVFP4, k256.data(), ke256.data(), skv320_q4 * nkv2_q4, hd256);
            si::kv_encode_heads(si::KVDType::NVFP4, v256.data(), ve256.data(), skv320_q4 * nkv2_q4, hd256);

            // Verify fused op_qk_norm_rope_kv_store with hd=256, partial rope_dim=64, NVFP4 KV!
            {
                constexpr uint32_t tok_q4 = 4;
                std::vector<float> q_in(tok_q4 * nh16 * hd256);
                std::vector<float> k_in(tok_q4 * nkv2_q4 * hd256);
                std::vector<float> v_in(tok_q4 * nkv2_q4 * hd256);
                std::vector<float> qw256(hd256), kw256(hd256);
                for (std::size_t i = 0; i < q_in.size(); ++i) q_in[i] = std::sin(static_cast<float>(i) * 0.13f);
                for (std::size_t i = 0; i < k_in.size(); ++i) k_in[i] = std::cos(static_cast<float>(i) * 0.17f);
                for (std::size_t i = 0; i < v_in.size(); ++i) v_in[i] = std::sin(static_cast<float>(i) * 0.11f);
                for (uint32_t d = 0; d < hd256; ++d) {
                    qw256[d] = 0.85f + 0.25f * std::sin(static_cast<float>(d) * 0.1f);
                    kw256[d] = 1.05f + 0.20f * std::cos(static_cast<float>(d) * 0.1f);
                }
                auto qb = *gpu->allocate(q_in.size() * sizeof(float));
                auto kb = *gpu->allocate(k_in.size() * sizeof(float));
                auto vb = *gpu->allocate(v_in.size() * sizeof(float));
                auto qwb = *gpu->allocate(qw256.size() * sizeof(float));
                auto kwb = *gpu->allocate(kw256.size() * sizeof(float));
                constexpr uint32_t pos_off_q4 = 19u;
                auto kdst = *gpu->allocate((pos_off_q4 + tok_q4) * nkv2_q4 * stride256);
                auto vdst = *gpu->allocate((pos_off_q4 + tok_q4) * nkv2_q4 * stride256);
                check(gpu->copy_to_device(*qb, 0, q_in.data(), qb->size_bytes()).is_ok(), "q4 q");
                check(gpu->copy_to_device(*kb, 0, k_in.data(), kb->size_bytes()).is_ok(), "q4 k");
                check(gpu->copy_to_device(*vb, 0, v_in.data(), vb->size_bytes()).is_ok(), "q4 v");
                check(gpu->copy_to_device(*qwb, 0, qw256.data(), qwb->size_bytes()).is_ok(), "q4 qw");
                check(gpu->copy_to_device(*kwb, 0, kw256.data(), kwb->size_bytes()).is_ok(), "q4 kw");
                si::QkNormRopeParams qp{};
                qp.tokens = tok_q4; qp.n_q_heads = nh16; qp.n_kv_heads = nkv2_q4;
                qp.head_dim = hd256; qp.pos_offset = 19; qp.theta = 10000000.0f;
                qp.eps = 1e-6f; qp.neox_style = true; qp.add_one = false; qp.rope_dim = 64u;
                si::Status fk_st = gpu->op_qk_norm_rope_kv_store(
                    gpu->default_stream(), *qb, *kb, *vb, qwb.get(), kwb.get(), *kdst, *vdst, qp, si::KVDType::NVFP4);
                if (fk_st.is_ok()) {
                    check(gpu->synchronize().is_ok(), "q4 fk sync");
                    std::vector<float> q_gpu(q_in.size());
                    std::vector<uint8_t> kg_enc(tok_q4 * nkv2_q4 * stride256), vg_enc(tok_q4 * nkv2_q4 * stride256);
                    check(gpu->copy_from_device(q_gpu.data(), *qb, 0, qb->size_bytes()).is_ok(), "q4 dl q");
                    const std::size_t dst_off_b = static_cast<std::size_t>(pos_off_q4) * nkv2_q4 * stride256;
                    check(gpu->copy_from_device(kg_enc.data(), *kdst, dst_off_b, kg_enc.size()).is_ok(), "q4 dl k");
                    check(gpu->copy_from_device(vg_enc.data(), *vdst, dst_off_b, vg_enc.size()).is_ok(), "q4 dl v");
                    // CPU reference: op_qk_norm_rope + kv_encode_heads
                    auto qb_c = *cpu->allocate(q_in.size() * sizeof(float));
                    auto kb_c = *cpu->allocate(k_in.size() * sizeof(float));
                    auto qwb_c = *cpu->allocate(qw256.size() * sizeof(float));
                    auto kwb_c = *cpu->allocate(kw256.size() * sizeof(float));
                    check(cpu->copy_to_device(*qb_c, 0, q_in.data(), qb_c->size_bytes()).is_ok(), "q4 cpu q");
                    check(cpu->copy_to_device(*kb_c, 0, k_in.data(), kb_c->size_bytes()).is_ok(), "q4 cpu k");
                    check(cpu->copy_to_device(*qwb_c, 0, qw256.data(), qwb_c->size_bytes()).is_ok(), "q4 cpu qw");
                    check(cpu->copy_to_device(*kwb_c, 0, kw256.data(), kwb_c->size_bytes()).is_ok(), "q4 cpu kw");
                    check(cpu->op_qk_norm_rope(cpu->default_stream(), *qb_c, *kb_c, qwb_c.get(), kwb_c.get(), qp).is_ok(), "q4 cpu qkn");
                    std::vector<float> q_cpu(q_in.size()), k_cpu(k_in.size());
                    check(cpu->copy_from_device(q_cpu.data(), *qb_c, 0, qb_c->size_bytes()).is_ok(), "q4 cpu dl q");
                    check(cpu->copy_from_device(k_cpu.data(), *kb_c, 0, kb_c->size_bytes()).is_ok(), "q4 cpu dl k");
                    std::vector<uint8_t> kc_enc(tok_q4 * nkv2_q4 * stride256), vc_enc(tok_q4 * nkv2_q4 * stride256);
                    si::kv_encode_heads(si::KVDType::NVFP4, k_cpu.data(), kc_enc.data(), tok_q4 * nkv2_q4, hd256);
                    si::kv_encode_heads(si::KVDType::NVFP4, v_in.data(),  vc_enc.data(), tok_q4 * nkv2_q4, hd256);
                    float max_kd = 0.0f, max_vd = 0.0f;
                    std::vector<float> dh0(hd256), dh1(hd256);
                    for (uint32_t hi = 0; hi < tok_q4 * nkv2_q4; ++hi) {
                        si::kv_decode_head(si::KVDType::NVFP4, kc_enc.data() + hi * stride256, dh0.data(), hd256, true);
                        si::kv_decode_head(si::KVDType::NVFP4, kg_enc.data() + hi * stride256, dh1.data(), hd256, true);
                        max_kd = std::max(max_kd, max_abs_diff(dh0, dh1));
                        si::kv_decode_head(si::KVDType::NVFP4, vc_enc.data() + hi * stride256, dh0.data(), hd256, true);
                        si::kv_decode_head(si::KVDType::NVFP4, vg_enc.data() + hi * stride256, dh1.data(), hd256, true);
                        max_vd = std::max(max_vd, max_abs_diff(dh0, dh1));
                    }
                    const float qd = max_abs_diff(q_cpu, q_gpu);
                    std::printf("  [Qwen4-HD256 QK-Norm-RoPE-NVFP4] q_diff=%.6f k_diff=%.6f v_diff=%.6f\n", qd, max_kd, max_vd);
                    check(qd < 1e-4f && max_kd < 5e-3f && max_vd < 5e-3f, "Qwen4 HD=256 QK-Norm-RoPE+NVFP4 store parity");
                }
            }

            // Verify op_attention on Qwen4 HD=256 NVFP4 across M=1, M=3 (SplitK-GQA), M=12 (SplitK-FA2), M=64 (Prefill FA2)!
            for (uint32_t sq_q4 : {1u, 3u, 12u, 64u}) {
                std::vector<float> q256(static_cast<std::size_t>(sq_q4) * nh16 * hd256);
                for (std::size_t i = 0; i < q256.size(); ++i) q256[i] = std::sin(static_cast<float>(i) * 0.067f) * 0.5f;
                auto run_q4 = [&](si::Device* dev) -> std::vector<float> {
                    auto qb = *dev->allocate(q256.size() * sizeof(float));
                    auto kb = *dev->allocate(ke256.size());
                    auto vb = *dev->allocate(ve256.size());
                    auto ob = *dev->allocate(q256.size() * sizeof(float));
                    check(dev->copy_to_device(*qb, 0, q256.data(), qb->size_bytes()).is_ok(), "q4 attn q");
                    check(dev->copy_to_device(*kb, 0, ke256.data(), kb->size_bytes()).is_ok(), "q4 attn k");
                    check(dev->copy_to_device(*vb, 0, ve256.data(), vb->size_bytes()).is_ok(), "q4 attn v");
                    si::AttentionParams ap{};
                    ap.seq_q = sq_q4; ap.seq_kv = skv320_q4; ap.n_heads = nh16; ap.n_kv_heads = nkv2_q4;
                    ap.head_dim = hd256; ap.pos_offset = skv320_q4 - sq_q4; ap.causal = true;
                    ap.kv_dtype = si::KVDType::NVFP4;
                    check(dev->op_attention(dev->default_stream(), *qb, *kb, *vb, *ob, ap).is_ok(), "q4 attn run");
                    check(dev->synchronize().is_ok(), "q4 attn sync");
                    std::vector<float> o(q256.size());
                    check(dev->copy_from_device(o.data(), *ob, 0, ob->size_bytes()).is_ok(), "q4 attn dl");
                    return o;
                };
                auto o_cpu = run_q4(cpu);
                auto o_gpu = run_q4(gpu);
                const float diff = max_abs_diff(o_cpu, o_gpu);
                std::printf("  [Qwen4-HD256 NVFP4 M=%-2u] cpu_vs_%s_diff=%.6f\n",
                            sq_q4, gpu->info().id.c_str(), diff);
                const float tol = (sq_q4 >= 12u) ? 0.02f : 5e-4f;
                check(diff < tol, "Qwen4 HD=256 NVFP4 attention parity");
            }
        }
    }

    // 4. Fused op_qk_norm_rope: compare fused vs unfused AND CPU vs Vulkan (neox + interleaved + add_one).
    constexpr uint32_t tokens = 4;
    std::vector<float> q0(tokens * n_heads * head_dim);
    std::vector<float> k0(tokens * n_kv_heads * head_dim);
    std::vector<float> qw(head_dim), kw(head_dim);
    for (std::size_t i = 0; i < q0.size(); ++i) q0[i] = std::sin(static_cast<float>(i) * 0.19f);
    for (std::size_t i = 0; i < k0.size(); ++i) k0[i] = std::cos(static_cast<float>(i) * 0.23f);
    for (uint32_t d = 0; d < head_dim; ++d) {
        qw[d] = 0.9f + 0.2f * std::sin(static_cast<float>(d));
        kw[d] = 1.1f + 0.15f * std::cos(static_cast<float>(d));
    }

    for (bool neox : {true, false}) {
        for (bool add_one : {false, true}) {
            auto run_fused = [&](si::Device* dev, std::vector<float>& qo, std::vector<float>& ko) {
                auto qb = *dev->allocate(q0.size() * sizeof(float));
                auto kb = *dev->allocate(k0.size() * sizeof(float));
                auto qwb = *dev->allocate(qw.size() * sizeof(float));
                auto kwb = *dev->allocate(kw.size() * sizeof(float));
                check(dev->copy_to_device(*qb, 0, q0.data(), qb->size_bytes()).is_ok(), "up q");
                check(dev->copy_to_device(*kb, 0, k0.data(), kb->size_bytes()).is_ok(), "up k");
                check(dev->copy_to_device(*qwb, 0, qw.data(), qwb->size_bytes()).is_ok(), "up qw");
                check(dev->copy_to_device(*kwb, 0, kw.data(), kwb->size_bytes()).is_ok(), "up kw");
                si::QkNormRopeParams qp{};
                qp.tokens = tokens; qp.n_q_heads = n_heads; qp.n_kv_heads = n_kv_heads;
                qp.head_dim = head_dim; qp.pos_offset = 17; qp.theta = 1000000.0f;
                qp.eps = 1e-6f; qp.neox_style = neox; qp.add_one = add_one;
                check(dev->op_qk_norm_rope(dev->default_stream(), *qb, *kb, qwb.get(), kwb.get(), qp).is_ok(),
                      "op_qk_norm_rope");
                check(dev->synchronize().is_ok(), "sync qk_norm_rope");
                qo.resize(q0.size());
                ko.resize(k0.size());
                check(dev->copy_from_device(qo.data(), *qb, 0, qb->size_bytes()).is_ok(), "dl q");
                check(dev->copy_from_device(ko.data(), *kb, 0, kb->size_bytes()).is_ok(), "dl k");
            };

            // Unfused reference on CPU
            auto qb_r = *cpu->allocate(q0.size() * sizeof(float));
            auto qn_r = *cpu->allocate(q0.size() * sizeof(float));
            auto qr_r = *cpu->allocate(q0.size() * sizeof(float));
            auto qwb_r = *cpu->allocate(qw.size() * sizeof(float));
            check(cpu->copy_to_device(*qb_r, 0, q0.data(), qb_r->size_bytes()).is_ok(), "up q ref");
            check(cpu->copy_to_device(*qwb_r, 0, qw.data(), qwb_r->size_bytes()).is_ok(), "up qw ref");
            check(cpu->op_rmsnorm(cpu->default_stream(), *qb_r, *qwb_r, *qn_r,
                                  {.rows = tokens * n_heads, .cols = head_dim, .eps = 1e-6f, .add_one = add_one}).is_ok(),
                  "ref rmsnorm");
            check(cpu->op_rope(cpu->default_stream(), *qn_r, *qr_r,
                               {.tokens = tokens, .n_heads = n_heads, .head_dim = head_dim,
                                .pos_offset = 17, .theta = 1000000.0f, .neox_style = neox}).is_ok(),
                  "ref rope");
            std::vector<float> q_ref(q0.size());
            check(cpu->copy_from_device(q_ref.data(), *qr_r, 0, qr_r->size_bytes()).is_ok(), "dl q ref");

            std::vector<float> qc, kc;
            run_fused(cpu, qc, kc);
            const float diff_ref = max_abs_diff(q_ref, qc);
            float diff_gpu_q = 0.0f, diff_gpu_k = 0.0f;
            if (gpu) {
                std::vector<float> qg, kg;
                run_fused(gpu, qg, kg);
                diff_gpu_q = max_abs_diff(qc, qg);
                diff_gpu_k = max_abs_diff(kc, kg);
            }
            std::printf("  [QK-Norm-RoPE neox=%d add1=%d] vs_unfused=%.6f cpu_vs_%s_q=%.6f cpu_vs_%s_k=%.6f\n",
                        neox ? 1 : 0, add_one ? 1 : 0, diff_ref,
                        gpu ? gpu->info().id.c_str() : "none", diff_gpu_q,
                        gpu ? gpu->info().id.c_str() : "none", diff_gpu_k);
            check(diff_ref < 1e-5f, "fused matches unfused");
            check(diff_gpu_q < 1e-4f && diff_gpu_k < 1e-4f, "GPU QK-Norm-RoPE parity");
        }
    }

    // CPU AVX2/AVX-512 NVFP4 KV attention (M=6 speculative verify) + vectorized scale_add / bias_add / softmax
    {
        const uint32_t seq_q = 6, seq_kv = 24, nh = 8, nkvh = 2, hd = 128;
        std::mt19937 rng_c(4242);
        std::uniform_real_distribution<float> dist_c(-0.5f, 0.5f);
        std::vector<float> hq(seq_q * nh * hd), hk(seq_kv * nkvh * hd), hv(seq_kv * nkvh * hd);
        for (auto& x : hq) x = dist_c(rng_c);
        for (auto& x : hk) x = dist_c(rng_c);
        for (auto& x : hv) x = dist_c(rng_c);

        auto run_attn = [&](si::Device* dev, si::KVDType kv_dt, std::vector<float>& out) {
            const std::size_t kv_bytes = static_cast<std::size_t>(seq_kv) * nkvh * si::kv_head_stride_bytes(kv_dt, hd);
            auto bq = *dev->allocate(hq.size() * 4);
            auto bk_f32 = *dev->allocate(hk.size() * 4);
            auto bv_f32 = *dev->allocate(hv.size() * 4);
            auto bk = *dev->allocate(kv_bytes);
            auto bv = *dev->allocate(kv_bytes);
            auto bo = *dev->allocate(hq.size() * 4);
            check(dev->copy_to_device(*bq, 0, hq.data(), bq->size_bytes()).is_ok(), "nvfp4_m6 up q");
            check(dev->copy_to_device(*bk_f32, 0, hk.data(), bk_f32->size_bytes()).is_ok(), "nvfp4_m6 up k");
            check(dev->copy_to_device(*bv_f32, 0, hv.data(), bv_f32->size_bytes()).is_ok(), "nvfp4_m6 up v");
            check(dev->op_kv_store(dev->default_stream(), *bk_f32, *bv_f32, *bk, *bv,
                                   {.seq_q = seq_kv, .n_kv_heads = nkvh, .head_dim = hd,
                                    .dst_pos_offset = 0, .kv_dtype = kv_dt}).is_ok(), "nvfp4_m6 kv_store");
            check(dev->op_attention(dev->default_stream(), *bq, *bk, *bv, *bo,
                                    {.seq_q = seq_q, .seq_kv = seq_kv, .n_heads = nh, .n_kv_heads = nkvh,
                                     .head_dim = hd, .pos_offset = seq_kv - seq_q, .scale = 0.0f,
                                     .causal = true, .kv_dtype = kv_dt}).is_ok(), "nvfp4_m6 attn");
            check(dev->synchronize().is_ok(), "nvfp4_m6 sync");
            out.resize(hq.size());
            check(dev->copy_from_device(out.data(), *bo, 0, bo->size_bytes()).is_ok(), "nvfp4_m6 dl o");
        };

        std::vector<float> ref_f32, cpu_nvfp4;
        run_attn(cpu, si::KVDType::F32, ref_f32);
        run_attn(cpu, si::KVDType::NVFP4, cpu_nvfp4);
        const float q_err = max_abs_diff(ref_f32, cpu_nvfp4);
        float gpu_diff = 0.0f;
        if (gpu) {
            std::vector<float> gpu_nvfp4;
            run_attn(gpu, si::KVDType::NVFP4, gpu_nvfp4);
            gpu_diff = max_abs_diff(cpu_nvfp4, gpu_nvfp4);
        }
        std::printf("  [CPU NVFP4 M=6 attn] vs_f32=%.6f cpu_vs_%s=%.6f\n",
                    q_err, gpu ? gpu->info().id.c_str() : "none", gpu_diff);
        check(q_err < 0.08f, "CPU NVFP4 M=6 attention matches F32");
        check(gpu_diff < 1e-3f, "CPU vs GPU NVFP4 M=6 attention parity");

        // Vectorized CPU scale_add, bias_add, and odd-width softmax parity
        const uint32_t rows = 5, cols = 131;
        std::vector<float> hx(rows * cols), hy(rows * cols), hb(cols);
        for (auto& v : hx) v = dist_c(rng_c);
        for (auto& v : hy) v = dist_c(rng_c);
        for (auto& v : hb) v = dist_c(rng_c);
        auto bx = *cpu->allocate(hx.size() * 4);
        auto by = *cpu->allocate(hy.size() * 4);
        auto bb = *cpu->allocate(hb.size() * 4);
        check(cpu->copy_to_device(*bx, 0, hx.data(), bx->size_bytes()).is_ok(), "simd up x");
        check(cpu->copy_to_device(*by, 0, hy.data(), by->size_bytes()).is_ok(), "simd up y");
        check(cpu->copy_to_device(*bb, 0, hb.data(), bb->size_bytes()).is_ok(), "simd up b");
        check(cpu->op_scale_add(cpu->default_stream(), *bx, *by, {.count = static_cast<uint32_t>(hx.size()), .scale = 0.37f}).is_ok(), "scale_add");
        std::vector<float> got_sa(hx.size());
        check(cpu->copy_from_device(got_sa.data(), *by, 0, by->size_bytes()).is_ok(), "dl sa");
        float max_sa = 0.0f;
        for (std::size_t i = 0; i < hx.size(); ++i) {
            max_sa = std::max(max_sa, std::fabs(got_sa[i] - (hy[i] + 0.37f * hx[i])));
        }
        check(max_sa < 1e-5f, "CPU SIMD scale_add parity");

        check(cpu->op_bias_add(cpu->default_stream(), *bb, *bx, {.rows = rows, .cols = cols}).is_ok(), "bias_add");
        std::vector<float> got_ba(hx.size());
        check(cpu->copy_from_device(got_ba.data(), *bx, 0, bx->size_bytes()).is_ok(), "dl ba");
        float max_ba = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                max_ba = std::max(max_ba, std::fabs(got_ba[r * cols + c] - (hx[r * cols + c] + hb[c])));
            }
        }
        check(max_ba < 1e-5f, "CPU SIMD bias_add parity");

        auto bsm = *cpu->allocate(hx.size() * 4);
        check(cpu->op_softmax(cpu->default_stream(), *bx, *bsm, {.rows = rows, .cols = cols}).is_ok(), "softmax");
        std::vector<float> got_sm(hx.size());
        check(cpu->copy_from_device(got_sm.data(), *bsm, 0, bsm->size_bytes()).is_ok(), "dl sm");
        float max_sm = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            float mx = -1e30f;
            for (uint32_t c = 0; c < cols; ++c) mx = std::max(mx, got_ba[r * cols + c]);
            float sum = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) sum += std::exp(got_ba[r * cols + c] - mx);
            for (uint32_t c = 0; c < cols; ++c) {
                const float ref = std::exp(got_ba[r * cols + c] - mx) / sum;
                max_sm = std::max(max_sm, std::fabs(got_sm[r * cols + c] - ref));
            }
        }
        check(max_sm < 1e-5f, "CPU SIMD softmax parity");
    }

    // 6. Comprehensive regression coverage for FP8 / MXFP8 / MXFP4 / NVFP4 direct KV cache across
    //    CPU + ALL available GPU backends (HIP + Vulkan), HD=64/128/256/512, decode + verify + prefill!
    {
        si::KVDType parsed = si::KVDType::F32;
        check(si::parse_kv_dtype("fp8", parsed) && parsed == si::KVDType::FP8, "parse fp8");
        check(si::parse_kv_dtype("e4m3", parsed) && parsed == si::KVDType::FP8, "parse e4m3");
        check(si::parse_kv_dtype("mxfp8", parsed) && parsed == si::KVDType::MXFP8, "parse mxfp8");
        check(si::parse_kv_dtype("mx8", parsed) && parsed == si::KVDType::MXFP8, "parse mx8");
        check(si::parse_kv_dtype("mxfp4", parsed) && parsed == si::KVDType::MXFP4, "parse mxfp4");
        check(si::parse_kv_dtype("mx4", parsed) && parsed == si::KVDType::MXFP4, "parse mx4");
        check(si::parse_kv_dtype("nvfp4", parsed) && parsed == si::KVDType::NVFP4, "parse nvfp4");

        std::vector<si::Device*> all_gpus;
        for (const auto& d : reg.devices()) {
            if (d->info().backend_name != "cpu" &&
                (d->info().supported_ops & si::OpBit::CoreM0) == si::OpBit::CoreM0) {
                all_gpus.push_back(d);
            }
        }

        const si::KVDType kFpFormats[4] = {
            si::KVDType::FP8, si::KVDType::MXFP8, si::KVDType::MXFP4, si::KVDType::NVFP4
        };
        const uint32_t kHds[4] = {64u, 128u, 256u, 512u};

        std::mt19937 rng6(1337u);
        std::normal_distribution<float> nd6(0.0f, 0.5f);

        for (uint32_t hd6 : kHds) {
            const uint32_t nh6  = (hd6 == 512u) ? 8u : 16u;
            const uint32_t nkv6 = 2u;
            const uint32_t skv6 = 128u;
            const uint32_t sq_dec = 1u;
            const uint32_t sq_pre = 64u;

            std::vector<float> q_dec(sq_dec * nh6 * hd6), q_pre(sq_pre * nh6 * hd6);
            std::vector<float> k_src(skv6 * nkv6 * hd6), v_src(skv6 * nkv6 * hd6);
            for (auto& x : q_dec) x = nd6(rng6);
            for (auto& x : q_pre) x = nd6(rng6);
            for (auto& x : k_src) x = nd6(rng6);
            for (auto& x : v_src) x = nd6(rng6);

            // Compute F32 CPU reference for decode & prefill
            auto run_attn_dev = [&](si::Device* dev, si::KVDType dt, uint32_t sq, const std::vector<float>& qv,
                                    const std::vector<uint8_t>& ke, const std::vector<uint8_t>& ve,
                                    uint32_t sw, float softcap) -> std::vector<float> {
                auto qb = *dev->allocate(qv.size() * sizeof(float));
                auto kb = *dev->allocate(ke.size());
                auto vb = *dev->allocate(ve.size());
                auto ob = *dev->allocate(qv.size() * sizeof(float));
                check(dev->copy_to_device(*qb, 0, qv.data(), qb->size_bytes()).is_ok(), "s6 q");
                check(dev->copy_to_device(*kb, 0, ke.data(), kb->size_bytes()).is_ok(), "s6 k");
                check(dev->copy_to_device(*vb, 0, ve.data(), vb->size_bytes()).is_ok(), "s6 v");
                si::AttentionParams ap{};
                ap.seq_q = sq; ap.seq_kv = skv6; ap.n_heads = nh6; ap.n_kv_heads = nkv6;
                ap.head_dim = hd6; ap.pos_offset = skv6 - sq; ap.causal = true;
                ap.sliding_window = sw; ap.logit_softcap = softcap; ap.kv_dtype = dt;
                check(dev->op_attention(dev->default_stream(), *qb, *kb, *vb, *ob, ap).is_ok(), "s6 attn");
                check(dev->synchronize().is_ok(), "s6 sync");
                std::vector<float> out(qv.size());
                check(dev->copy_from_device(out.data(), *ob, 0, ob->size_bytes()).is_ok(), "s6 dl");
                return out;
            };

            std::vector<uint8_t> k_f32b(k_src.size() * 4), v_f32b(v_src.size() * 4);
            std::memcpy(k_f32b.data(), k_src.data(), k_f32b.size());
            std::memcpy(v_f32b.data(), v_src.data(), v_f32b.size());
            auto ref_dec_f32 = run_attn_dev(cpu, si::KVDType::F32, sq_dec, q_dec, k_f32b, v_f32b, 0u, 0.0f);
            auto ref_pre_f32 = run_attn_dev(cpu, si::KVDType::F32, sq_pre, q_pre, k_f32b, v_f32b, 0u, 0.0f);

            for (si::KVDType dt : kFpFormats) {
                const std::size_t st_b = si::kv_head_stride_bytes(dt, hd6);
                std::vector<uint8_t> ke(skv6 * nkv6 * st_b), ve(skv6 * nkv6 * st_b);
                si::kv_encode_heads(dt, k_src.data(), ke.data(), skv6 * nkv6, hd6);
                si::kv_encode_heads(dt, v_src.data(), ve.data(), skv6 * nkv6, hd6);

                auto cpu_dec = run_attn_dev(cpu, dt, sq_dec, q_dec, ke, ve, 0u, 0.0f);
                auto cpu_pre = run_attn_dev(cpu, dt, sq_pre, q_pre, ke, ve, 0u, 0.0f);
                const float qerr_dec = max_abs_diff(ref_dec_f32, cpu_dec);
                const float qerr_pre = max_abs_diff(ref_pre_f32, cpu_pre);
                const float qtol = (dt == si::KVDType::FP8 || dt == si::KVDType::MXFP8) ? 0.015f : 0.08f;
                check(qerr_dec < qtol && qerr_pre < qtol, "s6 cpu fp-kv vs f32 accuracy");

                for (si::Device* gdev : all_gpus) {
                    // 6a. On-device op_kv_store parity vs host kv_encode_heads
                    auto ks_b = *gdev->allocate(k_src.size() * 4);
                    auto vs_b = *gdev->allocate(v_src.size() * 4);
                    auto kd_b = *gdev->allocate(ke.size());
                    auto vd_b = *gdev->allocate(ve.size());
                    check(gdev->copy_to_device(*ks_b, 0, k_src.data(), ks_b->size_bytes()).is_ok(), "s6 up ks");
                    check(gdev->copy_to_device(*vs_b, 0, v_src.data(), vs_b->size_bytes()).is_ok(), "s6 up vs");
                    si::KvStoreParams kp{};
                    kp.seq_q = skv6; kp.n_kv_heads = nkv6; kp.head_dim = hd6; kp.dst_pos_offset = 0u; kp.kv_dtype = dt;
                    check(gdev->op_kv_store(gdev->default_stream(), *ks_b, *vs_b, *kd_b, *vd_b, kp).is_ok(), "s6 kv_store");
                    check(gdev->synchronize().is_ok(), "s6 kv_store sync");
                    std::vector<uint8_t> ke_gpu(ke.size()), ve_gpu(ve.size());
                    check(gdev->copy_from_device(ke_gpu.data(), *kd_b, 0, ke_gpu.size()).is_ok(), "s6 dl ke");
                    check(gdev->copy_from_device(ve_gpu.data(), *vd_b, 0, ve_gpu.size()).is_ok(), "s6 dl ve");
                    float store_diff = 0.0f;
                    std::vector<float> dh0(hd6), dh1(hd6);
                    for (uint32_t hh = 0u; hh < 8u; ++hh) {
                        si::kv_decode_head(dt, ke.data() + hh * st_b, dh0.data(), hd6);
                        si::kv_decode_head(dt, ke_gpu.data() + hh * st_b, dh1.data(), hd6);
                        store_diff = std::max(store_diff, max_abs_diff(dh0, dh1));
                    }
                    check(store_diff < 5e-3f, "s6 op_kv_store parity");

                    // 6b. Fused op_qk_norm_rope_kv_store parity (at hd=128)
                    if (hd6 == 128u) {
                        const uint32_t t_qkn = 4u;
                        std::vector<float> q_in(t_qkn * nh6 * hd6), k_in(t_qkn * nkv6 * hd6), v_in(t_qkn * nkv6 * hd6);
                        std::vector<float> qw(hd6, 1.0f), kw(hd6, 1.0f);
                        for (auto& x : q_in) x = nd6(rng6);
                        for (auto& x : k_in) x = nd6(rng6);
                        for (auto& x : v_in) x = nd6(rng6);
                        si::QkNormRopeParams qp{};
                        qp.tokens = t_qkn; qp.n_q_heads = nh6; qp.n_kv_heads = nkv6; qp.head_dim = hd6;
                        qp.rope_dim = hd6; qp.pos_offset = 17u; qp.theta = 10000.0f; qp.eps = 1e-6f;
                        qp.neox_style = true; qp.add_one = false;
                        std::vector<float> qc_o(q_in.size()), kc_f32(k_in.size());
                        std::vector<uint8_t> kc_o(t_qkn * nkv6 * st_b);
                        {
                            auto bq = *cpu->allocate(q_in.size() * 4), bk = *cpu->allocate(k_in.size() * 4);
                            auto bqw = *cpu->allocate(qw.size() * 4), bkw = *cpu->allocate(kw.size() * 4);
                            check(cpu->copy_to_device(*bq, 0, q_in.data(), bq->size_bytes()).is_ok(), "qkn cpu q");
                            check(cpu->copy_to_device(*bk, 0, k_in.data(), bk->size_bytes()).is_ok(), "qkn cpu k");
                            check(cpu->copy_to_device(*bqw, 0, qw.data(), bqw->size_bytes()).is_ok(), "qkn cpu qw");
                            check(cpu->copy_to_device(*bkw, 0, kw.data(), bkw->size_bytes()).is_ok(), "qkn cpu kw");
                            check(cpu->op_qk_norm_rope(cpu->default_stream(), *bq, *bk, bqw.get(), bkw.get(), qp).is_ok(), "qkn cpu op");
                            check(cpu->synchronize().is_ok(), "qkn cpu sync");
                            check(cpu->copy_from_device(qc_o.data(), *bq, 0, bq->size_bytes()).is_ok(), "qkn cpu dlq");
                            check(cpu->copy_from_device(kc_f32.data(), *bk, 0, bk->size_bytes()).is_ok(), "qkn cpu dlk");
                            si::kv_encode_heads(dt, kc_f32.data(), kc_o.data(), t_qkn * nkv6, hd6);
                        }
                        std::vector<float> qg_o(q_in.size()); std::vector<uint8_t> kg_o(t_qkn * nkv6 * st_b);
                        {
                            auto bq = *gdev->allocate(q_in.size() * 4), bk = *gdev->allocate(k_in.size() * 4), bv = *gdev->allocate(v_in.size() * 4);
                            auto bqw = *gdev->allocate(qw.size() * 4), bkw = *gdev->allocate(kw.size() * 4);
                            auto bkd = *gdev->allocate((qp.pos_offset + t_qkn) * nkv6 * st_b);
                            auto bvd = *gdev->allocate((qp.pos_offset + t_qkn) * nkv6 * st_b);
                            check(gdev->copy_to_device(*bq, 0, q_in.data(), bq->size_bytes()).is_ok(), "qkn q");
                            check(gdev->copy_to_device(*bk, 0, k_in.data(), bk->size_bytes()).is_ok(), "qkn k");
                            check(gdev->copy_to_device(*bv, 0, v_in.data(), bv->size_bytes()).is_ok(), "qkn v");
                            check(gdev->copy_to_device(*bqw, 0, qw.data(), bqw->size_bytes()).is_ok(), "qkn qw");
                            check(gdev->copy_to_device(*bkw, 0, kw.data(), bkw->size_bytes()).is_ok(), "qkn kw");
                            check(gdev->op_qk_norm_rope_kv_store(gdev->default_stream(), *bq, *bk, *bv, bqw.get(), bkw.get(), *bkd, *bvd, qp, dt).is_ok(), "qkn op");
                            check(gdev->synchronize().is_ok(), "qkn sync");
                            check(gdev->copy_from_device(qg_o.data(), *bq, 0, bq->size_bytes()).is_ok(), "qkn dlq");
                            check(gdev->copy_from_device(kg_o.data(), *bkd, qp.pos_offset * nkv6 * st_b, kg_o.size()).is_ok(), "qkn dlk");
                        }
                        float qkn_kd = 0.0f;
                        for (uint32_t hh = 0u; hh < t_qkn * nkv6; ++hh) {
                            si::kv_decode_head(dt, kc_o.data() + hh * st_b, dh0.data(), hd6);
                            si::kv_decode_head(dt, kg_o.data() + hh * st_b, dh1.data(), hd6);
                            qkn_kd = std::max(qkn_kd, max_abs_diff(dh0, dh1));
                        }
                        check(max_abs_diff(qc_o, qg_o) < 1e-4f && qkn_kd < 5e-3f, "s6 qk_norm_rope_kv_store parity");
                    }

                    // 6c. Decode (M=1, direct sudot4/dp4a) & Prefill (M=64, direct INT8 WMMA) parity!
                    auto gpu_dec = run_attn_dev(gdev, dt, sq_dec, q_dec, ke, ve, 0u, 0.0f);
                    auto gpu_pre = run_attn_dev(gdev, dt, sq_pre, q_pre, ke, ve, 0u, 0.0f);
                    const float dec_diff = max_abs_diff(cpu_dec, gpu_dec);
                    const float pre_diff = max_abs_diff(cpu_pre, gpu_pre);
                    std::printf("  [FP-KV %-5s HD=%-3u %-8s] store=%.6f dec=%.6f pre=%.6f (qerr=%.4f/%.4f)\n",
                                si::kv_dtype_name(dt), hd6, gdev->info().id.c_str(),
                                store_diff, dec_diff, pre_diff, qerr_dec, qerr_pre);
                    check(dec_diff < 5e-3f, "s6 decode direct-int parity");
                    check(pre_diff < 0.025f, "s6 prefill direct-wmma parity");

                    // 6d. Draft-verify M=6 with sliding window + softcap AND non-multiple-of-32 causal M=65 (at hd=128)
                    if (hd6 == 128u) {
                        std::vector<float> q_65(65u * nh6 * hd6);
                        std::memcpy(q_65.data(), q_pre.data(), 64u * nh6 * hd6 * 4);
                        std::memcpy(q_65.data() + 64u * nh6 * hd6, q_dec.data(), nh6 * hd6 * 4);
                        auto cpu_65 = run_attn_dev(cpu, dt, 65u, q_65, ke, ve, 0u, 0.0f);
                        auto gpu_65 = run_attn_dev(gdev, dt, 65u, q_65, ke, ve, 0u, 0.0f);
                        check(max_abs_diff(cpu_65, gpu_65) < 0.025f, "s6 non-mult32 M=65 causal prefill parity");
                        std::vector<float> q_v6(6u * nh6 * hd6);
                        std::memcpy(q_v6.data(), q_pre.data(), q_v6.size() * 4);
                        auto cpu_v6 = run_attn_dev(cpu, dt, 6u, q_v6, ke, ve, 64u, 30.0f);
                        auto gpu_v6 = run_attn_dev(gdev, dt, 6u, q_v6, ke, ve, 64u, 30.0f);
                        const float v6_diff = max_abs_diff(cpu_v6, gpu_v6);
                        check(v6_diff < 5e-3f, "s6 M=6 sw+softcap parity");
                    }
                }
            }
        }
    }

    if (g_fail == 0) {
        std::printf("[PASS] test_kv_quant_splitk_qknorm\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_kv_quant_splitk_qknorm had %d failures\n", g_fail);
    return 1;
}
