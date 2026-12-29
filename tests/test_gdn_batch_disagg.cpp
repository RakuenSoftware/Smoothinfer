#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/batch_scheduler.h"
#include "runtime/disagg.h"
#include "runtime/gdn.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

// Builds a deterministic synthetic tiny transformer archive for batching & disagg parity tests.
struct SyntheticModelData {
    si::ModelArchive ar;
    std::vector<std::vector<float>> storage;

    void add_f32(const std::string& name, std::vector<int64_t> shape, float scale, uint32_t seed) {
        int64_t numel = 1;
        for (int64_t d : shape) numel *= d;
        storage.emplace_back(static_cast<std::size_t>(numel));
        auto& v = storage.back();
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = std::sin(static_cast<float>(i * 13 + seed * 7 + 1) * 0.17f) * scale;
        }
        si::WeightTensor t;
        t.name = name;
        t.dtype = si::DType::F32;
        t.shape = std::move(shape);
        t.data = v.data();
        t.nbytes = v.size() * sizeof(float);
        ar.tensors[name] = t;
    }
};

std::unique_ptr<SyntheticModelData> make_tiny_model() {
    auto d = std::make_unique<SyntheticModelData>();
    auto& c = d->ar.config;
    c.arch = "llama";
    c.num_layers = 2;
    c.hidden_size = 64;
    c.intermediate_size = 128;
    c.num_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 16;
    c.vocab_size = 64;
    c.max_seq_len = 256;
    c.rms_norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.bos_token_id = 1;
    c.eos_token_id = 2;

    d->ar.tokenizer.vocab.resize(c.vocab_size);
    for (uint32_t i = 0; i < c.vocab_size; ++i) {
        d->ar.tokenizer.vocab[i] = "t" + std::to_string(i) + " ";
    }
    d->ar.tokenizer.bos_id = 1;
    d->ar.tokenizer.eos_id = 2;

    const uint32_t H = c.hidden_size;
    const uint32_t FF = c.intermediate_size;
    const uint32_t KV = c.num_kv_heads * c.head_dim;

    d->add_f32("token_embd.weight", {c.vocab_size, H}, 0.25f, 1);
    d->add_f32("output_norm.weight", {H}, 0.1f, 2);
    for (float& x : d->storage.back()) x += 1.0f;
    d->add_f32("output.weight", {c.vocab_size, H}, 0.2f, 3);

    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        d->add_f32(p + "attn_norm.weight", {H}, 0.05f, 10 + l);
        for (float& x : d->storage.back()) x += 1.0f;
        d->add_f32(p + "attn_q.weight", {H, H}, 0.12f, 20 + l);
        d->add_f32(p + "attn_k.weight", {KV, H}, 0.12f, 30 + l);
        d->add_f32(p + "attn_v.weight", {KV, H}, 0.12f, 40 + l);
        d->add_f32(p + "attn_output.weight", {H, H}, 0.12f, 50 + l);
        d->add_f32(p + "ffn_norm.weight", {H}, 0.05f, 60 + l);
        for (float& x : d->storage.back()) x += 1.0f;
        d->add_f32(p + "ffn_gate.weight", {FF, H}, 0.10f, 70 + l);
        d->add_f32(p + "ffn_up.weight", {FF, H}, 0.10f, 80 + l);
        d->add_f32(p + "ffn_down.weight", {H, FF}, 0.10f, 90 + l);
    }
    return d;
}

} // namespace

int main() {
    // 1. Chunked WY-Representation Parallel GDN vs Exact Sequential GDN Parity
    {
        constexpr uint32_t T = 96;
        constexpr uint32_t nk = 2, nv = 4, hk = 16, hv = 16, W = 4;
        constexpr uint32_t conv_d = 2 * nk * hk + nv * hv;

        std::vector<float> qkv(T * conv_d), cw(conv_d * W), cb(conv_d);
        std::vector<float> alpha(T * nv), a_log(nv), dt_bias(nv), beta(T * nv);
        std::vector<float> z(T * nv * hv), nw(hv);

        for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.6f;
        for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.25f;
        for (std::size_t i = 0; i < cb.size(); ++i) cb[i] = std::sin(static_cast<float>(i) * 0.21f) * 0.1f;
        for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = -0.5f + 0.4f * std::sin(static_cast<float>(i) * 0.31f);
        for (uint32_t h = 0; h < nv; ++h) {
            a_log[h] = -0.8f + 0.2f * static_cast<float>(h);
            dt_bias[h] = 0.1f * static_cast<float>(h);
        }
        for (std::size_t i = 0; i < beta.size(); ++i) beta[i] = -0.3f + 0.5f * std::cos(static_cast<float>(i) * 0.19f);
        for (std::size_t i = 0; i < z.size(); ++i) z[i] = std::sin(static_cast<float>(i) * 0.09f);
        for (uint32_t d = 0; d < hv; ++d) nw[d] = 0.9f + 0.2f * std::cos(static_cast<float>(d));

        si::GdnStepInputs in{};
        in.seq_len = T;
        in.qkv = qkv.data();
        in.conv_weight = cw.data();
        in.conv_bias = cb.data();
        in.alpha = alpha.data();
        in.a_log = a_log.data();
        in.dt_bias = dt_bias.data();
        in.beta_in = beta.data();
        in.z_gate = z.data();
        in.norm_weight = nw.data();

        // Seed non-zero initial state to verify inter-chunk & initial-state propagation!
        si::GdnLayerState st_seq, st_c32, st_c64;
        st_seq.init(conv_d, W, nk, nv, hk, hv);
        for (std::size_t i = 0; i < st_seq.conv_state.size(); ++i) st_seq.conv_state[i] = 0.1f * std::sin(static_cast<float>(i));
        for (std::size_t i = 0; i < st_seq.ssm_state.size(); ++i) st_seq.ssm_state[i] = 0.05f * std::cos(static_cast<float>(i));
        st_c32 = st_seq;
        st_c64 = st_seq;

        std::vector<float> out_seq(T * nv * hv), out_c32(T * nv * hv), out_c64(T * nv * hv);
        si::gdn_step_sequential_f32(st_seq, in, out_seq.data());
        si::gdn_prefill_chunked_f32(st_c32, in, out_c32.data(), 32);
        si::gdn_prefill_chunked_f32(st_c64, in, out_c64.data(), 64);

        const float diff_o32 = max_abs_diff(out_seq, out_c32);
        const float diff_s32 = max_abs_diff(st_seq.ssm_state, st_c32.ssm_state);
        const float diff_c32 = max_abs_diff(st_seq.conv_state, st_c32.conv_state);
        const float diff_o64 = max_abs_diff(out_seq, out_c64);
        const float diff_s64 = max_abs_diff(st_seq.ssm_state, st_c64.ssm_state);

        std::printf("  [GDN Chunked WY] C=32 out=%.6f ssm=%.6f conv=%.6f | C=64 out=%.6f ssm=%.6f\n",
                    diff_o32, diff_s32, diff_c32, diff_o64, diff_s64);
        check(diff_o32 < 1e-4f && diff_s32 < 1e-4f && diff_c32 < 1e-6f, "GDN chunk=32 exact parity vs sequential");
        check(diff_o64 < 1e-4f && diff_s64 < 1e-4f, "GDN chunk=64 exact parity vs sequential");
    }

    si::DeviceRegistry reg;
    check(reg.discover().is_ok(), "DeviceRegistry::discover");
    si::Device* cpu = reg.find_device("cpu:0");
    si::Device* cuda = reg.find_device("cuda:0");
    si::Device* hip = reg.find_device("hip:0");
    si::Device* vk = reg.find_device("vulkan:0");
    si::Device* xpu = reg.find_device("xpu:1") ? reg.find_device("xpu:1") : reg.find_device("xpu:0");
    si::Device* accel = cuda ? cuda : (hip ? hip : (vk ? vk : (xpu ? xpu : cpu)));
    check(cpu != nullptr, "cpu:0 present");

    auto tiny = make_tiny_model();
    auto cpu_plan = si::PlacementPlanner::plan(tiny->ar.config, {cpu});
    auto acc_plan = si::PlacementPlanner::plan(tiny->ar.config, {accel});
    check(static_cast<bool>(cpu_plan) && static_cast<bool>(acc_plan), "plans created");

    // 2. Continuous Multi-Request Batching Scheduler: 3 concurrent interleaved prompts with chunked prefill!
    {
        auto m_ref = si::TransformerModel::load(tiny->ar, *cpu_plan, 128, si::KVDType::F32);
        auto m_bat = si::TransformerModel::load(tiny->ar, *cpu_plan, 128, si::KVDType::F32);
        check(static_cast<bool>(m_ref) && static_cast<bool>(m_bat), "batch models loaded");

        const std::vector<std::vector<int32_t>> prompts = {
            {1, 5, 9, 13, 17, 21, 25},
            {1, 3, 8, 12, 19},
            {1, 11, 22, 33, 44, 55, 6, 7, 8},
        };
        const uint32_t max_new = 6;

        // Compute exact reference texts sequentially
        std::vector<std::string> ref_texts;
        for (const auto& p : prompts) {
            (*m_ref)->reset_kv();
            auto g = (*m_ref)->generate(p, max_new, si::SamplerConfig{.temperature = 0.0f});
            check(static_cast<bool>(g), "ref generate");
            std::string txt;
            for (int32_t t : *g) txt += (*m_ref)->tokenizer().decode_token(t);
            ref_texts.push_back(std::move(txt));
        }

        si::ContinuousBatchScheduler sched(**m_bat, si::ContinuousBatchConfig{
            .max_batch_size = 3,
            .prefill_chunk_size = 3,
            .max_seq_len = 128,
        });
        check(sched.start().is_ok(), "ContinuousBatchScheduler::start");

        std::vector<std::future<si::StatusOr<si::GenerationResult>>> futs;
        for (const auto& p : prompts) {
            si::GenerationRequest req;
            req.prompt_tokens = p;
            req.max_tokens = max_new;
            req.sampler.temperature = 0.0f;
            futs.push_back(sched.submit(std::move(req)));
        }

        for (std::size_t i = 0; i < futs.size(); ++i) {
            auto r = futs[i].get();
            check(static_cast<bool>(r), "batched request succeeded");
            if (r) {
                check(r->text == ref_texts[i], "batched output matches single-request reference exactly");
            }
        }
        const auto bs = sched.stats();
        sched.shutdown();
        std::printf("  [ContinuousBatch] completed=%llu iters=%llu prefill_chunks=%llu decode_steps=%llu peak_slots=%u\n",
                    static_cast<unsigned long long>(bs.total_completed),
                    static_cast<unsigned long long>(bs.total_iterations),
                    static_cast<unsigned long long>(bs.total_prefill_chunks),
                    static_cast<unsigned long long>(bs.total_decode_steps),
                    bs.peak_active_slots);
        check(bs.total_completed == 3, "3 batched requests completed");
        check(bs.total_prefill_chunks >= 7, "chunked prefill split prompts into chunks");
    }

    // 3. Disaggregated Prefill (accel) -> Compressed KV Transfer -> Decode (cpu:0) across F32/F16/I6R!
    {
        const std::vector<int32_t> prompt = {1, 4, 9, 15, 22, 31, 7, 18, 29, 41};
        const uint32_t max_new = 8;

        uint64_t bytes_f32 = 0, bytes_i6r = 0;
        for (si::KVDType dt : {si::KVDType::F32, si::KVDType::F16, si::KVDType::I6R}) {
            auto m_mono = si::TransformerModel::load(tiny->ar, *cpu_plan, 128, dt);
            auto m_pre  = si::TransformerModel::load(tiny->ar, *acc_plan, 128, dt);
            auto m_dec  = si::TransformerModel::load(tiny->ar, *cpu_plan, 128, dt);
            check(static_cast<bool>(m_mono) && static_cast<bool>(m_pre) && static_cast<bool>(m_dec),
                  "disagg models loaded");

            auto mono_toks = (*m_mono)->generate(prompt, max_new, si::SamplerConfig{.temperature = 0.0f});
            si::DisaggregatedEngine disagg(**m_pre, **m_dec);
            auto disagg_toks = disagg.generate(prompt, max_new, si::SamplerConfig{.temperature = 0.0f});
            check(static_cast<bool>(mono_toks) && static_cast<bool>(disagg_toks), "disagg generate ok");
            if (mono_toks && disagg_toks) {
                check(*mono_toks == *disagg_toks, "disaggregated prefill->decode matches monolithic tokens");
            }
            const auto& ds = disagg.stats();
            if (dt == si::KVDType::F32) bytes_f32 = ds.kv_transfer_bytes;
            if (dt == si::KVDType::I6R) bytes_i6r = ds.kv_transfer_bytes;
            std::printf("  [Disagg %s -> cpu:0 | kv=%-3s] xfer=%llu B (%.2f ms) tokens=%zu match=%d\n",
                        accel->info().id.c_str(), si::kv_dtype_name(dt),
                        static_cast<unsigned long long>(ds.kv_transfer_bytes), ds.kv_transfer_ms,
                        disagg_toks ? disagg_toks->size() : 0u,
                        (mono_toks && disagg_toks && *mono_toks == *disagg_toks) ? 1 : 0);
        }
        check(bytes_f32 > 0 && bytes_i6r > 0 && bytes_i6r < bytes_f32 / 2,
              "I6R disaggregated KV transfer is significantly smaller than F32");
    }

    // 4. Verify CpuDevice::op_gdn_step (zero-copy shared ThreadPool, strided qkvz/ba) vs gdn_step_sequential_f32
    {
        si::Device* cpu = reg.find_device("cpu:0");
        check(cpu != nullptr, "cpu:0 available for op_gdn_step parity");
        if (cpu) {
            // Fast-decay chunked WY parity (G[C-1] < -100: exercises exp_no_subnorm_f32 subnormal-free path)
            {
                const uint32_t nk = 4u, nv = 8u, hk = 32u, hv = 32u, W = 4u, T = 45u;
                const uint32_t conv_d = 2u * nk * hk + nv * hv;
                const uint32_t v_dim = nv * hv;
                si::GdnLayerState st_seq, st_chk;
                st_seq.init(conv_d, W, nk, nv, hk, hv);
                st_chk.init(conv_d, W, nk, nv, hk, hv);
                std::vector<float> qkv(static_cast<std::size_t>(T) * conv_d), z(static_cast<std::size_t>(T) * v_dim);
                std::vector<float> a(static_cast<std::size_t>(T) * nv, 1.8f), b(static_cast<std::size_t>(T) * nv, 0.3f);
                for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(static_cast<float>(i) * 0.043f) * 0.4f;
                for (std::size_t i = 0; i < z.size(); ++i) z[i] = std::cos(static_cast<float>(i) * 0.029f) * 0.4f;
                std::vector<float> cw(static_cast<std::size_t>(conv_d) * W, 0.25f), alog(nv, -2.5f), dtb(nv, 0.5f), nw(hv, 1.0f);
                std::vector<float> o_seq(static_cast<std::size_t>(T) * v_dim), o_chk(static_cast<std::size_t>(T) * v_dim);
                si::GdnStepInputs gin{};
                gin.seq_len = T; gin.qkv = qkv.data(); gin.conv_weight = cw.data();
                gin.alpha = a.data(); gin.a_log = alog.data(); gin.dt_bias = dtb.data();
                gin.a_is_neg_exp = true; gin.beta_in = b.data(); gin.z_gate = z.data();
                gin.norm_weight = nw.data(); gin.norm_eps = 1e-6f;
                si::gdn_step_sequential_f32(st_seq, gin, o_seq.data());
                si::gdn_prefill_chunked_f32(st_chk, gin, o_chk.data(), 64u);
                float max_od = 0.0f, max_sd = 0.0f;
                for (std::size_t i = 0; i < o_seq.size(); ++i) {
                    check(std::isfinite(o_chk[i]), "fast-decay chunked output finite");
                    max_od = std::max(max_od, std::fabs(o_seq[i] - o_chk[i]));
                }
                for (std::size_t i = 0; i < st_seq.ssm_state.size(); ++i) {
                    max_sd = std::max(max_sd, std::fabs(st_seq.ssm_state[i] - st_chk.ssm_state[i]));
                }
                std::printf("  [GDN FastDecay Chunked T=%u] out_diff=%.2e state_diff=%.2e\n", T, max_od, max_sd);
                check(max_od < 1e-4f && max_sd < 1e-4f, "fast-decay chunked WY matches sequential");
            }

            // R=3 Householder GDP + non-multiple-of-4 hv (exercises 4-row SIMD tiled + remainder path)
            {
                const uint32_t R = 3u, nk = 4u, nv = 8u, hk = 36u, hv = 35u, W = 4u, T = 25u;
                const uint32_t conv_d = (1u + R) * nk * hk + R * nv * hv;
                const uint32_t v_dim = nv * hv;
                const uint32_t qkvz_stride = conv_d + v_dim;
                const uint32_t ba_stride = R * nv;
                si::GdnLayerState st_ref;
                st_ref.init(conv_d, W, nk, nv, hk, hv);
                std::vector<float> qkvz(static_cast<std::size_t>(T) * qkvz_stride);
                std::vector<float> b_h(static_cast<std::size_t>(T) * ba_stride), a_h(static_cast<std::size_t>(T) * nv);
                std::vector<float> qkv_c(static_cast<std::size_t>(T) * conv_d), z_c(static_cast<std::size_t>(T) * v_dim);
                for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = std::sin(static_cast<float>(i) * 0.023f) * 0.35f;
                for (std::size_t i = 0; i < b_h.size(); ++i) b_h[i] = std::cos(static_cast<float>(i) * 0.061f) * 0.5f;
                for (std::size_t i = 0; i < a_h.size(); ++i) a_h[i] = std::sin(static_cast<float>(i) * 0.083f) * 0.5f;
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(qkv_c.data() + t * conv_d, qkvz.data() + t * qkvz_stride, conv_d * sizeof(float));
                    std::memcpy(z_c.data() + t * v_dim, qkvz.data() + t * qkvz_stride + conv_d, v_dim * sizeof(float));
                }
                std::vector<float> cw(static_cast<std::size_t>(conv_d) * W, 0.25f), alog(nv, -0.4f), dtb(nv, 0.1f), nw(static_cast<std::size_t>(nv) * hv, 1.0f);
                std::vector<float> out_ref(static_cast<std::size_t>(T) * v_dim, 0.0f);
                si::GdnStepInputs gin{};
                gin.seq_len = T; gin.qkv = qkv_c.data(); gin.conv_weight = cw.data();
                gin.alpha = a_h.data(); gin.a_log = alog.data(); gin.dt_bias = dtb.data();
                gin.a_is_neg_exp = true; gin.beta_in = b_h.data(); gin.z_gate = z_c.data();
                gin.norm_weight = nw.data(); gin.norm_eps = 1e-6f;
                gin.householder_count = R; gin.gate_before_norm = true;
                si::gdn_step_sequential_f32(st_ref, gin, out_ref.data());

                auto b_qkvz = *cpu->allocate(qkvz.size() * 4), b_b = *cpu->allocate(b_h.size() * 4), b_a = *cpu->allocate(a_h.size() * 4);
                auto b_cw = *cpu->allocate(cw.size() * 4), b_al = *cpu->allocate(alog.size() * 4);
                auto b_dt = *cpu->allocate(dtb.size() * 4), b_nw = *cpu->allocate(nw.size() * 4);
                auto b_cs = *cpu->allocate(st_ref.conv_state.size() * 4), b_ss = *cpu->allocate(st_ref.ssm_state.size() * 4);
                auto b_out = *cpu->allocate(out_ref.size() * 4);
                (void)cpu->copy_to_device(*b_qkvz, 0, qkvz.data(), qkvz.size() * 4);
                (void)cpu->copy_to_device(*b_b, 0, b_h.data(), b_h.size() * 4);
                (void)cpu->copy_to_device(*b_a, 0, a_h.data(), a_h.size() * 4);
                (void)cpu->copy_to_device(*b_cw, 0, cw.data(), cw.size() * 4);
                (void)cpu->copy_to_device(*b_al, 0, alog.data(), alog.size() * 4);
                (void)cpu->copy_to_device(*b_dt, 0, dtb.data(), dtb.size() * 4);
                (void)cpu->copy_to_device(*b_nw, 0, nw.data(), nw.size() * 4);
                (void)cpu->fill_zero(cpu->default_stream(), *b_cs, 0, st_ref.conv_state.size() * 4);
                (void)cpu->fill_zero(cpu->default_stream(), *b_ss, 0, st_ref.ssm_state.size() * 4);
                const si::GdnGpuParams gp{
                    .seq_len = T, .conv_dim = conv_d, .conv_kernel = W,
                    .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
                    .qkvz_stride = qkvz_stride, .ba_stride = ba_stride,
                    .norm_eps = 1e-6f, .a_is_neg_exp = true, .sigmoid_gate = false,
                    .householder_count = R, .gate_before_norm = true,
                };
                check(cpu->op_gdn_step(cpu->default_stream(), *b_qkvz, nullptr, *b_b, b_a.get(),
                                       *b_cw, b_al.get(), b_dt.get(), b_nw.get(), *b_cs, *b_ss, *b_out, gp).is_ok(),
                      "cpu op_gdn_step R=3 hv=35 ok");
                std::vector<float> out_got(out_ref.size()), ss_got(st_ref.ssm_state.size());
                (void)cpu->copy_from_device(out_got.data(), *b_out, 0, out_got.size() * 4);
                (void)cpu->copy_from_device(ss_got.data(), *b_ss, 0, ss_got.size() * 4);
                float max_od = 0.0f, max_sd = 0.0f;
                for (std::size_t i = 0; i < out_ref.size(); ++i) max_od = std::max(max_od, std::fabs(out_ref[i] - out_got[i]));
                for (std::size_t i = 0; i < ss_got.size(); ++i) max_sd = std::max(max_sd, std::fabs(st_ref.ssm_state[i] - ss_got[i]));
                std::printf("  [CPU op_gdn_step R=3 hv=35 T=%u] out_diff=%.2e state_diff=%.2e\n", T, max_od, max_sd);
                check(max_od < 1e-4f && max_sd < 1e-4f, "cpu op_gdn_step R=3 hv=35 parity");
            }

            struct Cfg { uint32_t hk, hv, T; };
            for (const Cfg cfg : {Cfg{32u, 32u, 1u}, Cfg{32u, 32u, 12u}, Cfg{32u, 32u, 20u},
                                  Cfg{32u, 32u, 37u}, Cfg{32u, 32u, 73u}, Cfg{128u, 128u, 37u}}) {
                const uint32_t nk = 4u, nv = 8u, hk = cfg.hk, hv = cfg.hv, W = 4u, T = cfg.T;
                const uint32_t conv_d = 2u * nk * hk + nv * hv;
                const uint32_t v_dim = nv * hv;
                const uint32_t qkvz_stride = conv_d + v_dim;
                const uint32_t ba_stride = 2u * nv;
                si::GdnLayerState st_ref;
                st_ref.init(conv_d, W, nk, nv, hk, hv);
                std::vector<float> qkvz(static_cast<std::size_t>(T) * qkvz_stride);
                std::vector<float> ba(static_cast<std::size_t>(T) * ba_stride);
                std::vector<float> qkv_c(static_cast<std::size_t>(T) * conv_d), z_c(static_cast<std::size_t>(T) * v_dim);
                std::vector<float> b_c(static_cast<std::size_t>(T) * nv), a_c(static_cast<std::size_t>(T) * nv);
                for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = std::sin(static_cast<float>(i + T * 7u) * 0.031f) * 0.4f;
                for (std::size_t i = 0; i < ba.size(); ++i) ba[i] = std::cos(static_cast<float>(i + T * 3u) * 0.071f) * 0.5f;
                for (uint32_t t = 0; t < T; ++t) {
                    std::memcpy(qkv_c.data() + t * conv_d, qkvz.data() + t * qkvz_stride, conv_d * sizeof(float));
                    std::memcpy(z_c.data() + t * v_dim, qkvz.data() + t * qkvz_stride + conv_d, v_dim * sizeof(float));
                    std::memcpy(b_c.data() + t * nv, ba.data() + t * ba_stride, nv * sizeof(float));
                    std::memcpy(a_c.data() + t * nv, ba.data() + t * ba_stride + nv, nv * sizeof(float));
                }
                std::vector<float> cw(static_cast<std::size_t>(conv_d) * W, 0.25f);
                std::vector<float> alog(nv, -0.5f), dtb(nv, 0.1f), nw(hv, 1.0f);
                std::vector<float> out_ref(static_cast<std::size_t>(T) * v_dim, 0.0f);
                si::GdnStepInputs gin{};
                gin.seq_len = T; gin.qkv = qkv_c.data(); gin.conv_weight = cw.data();
                gin.alpha = a_c.data(); gin.a_log = alog.data(); gin.dt_bias = dtb.data();
                gin.a_is_neg_exp = true; gin.beta_in = b_c.data(); gin.z_gate = z_c.data();
                gin.norm_weight = nw.data(); gin.norm_eps = 1e-6f; gin.sigmoid_gate = true;
                si::gdn_step_sequential_f32(st_ref, gin, out_ref.data());

                auto b_qkvz = *cpu->allocate(qkvz.size() * 4), b_ba = *cpu->allocate(ba.size() * 4);
                auto b_cw = *cpu->allocate(cw.size() * 4), b_al = *cpu->allocate(alog.size() * 4);
                auto b_dt = *cpu->allocate(dtb.size() * 4), b_nw = *cpu->allocate(nw.size() * 4);
                auto b_cs = *cpu->allocate(st_ref.conv_state.size() * 4), b_ss = *cpu->allocate(st_ref.ssm_state.size() * 4);
                auto b_out = *cpu->allocate(out_ref.size() * 4);
                (void)cpu->copy_to_device(*b_qkvz, 0, qkvz.data(), qkvz.size() * 4);
                (void)cpu->copy_to_device(*b_ba, 0, ba.data(), ba.size() * 4);
                (void)cpu->copy_to_device(*b_cw, 0, cw.data(), cw.size() * 4);
                (void)cpu->copy_to_device(*b_al, 0, alog.data(), alog.size() * 4);
                (void)cpu->copy_to_device(*b_dt, 0, dtb.data(), dtb.size() * 4);
                (void)cpu->copy_to_device(*b_nw, 0, nw.data(), nw.size() * 4);
                (void)cpu->fill_zero(cpu->default_stream(), *b_cs, 0, st_ref.conv_state.size() * 4);
                (void)cpu->fill_zero(cpu->default_stream(), *b_ss, 0, st_ref.ssm_state.size() * 4);

                const si::GdnGpuParams gp{
                    .seq_len = T, .conv_dim = conv_d, .conv_kernel = W,
                    .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
                    .qkvz_stride = qkvz_stride, .ba_stride = ba_stride,
                    .norm_eps = 1e-6f, .a_is_neg_exp = true, .sigmoid_gate = true,
                };
                check(cpu->op_gdn_step(cpu->default_stream(), *b_qkvz, nullptr, *b_ba, nullptr,
                                       *b_cw, b_al.get(), b_dt.get(), b_nw.get(), *b_cs, *b_ss, *b_out, gp).is_ok(),
                      "cpu op_gdn_step ok");
                std::vector<float> out_got(out_ref.size()), ss_got(st_ref.ssm_state.size());
                (void)cpu->copy_from_device(out_got.data(), *b_out, 0, out_got.size() * 4);
                (void)cpu->copy_from_device(ss_got.data(), *b_ss, 0, ss_got.size() * 4);
                float max_od = 0.0f, max_sd = 0.0f;
                for (std::size_t i = 0; i < out_ref.size(); ++i) max_od = std::max(max_od, std::fabs(out_ref[i] - out_got[i]));
                for (std::size_t i = 0; i < ss_got.size(); ++i) max_sd = std::max(max_sd, std::fabs(st_ref.ssm_state[i] - ss_got[i]));
                std::printf("  [CPU op_gdn_step T=%-2u] out_diff=%.2e state_diff=%.2e\n", T, max_od, max_sd);
                check(max_od < 1e-4f, "cpu op_gdn_step output parity");
                check(max_sd < 1e-4f, "cpu op_gdn_step state parity");
            }
        }
    }

    // 4b. Verify Vulkan op_gdn_step parity (2-V-row/thread SPEC_SHUF16==2 fast128 + snap_ssm + odd hv=35 tail + R=3 aliased SLM)
    if (si::Device* vk = reg.find_device("vulkan:0")) {
        struct VkCfg { uint32_t nk, nv, hk, hv, R, T; bool snap; };
        for (const VkCfg cfg : {VkCfg{2u, 4u, 128u, 128u, 1u, 37u, true},
                                VkCfg{2u, 4u, 128u, 35u,  1u, 11u, true},
                                VkCfg{2u, 4u, 64u,  35u,  3u, 13u, false}}) {
            const uint32_t W = 4u;
            const uint32_t q_dim = cfg.nk * cfg.hk;
            const uint32_t v_dim = cfg.nv * cfg.hv;
            const uint32_t conv_d = (1u + cfg.R) * q_dim + cfg.R * v_dim;
            const uint32_t qkvz_stride = conv_d + v_dim;
            const uint32_t ba_stride = cfg.R * cfg.nv + (cfg.R == 1u ? cfg.nv : 0u);
            si::GdnLayerState st_ref{};
            st_ref.init(conv_d, W, cfg.nk, cfg.nv, cfg.hk, cfg.hv);
            std::vector<float> qkvz(static_cast<std::size_t>(cfg.T) * qkvz_stride);
            std::vector<float> ba(static_cast<std::size_t>(cfg.T) * ba_stride);
            std::vector<float> alpha_sep(static_cast<std::size_t>(cfg.T) * cfg.nv);
            std::vector<float> qkv_c(static_cast<std::size_t>(cfg.T) * conv_d), z_c(static_cast<std::size_t>(cfg.T) * v_dim);
            std::vector<float> b_c(static_cast<std::size_t>(cfg.T) * cfg.R * cfg.nv), a_c(static_cast<std::size_t>(cfg.T) * cfg.nv);
            for (std::size_t i = 0; i < qkvz.size(); ++i) qkvz[i] = std::sin(static_cast<float>(i + cfg.T * 13u + cfg.hv) * 0.029f) * 0.35f;
            for (std::size_t i = 0; i < ba.size(); ++i) ba[i] = std::cos(static_cast<float>(i + cfg.T * 5u + cfg.R) * 0.067f) * 0.45f;
            for (std::size_t i = 0; i < alpha_sep.size(); ++i) alpha_sep[i] = std::sin(static_cast<float>(i + 7u) * 0.053f) * 0.3f;
            for (uint32_t t = 0; t < cfg.T; ++t) {
                std::memcpy(qkv_c.data() + t * conv_d, qkvz.data() + t * qkvz_stride, conv_d * sizeof(float));
                std::memcpy(z_c.data() + t * v_dim, qkvz.data() + t * qkvz_stride + conv_d, v_dim * sizeof(float));
                std::memcpy(b_c.data() + t * cfg.R * cfg.nv, ba.data() + t * ba_stride, cfg.R * cfg.nv * sizeof(float));
                if (cfg.R == 1u) std::memcpy(a_c.data() + t * cfg.nv, ba.data() + t * ba_stride + cfg.nv, cfg.nv * sizeof(float));
                else std::memcpy(a_c.data() + t * cfg.nv, alpha_sep.data() + t * cfg.nv, cfg.nv * sizeof(float));
            }
            std::vector<float> cw(static_cast<std::size_t>(conv_d) * W, 0.25f);
            std::vector<float> alog(cfg.nv, -0.5f), dtb(cfg.nv, 0.1f), nw(cfg.hv, 1.0f);
            std::vector<float> out_ref(static_cast<std::size_t>(cfg.T) * v_dim, 0.0f);
            std::vector<float> snap_ssm_ref(cfg.snap ? (static_cast<std::size_t>(cfg.T - 1u) * st_ref.ssm_state.size()) : 0u);
            for (uint32_t t = 0; t < cfg.T; ++t) {
                si::GdnStepInputs gin{};
                gin.seq_len = 1u; gin.qkv = qkv_c.data() + static_cast<std::size_t>(t) * conv_d;
                gin.conv_weight = cw.data(); gin.alpha = a_c.data() + static_cast<std::size_t>(t) * cfg.nv;
                gin.a_log = alog.data(); gin.dt_bias = dtb.data(); gin.a_is_neg_exp = true;
                gin.beta_in = b_c.data() + static_cast<std::size_t>(t) * cfg.R * cfg.nv;
                gin.z_gate = z_c.data() + static_cast<std::size_t>(t) * v_dim;
                gin.norm_weight = nw.data(); gin.norm_eps = 1e-6f;
                gin.sigmoid_gate = (cfg.R == 1u); gin.householder_count = cfg.R;
                si::gdn_step_sequential_f32(st_ref, gin, out_ref.data() + static_cast<std::size_t>(t) * v_dim);
                if (cfg.snap && (t + 1u < cfg.T)) {
                    std::memcpy(snap_ssm_ref.data() + static_cast<std::size_t>(t) * st_ref.ssm_state.size(),
                                st_ref.ssm_state.data(), st_ref.ssm_state.size() * sizeof(float));
                }
            }
            auto b_qkvz = *vk->allocate(qkvz.size() * 4), b_ba = *vk->allocate(ba.size() * 4);
            auto b_asep = *vk->allocate(alpha_sep.size() * 4);
            auto b_cw = *vk->allocate(cw.size() * 4), b_al = *vk->allocate(alog.size() * 4);
            auto b_dt = *vk->allocate(dtb.size() * 4), b_nw = *vk->allocate(nw.size() * 4);
            auto b_cs = *vk->allocate(st_ref.conv_state.size() * 4), b_ss = *vk->allocate(st_ref.ssm_state.size() * 4);
            auto b_out = *vk->allocate(out_ref.size() * 4);
            si::BufferPtr b_snap = cfg.snap ? *vk->allocate(snap_ssm_ref.size() * 4) : si::BufferPtr{};
            (void)vk->copy_to_device(*b_qkvz, 0, qkvz.data(), qkvz.size() * 4);
            (void)vk->copy_to_device(*b_ba, 0, ba.data(), ba.size() * 4);
            (void)vk->copy_to_device(*b_asep, 0, alpha_sep.data(), alpha_sep.size() * 4);
            (void)vk->copy_to_device(*b_cw, 0, cw.data(), cw.size() * 4);
            (void)vk->copy_to_device(*b_al, 0, alog.data(), alog.size() * 4);
            (void)vk->copy_to_device(*b_dt, 0, dtb.data(), dtb.size() * 4);
            (void)vk->copy_to_device(*b_nw, 0, nw.data(), nw.size() * 4);
            (void)vk->fill_zero(vk->default_stream(), *b_cs, 0, st_ref.conv_state.size() * 4);
            (void)vk->fill_zero(vk->default_stream(), *b_ss, 0, st_ref.ssm_state.size() * 4);
            const si::GdnGpuParams gp{
                .seq_len = cfg.T, .conv_dim = conv_d, .conv_kernel = W,
                .n_k_heads = cfg.nk, .n_v_heads = cfg.nv, .head_k_dim = cfg.hk, .head_v_dim = cfg.hv,
                .qkvz_stride = qkvz_stride, .ba_stride = ba_stride,
                .norm_eps = 1e-6f, .a_is_neg_exp = true, .sigmoid_gate = (cfg.R == 1u),
                .householder_count = cfg.R,
            };
            si::Status vk_st = vk->op_gdn_step(vk->default_stream(), *b_qkvz, nullptr, *b_ba,
                                               (cfg.R > 1u) ? b_asep.get() : nullptr,
                                               *b_cw, b_al.get(), b_dt.get(), b_nw.get(),
                                               *b_cs, *b_ss, *b_out, gp, nullptr, b_snap.get());
            if (vk_st.code() == si::StatusCode::Unimplemented) continue;
            check(vk_st.is_ok(), "vulkan op_gdn_step ok");
            std::vector<float> out_got(out_ref.size()), ss_got(st_ref.ssm_state.size());
            (void)vk->copy_from_device(out_got.data(), *b_out, 0, out_got.size() * 4);
            (void)vk->copy_from_device(ss_got.data(), *b_ss, 0, ss_got.size() * 4);
            float max_od = 0.0f, max_sd = 0.0f, max_snap = 0.0f;
            for (std::size_t i = 0; i < out_ref.size(); ++i) max_od = std::max(max_od, std::fabs(out_ref[i] - out_got[i]));
            for (std::size_t i = 0; i < ss_got.size(); ++i) max_sd = std::max(max_sd, std::fabs(st_ref.ssm_state[i] - ss_got[i]));
            if (cfg.snap && b_snap) {
                std::vector<float> snap_got(snap_ssm_ref.size());
                (void)vk->copy_from_device(snap_got.data(), *b_snap, 0, snap_got.size() * 4);
                for (std::size_t i = 0; i < snap_got.size(); ++i) {
                    max_snap = std::max(max_snap, std::fabs(snap_ssm_ref[i] - snap_got[i]));
                }
            }
            std::printf("  [Vulkan op_gdn_step R=%u hk=%u hv=%u T=%u] out=%.2e state=%.2e snap=%.2e\n",
                        cfg.R, cfg.hk, cfg.hv, cfg.T, max_od, max_sd, max_snap);
            check(max_od < 1e-4f && max_sd < 1e-4f && max_snap < 1e-4f, "vulkan op_gdn_step parity");
        }
    }

    // 5. Independent scalar-reference parity for SIMD conv1d SiLU + output norm/gate
    //    (covers non-SIMD-multiple hk=19/hv=35 tails, W=4 fast path & W=3+bias, SiLU & sigmoid,
    //    gate_before_norm=false/true, and extreme +/-120 inputs for clamp/NaN safety).
    {
        auto ref_gdn = [](std::vector<float>& conv_st, std::vector<float>& ssm_st,
                          uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv, uint32_t W,
                          const si::GdnStepInputs& in, std::vector<float>& out) {
            const uint32_t q_dim = nk * hk, k_dim = q_dim, v_dim = nv * hv;
            const uint32_t conv_d = q_dim + k_dim + v_dim;
            const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
            const uint32_t qkv_stride = in.qkv_stride ? in.qkv_stride : conv_d;
            const uint32_t z_stride = in.z_stride ? in.z_stride : v_dim;
            const uint32_t b_stride = in.beta_stride ? in.beta_stride : nv;
            const uint32_t a_stride = in.alpha_stride ? in.alpha_stride : nv;
            const uint32_t kv_rep = std::max<uint32_t>(1u, nv / nk);
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));
            out.assign(static_cast<std::size_t>(in.seq_len) * v_dim, 0.0f);
            for (uint32_t t = 0u; t < in.seq_len; ++t) {
                std::vector<float> q(q_dim), k(k_dim), v(v_dim);
                for (uint32_t c = 0u; c < conv_d; ++c) {
                    const float x = in.qkv[t * qkv_stride + c];
                    float val = x;
                    if (in.conv_weight) {
                        float* h = conv_st.data() + c * hist_len;
                        const float* w = in.conv_weight + c * W;
                        float acc = in.conv_bias ? in.conv_bias[c] : 0.0f;
                        for (uint32_t j = 0u; j + 1u < W; ++j) acc += h[j] * w[j];
                        acc += x * w[W - 1u];
                        for (uint32_t j = 0u; j + 1u < hist_len; ++j) h[j] = h[j + 1u];
                        if (W > 1u) h[hist_len - 1u] = x;
                        val = acc;
                    }
                    val = val / (1.0f + std::exp(-val));
                    if (c < q_dim) q[c] = val;
                    else if (c < q_dim + k_dim) k[c - q_dim] = val;
                    else v[c - q_dim - k_dim] = val;
                }
                for (uint32_t kh = 0u; kh < nk; ++kh) {
                    float qs = 0.0f, ks = 0.0f;
                    for (uint32_t i = 0u; i < hk; ++i) {
                        qs += q[kh * hk + i] * q[kh * hk + i];
                        ks += k[kh * hk + i] * k[kh * hk + i];
                    }
                    const float qi = q_scale / std::sqrt(qs + 1e-6f);
                    const float ki = 1.0f / std::sqrt(ks + 1e-6f);
                    for (uint32_t i = 0u; i < hk; ++i) { q[kh * hk + i] *= qi; k[kh * hk + i] *= ki; }
                }
                for (uint32_t vh = 0u; vh < nv; ++vh) {
                    const uint32_t kh = vh / kv_rep;
                    const float neg_a = in.a_log ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh])) : -1.0f;
                    const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
                    float decay = 1.0f;
                    if (in.alpha) {
                        const float xsp = in.alpha[t * a_stride + vh] + bias_v;
                        const float sp = (xsp > 20.0f) ? xsp : (xsp > 0.0f ? xsp + std::log1p(std::exp(-xsp)) : std::log1p(std::exp(xsp)));
                        const float g = neg_a * sp;
                        decay = (g < -80.0f) ? 0.0f : std::exp(g);
                    }
                    const float beta = in.beta_in ? (1.0f / (1.0f + std::exp(-in.beta_in[t * b_stride + vh]))) : 1.0f;
                    float* S = ssm_st.data() + static_cast<std::size_t>(vh) * hv * hk;
                    float* oh = out.data() + (static_cast<std::size_t>(t) * nv + vh) * hv;
                    for (uint32_t iv = 0u; iv < hv; ++iv) {
                        float* sr = S + iv * hk;
                        float pred = 0.0f;
                        for (uint32_t ik = 0u; ik < hk; ++ik) pred += sr[ik] * k[kh * hk + ik];
                        const float del = beta * (v[vh * hv + iv] - decay * pred);
                        float acc = 0.0f;
                        for (uint32_t ik = 0u; ik < hk; ++ik) {
                            sr[ik] = sr[ik] * decay + del * k[kh * hk + ik];
                            acc += sr[ik] * q[kh * hk + ik];
                        }
                        oh[iv] = acc;
                    }
                    const float* zh = in.z_gate ? (in.z_gate + t * z_stride + vh * hv) : nullptr;
                    if (in.gate_before_norm) {
                        if (zh) {
                            for (uint32_t iv = 0u; iv < hv; ++iv) {
                                const float z = zh[iv];
                                oh[iv] *= in.sigmoid_gate ? (1.0f / (1.0f + std::exp(-z))) : (z / (1.0f + std::exp(-z)));
                            }
                        }
                        float ss = 0.0f;
                        for (uint32_t iv = 0u; iv < hv; ++iv) ss += oh[iv] * oh[iv];
                        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
                        for (uint32_t iv = 0u; iv < hv; ++iv) oh[iv] *= inv * (in.norm_weight ? in.norm_weight[vh * hv + iv] : 1.0f);
                    } else {
                        if (in.norm_weight) {
                            float ss = 0.0f;
                            for (uint32_t iv = 0u; iv < hv; ++iv) ss += oh[iv] * oh[iv];
                            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
                            for (uint32_t iv = 0u; iv < hv; ++iv) oh[iv] *= inv * in.norm_weight[iv];
                        }
                        if (zh) {
                            for (uint32_t iv = 0u; iv < hv; ++iv) {
                                const float z = zh[iv];
                                oh[iv] *= in.sigmoid_gate ? (1.0f / (1.0f + std::exp(-z))) : (z / (1.0f + std::exp(-z)));
                            }
                        }
                    }
                }
            }
        };

        const uint32_t nk = 2u, nv = 4u, hk = 19u, hv = 35u, T = 9u;
        const uint32_t conv_d = 2u * nk * hk + nv * hv;
        std::mt19937 rng(5051);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (int cfg_i = 0; cfg_i < 4; ++cfg_i) {
            const uint32_t W = (cfg_i < 2) ? 4u : 3u;
            const bool use_bias = (cfg_i >= 2);
            const bool sig_gate = (cfg_i & 1) != 0;
            const bool gbn = (cfg_i == 3);
            std::vector<float> qkv(T * conv_d), z(T * nv * hv), beta_v(T * nv), alpha_v(T * nv);
            std::vector<float> cw(conv_d * W), cb(conv_d), alog(nv), dtb(nv), nw(gbn ? nv * hv : hv);
            for (auto& x : qkv) x = dist(rng);
            for (auto& x : z) x = dist(rng);
            for (auto& x : beta_v) x = dist(rng);
            for (auto& x : alpha_v) x = dist(rng);
            for (auto& x : cw) x = dist(rng) * 0.5f;
            for (auto& x : cb) x = dist(rng) * 0.25f;
            for (auto& x : alog) x = -0.3f;
            for (auto& x : dtb) x = 0.1f;
            for (auto& x : nw) x = 0.8f + 0.2f * dist(rng);
            // Inject extreme values to exercise fast_exp clamping & zero-NaN behavior.
            qkv[0] = 120.0f; qkv[1] = -120.0f;
            z[0] = 120.0f; z[1] = -120.0f; z[hv - 1u] = -120.0f;

            si::GdnStepInputs gin{};
            gin.seq_len = T;
            gin.qkv = qkv.data();
            gin.z_gate = z.data();
            gin.beta_in = beta_v.data();
            gin.alpha = alpha_v.data();
            gin.conv_weight = cw.data();
            gin.conv_bias = use_bias ? cb.data() : nullptr;
            gin.a_log = alog.data();
            gin.dt_bias = dtb.data();
            gin.norm_weight = nw.data();
            gin.norm_eps = 1e-6f;
            gin.a_is_neg_exp = true;
            gin.sigmoid_gate = sig_gate;
            gin.gate_before_norm = gbn;

            si::GdnLayerState st_simd;
            st_simd.init(conv_d, W, nk, nv, hk, hv);
            std::vector<float> out_simd(T * nv * hv);
            si::gdn_step_sequential_f32(st_simd, gin, out_simd.data());

            std::vector<float> ref_cs(st_simd.conv_state.size(), 0.0f);
            std::vector<float> ref_ss(st_simd.ssm_state.size(), 0.0f);
            std::vector<float> out_ref;
            ref_gdn(ref_cs, ref_ss, nk, nv, hk, hv, W, gin, out_ref);

            float max_od = 0.0f, max_sd = 0.0f;
            bool all_finite = true;
            for (std::size_t i = 0; i < out_ref.size(); ++i) {
                if (!std::isfinite(out_simd[i])) all_finite = false;
                max_od = std::max(max_od, std::fabs(out_ref[i] - out_simd[i]));
            }
            for (std::size_t i = 0; i < ref_ss.size(); ++i) {
                max_sd = std::max(max_sd, std::fabs(ref_ss[i] - st_simd.ssm_state[i]));
            }
            std::printf("  [GDN SIMD conv/gate cfg=%d W=%u sig=%d gbn=%d] out_diff=%.2e state_diff=%.2e\n",
                        cfg_i, W, sig_gate ? 1 : 0, gbn ? 1 : 0, max_od, max_sd);
            check(all_finite && max_od < 1e-4f && max_sd < 1e-4f, "GDN SIMD conv1d+gate scalar-ref parity");
        }
    }

    if (g_fail == 0) {
        std::printf("[PASS] test_gdn_batch_disagg (Chunked WY GDN + Continuous Batching + Disagg Prefill/Decode)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_gdn_batch_disagg had %d failures\n", g_fail);
    return 1;
}
