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

    if (g_fail == 0) {
        std::printf("[PASS] test_gdn_batch_disagg (Chunked WY GDN + Continuous Batching + Disagg Prefill/Decode)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_gdn_batch_disagg had %d failures\n", g_fail);
    return 1;
}
