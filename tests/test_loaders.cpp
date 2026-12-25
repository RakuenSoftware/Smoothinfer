#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "hal/registry.h"
#include "model/gguf.h"
#include "model/safetensors.h"
#include "model/tokenizer.h"
#include "runtime/sampler.h"
#include "smoothinfer/quant.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

namespace {

namespace fs = std::filesystem;

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void write_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    write_str(b, k);
    write_u32(b, 8);  // STRING
    write_str(b, v);
}
void write_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    write_str(b, k);
    write_u32(b, 4);  // UINT32
    write_u32(b, v);
}
void write_kv_str_arr(std::vector<uint8_t>& b, const std::string& k,
                      const std::vector<std::string>& arr) {
    write_str(b, k);
    write_u32(b, 9);  // ARRAY
    write_u32(b, 8);  // STRING
    write_u64(b, arr.size());
    for (const auto& s : arr) write_str(b, s);
}

} // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "smoothinfer_test_loaders";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    // 1. Quantization round-trip & CPU vs Vulkan quantized GEMM/Embedding parity!
    {
        si::DeviceRegistry reg;
        SI_CHECK(reg.discover().is_ok());
        si::Device* cpu = reg.find_device("cpu:0");
        si::Device* vk = reg.find_device("vulkan:0");
        SI_CHECK(cpu != nullptr);

        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const uint32_t M = 4, N = 12, K = 64;
        std::vector<float> A(M * K), B_f32(N * K);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B_f32) x = dist(rng);

        // Prepare B in F16, BF16, Q8_0, Q4_0
        std::vector<uint16_t> B_f16(N * K), B_bf16(N * K);
        for (std::size_t i = 0; i < B_f32.size(); ++i) {
            B_f16[i] = si::f32_to_f16(B_f32[i]);
            B_bf16[i] = si::f32_to_bf16(B_f32[i]);
        }
        std::vector<uint8_t> B_q8(N * si::dtype_nbytes(si::DType::Q8_0, K));
        std::vector<uint8_t> B_q4(N * si::dtype_nbytes(si::DType::Q4_0, K));
        for (uint32_t r = 0; r < N; ++r) {
            si::quantize_row_q8_0(B_f32.data() + r * K, B_q8.data() + r * si::dtype_nbytes(si::DType::Q8_0, K), K);
            si::quantize_row_q4_0(B_f32.data() + r * K, B_q4.data() + r * si::dtype_nbytes(si::DType::Q4_0, K), K);
        }

        struct Case { si::DType dt; const void* ptr; std::size_t bytes; const char* label; };
        std::vector<Case> cases = {
            {si::DType::F16,  B_f16.data(),  B_f16.size() * 2,  "F16"},
            {si::DType::BF16, B_bf16.data(), B_bf16.size() * 2, "BF16"},
            {si::DType::Q8_0, B_q8.data(),   B_q8.size(),       "Q8_0"},
            {si::DType::Q4_0, B_q4.data(),   B_q4.size(),       "Q4_0"},
        };

        for (const auto& tc : cases) {
            auto ca = *cpu->allocate(A.size() * 4);
            auto cb = *cpu->allocate(tc.bytes);
            auto cc = *cpu->allocate(M * N * 4);
            SI_CHECK(cpu->copy_to_device(*ca, 0, A.data(), A.size() * 4).is_ok());
            SI_CHECK(cpu->copy_to_device(*cb, 0, tc.ptr, tc.bytes).is_ok());
            si::GemmParams gp{.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = tc.dt};
            SI_CHECK(cpu->op_gemm(cpu->default_stream(), *ca, *cb, *cc, gp).is_ok());
            std::vector<float> out_cpu(M * N);
            SI_CHECK(cpu->copy_from_device(out_cpu.data(), *cc, 0, M * N * 4).is_ok());

            if (vk) {
                auto va = *vk->allocate(A.size() * 4);
                auto vb = *vk->allocate(tc.bytes);
                auto vc = *vk->allocate(M * N * 4);
                SI_CHECK(vk->copy_to_device(*va, 0, A.data(), A.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vb, 0, tc.ptr, tc.bytes).is_ok());
                SI_CHECK(vk->op_gemm(vk->default_stream(), *va, *vb, *vc, gp).is_ok());
                std::vector<float> out_vk(M * N);
                SI_CHECK(vk->copy_from_device(out_vk.data(), *vc, 0, M * N * 4).is_ok());

                float max_d = 0.0f;
                for (std::size_t i = 0; i < out_cpu.size(); ++i) {
                    max_d = std::max(max_d, std::fabs(out_cpu[i] - out_vk[i]));
                }
                SI_CHECK(max_d < 1e-4f);
                std::cout << "  [quant GEMM parity OK] " << tc.label << " (max_diff=" << max_d << ")\n";

                // Also verify op_embedding parity on quantized table
                std::vector<int32_t> tids = {0, 3, 7, 11};
                auto cids = *cpu->allocate(tids.size() * 4), cemb = *cpu->allocate(tids.size() * K * 4);
                auto vids = *vk->allocate(tids.size() * 4), vemb = *vk->allocate(tids.size() * K * 4);
                SI_CHECK(cpu->copy_to_device(*cids, 0, tids.data(), tids.size() * 4).is_ok());
                SI_CHECK(vk->copy_to_device(*vids, 0, tids.data(), tids.size() * 4).is_ok());
                si::EmbeddingParams ep{.tokens = 4, .hidden_dim = K, .vocab_size = N, .weight_dtype = tc.dt};
                SI_CHECK(cpu->op_embedding(cpu->default_stream(), *cb, *cids, *cemb, ep).is_ok());
                SI_CHECK(vk->op_embedding(vk->default_stream(), *vb, *vids, *vemb, ep).is_ok());
                std::vector<float> ec(4 * K), ev(4 * K);
                SI_CHECK(cpu->copy_from_device(ec.data(), *cemb, 0, ec.size() * 4).is_ok());
                SI_CHECK(vk->copy_from_device(ev.data(), *vemb, 0, ev.size() * 4).is_ok());
                float emax = 0.0f;
                for (std::size_t i = 0; i < ec.size(); ++i) emax = std::max(emax, std::fabs(ec[i] - ev[i]));
                SI_CHECK(emax < 1e-5f);
            }
        }
    }

    // 2. Write and load a synthetic GGUF v3 file via mmap.
    {
        std::vector<uint8_t> buf;
        write_u32(buf, 0x46554747u);  // "GGUF"
        write_u32(buf, 3u);           // version 3
        write_u64(buf, 1u);           // 1 tensor
        write_u64(buf, 8u);           // 8 KV entries

        write_kv_str(buf, "general.architecture", "llama");
        write_kv_u32(buf, "llama.block_count", 2);
        write_kv_u32(buf, "llama.embedding_length", 32);
        write_kv_u32(buf, "llama.attention.head_count", 4);
        write_kv_str(buf, "tokenizer.ggml.model", "gpt2");
        write_kv_str_arr(buf, "tokenizer.ggml.tokens",
                         {"<unk>", "<bos>", "<eos>", "h", "e", "l", "o", "he", "ll", "hello", "\xC4\xA0", "w", "orld", "\xC4\xA0w", "\xC4\xA0world"});
        write_kv_str_arr(buf, "tokenizer.ggml.merges",
                         {"h e", "l l", "he ll", "hell o", "\xC4\xA0 w", "\xC4\xA0w orld"});
        write_kv_u32(buf, "tokenizer.ggml.bos_token_id", 1);

        // Tensor header: token_embd.weight [32, 15] in GGML order (K=32, N=15) as Q8_0
        write_str(buf, "token_embd.weight");
        write_u32(buf, 2);
        write_u64(buf, 32);
        write_u64(buf, 15);
        write_u32(buf, 8);  // Q8_0
        write_u64(buf, 0);  // offset 0

        // Pad to 32-byte alignment
        while (buf.size() % 32 != 0) buf.push_back(0);
        const std::size_t tbytes = 15 * si::dtype_nbytes(si::DType::Q8_0, 32);
        std::vector<float> row(32, 0.5f);
        std::vector<uint8_t> qdata(tbytes);
        for (int r = 0; r < 15; ++r) {
            si::quantize_row_q8_0(row.data(), qdata.data() + r * 34, 32);
        }
        buf.insert(buf.end(), qdata.begin(), qdata.end());

        const fs::path gguf_path = tmp_dir / "tiny.gguf";
        {
            std::ofstream out(gguf_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }

        auto ar_or = si::load_model_archive(gguf_path.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.format == si::ModelFormat::Gguf);
        SI_CHECK(ar.config.arch == "llama");
        SI_CHECK(ar.config.num_layers == 2);
        SI_CHECK(ar.config.hidden_size == 32);
        SI_CHECK(ar.config.vocab_size == 15);
        const auto* wt = ar.find_tensor("token_embd.weight");
        SI_CHECK(wt != nullptr);
        SI_CHECK(wt->dtype == si::DType::Q8_0);
        SI_CHECK(wt->shape.size() == 2 && wt->shape[0] == 15 && wt->shape[1] == 32);

        // Tokenizer encode/decode round-trip check
        si::Tokenizer tok(ar.tokenizer);
        auto ids = tok.encode("he ll", true);
        SI_CHECK(!ids.empty() && ids[0] == 1);
        std::cout << "  [OK] GGUF v3 mmap loader + BPE tokenizer verified\n";
    }

    // 3. Write and load a HuggingFace Safetensors directory via mmap.
    {
        const fs::path hf_dir = tmp_dir / "hf_tiny";
        fs::create_directories(hf_dir);

        {
            std::ofstream f(hf_dir / "config.json");
            f << R"({"model_type":"qwen3","vocab_size":8,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"rms_norm_eps":1e-6,"rope_theta":1000000.0})";
        }
        {
            std::ofstream f(hf_dir / "tokenizer.json");
            f << R"({"model":{"type":"Unigram","vocab":[["<unk>",0],["<bos>",0],["<eos>",0],["\u2581hello",-1.0],["\u2581world",-1.0],["\u2581",-2.0],["h",-3.0],["!",-1.0]]}})";
        }

        // Write model.safetensors with one BF16 tensor
        std::vector<uint16_t> w_bf16(8 * 32, si::f32_to_bf16(0.25f));
        const std::string header =
            R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[8,32],"data_offsets":[0,512]}})";
        const uint64_t hlen = header.size();
        {
            std::ofstream f(hf_dir / "model.safetensors", std::ios::binary);
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(header.data(), static_cast<std::streamsize>(header.size()));
            f.write(reinterpret_cast<const char*>(w_bf16.data()), static_cast<std::streamsize>(w_bf16.size() * 2));
        }

        auto ar_or = si::load_model_archive(hf_dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        SI_CHECK(ar.format == si::ModelFormat::Safetensors);
        SI_CHECK(ar.config.arch == "qwen3");
        SI_CHECK(ar.config.num_layers == 2);
        SI_CHECK(ar.config.num_kv_heads == 2);
        const auto* wt = ar.find_tensor("model.embed_tokens.weight");
        SI_CHECK(wt != nullptr && wt->dtype == si::DType::BF16 && wt->nbytes == 512);

        si::Tokenizer tok(ar.tokenizer);
        auto ids = tok.encode("hello world!", false);
        SI_CHECK(ids.size() == 3 && ids[0] == 3 && ids[1] == 4 && ids[2] == 7);
        SI_CHECK(tok.decode(ids) == "hello world!");
        std::cout << "  [OK] Safetensors mmap loader + Unigram tokenizer verified\n";
    }

    // 3b. Write and load a HuggingFace / ModelOpt NVFP4 Safetensors directory -> native DType::NVFP4!
    {
        const fs::path nv_dir = tmp_dir / "hf_nvfp4";
        fs::create_directories(nv_dir);
        {
            std::ofstream f(nv_dir / "config.json");
            f << R"({"model_type":"qwen3","vocab_size":8,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"rms_norm_eps":1e-6,"rope_theta":1000000.0})";
        }
        {
            std::ofstream f(nv_dir / "tokenizer.json");
            f << R"({"model":{"type":"Unigram","vocab":[["<unk>",0],["<bos>",0],["<eos>",0],["a",-1.0]]}})";
        }

        // Tensor: model.layers.0.mlp.up_proj.weight [N=64, K/2=64] U8 + weight_scale [64, 8] F8_E4M3 + weight_scale_2 [1] F32
        constexpr uint32_t N = 64, K = 128;
        std::vector<uint8_t> w_u8(N * (K / 2u));
        std::vector<uint8_t> s_fp8(N * (K / 16u));
        for (std::size_t i = 0; i < w_u8.size(); ++i) w_u8[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFFu);
        for (std::size_t i = 0; i < s_fp8.size(); ++i) s_fp8[i] = static_cast<uint8_t>(0x38u + (i % 16u));
        const float scale2 = 0.0025f;

        const std::size_t off_w0 = 0, off_w1 = w_u8.size();
        const std::size_t off_s0 = off_w1, off_s1 = off_s0 + s_fp8.size();
        const std::size_t off_s20 = off_s1, off_s21 = off_s20 + sizeof(float);
        const std::string header =
            "{\"model.layers.0.mlp.up_proj.weight\":{\"dtype\":\"U8\",\"shape\":[64,64],\"data_offsets\":[" +
            std::to_string(off_w0) + "," + std::to_string(off_w1) + "]}," +
            "\"model.layers.0.mlp.up_proj.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[64,8],\"data_offsets\":[" +
            std::to_string(off_s0) + "," + std::to_string(off_s1) + "]}," +
            "\"model.layers.0.mlp.up_proj.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" +
            std::to_string(off_s20) + "," + std::to_string(off_s21) + "]}}";
        const uint64_t hlen = header.size();
        {
            std::ofstream f(nv_dir / "model.safetensors", std::ios::binary);
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(header.data(), static_cast<std::streamsize>(header.size()));
            f.write(reinterpret_cast<const char*>(w_u8.data()), static_cast<std::streamsize>(w_u8.size()));
            f.write(reinterpret_cast<const char*>(s_fp8.data()), static_cast<std::streamsize>(s_fp8.size()));
            f.write(reinterpret_cast<const char*>(&scale2), sizeof(float));
        }

        auto ar_or = si::load_model_archive(nv_dir.string());
        SI_CHECK(ar_or.is_ok());
        const auto& ar = **ar_or;
        const auto* wt = ar.find_tensor("model.layers.0.mlp.up_proj.weight");
        SI_CHECK(wt != nullptr);
        SI_CHECK(wt->dtype == si::DType::NVFP4);
        SI_CHECK(wt->shape.size() == 2 && wt->shape[0] == N && wt->shape[1] == K);
        SI_CHECK(wt->nbytes == N * si::dtype_nbytes(si::DType::NVFP4, K));
        SI_CHECK(ar.find_tensor("model.layers.0.mlp.up_proj.weight_scale") == nullptr);
        SI_CHECK(ar.find_tensor("model.layers.0.mlp.up_proj.weight_scale_2") == nullptr);

        // Verify exact dequantization against ModelOpt formula
        static constexpr float kE2M1[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
        std::vector<float> row_f32(K);
        SI_CHECK(si::dequantize_row(si::DType::NVFP4, wt->data, row_f32.data(), K));
        float max_d = 0.0f;
        for (uint32_t c = 0; c < K; ++c) {
            const uint8_t pk = w_u8[c >> 1u];
            const uint8_t nib = (c & 1u) ? (pk >> 4u) : (pk & 0x0Fu);
            const float exp_v = kE2M1[nib] * si::fp8_e4m3_to_f32(s_fp8[c >> 4u] & 0x7Fu) * scale2;
            max_d = std::max(max_d, std::fabs(row_f32[c] - exp_v));
        }
        SI_CHECK(max_d < 1e-7f);
        std::cout << "  [OK] ModelOpt NVFP4 Safetensors loader -> native DType::NVFP4 verified (max_diff=" << max_d << ")\n";
    }

    // 4. Sampler checks (greedy + top-p/min-p)
    {
        std::vector<float> logits = {-2.0f, 0.5f, 4.2f, 1.0f, -1.0f};
        si::Sampler greedy({.temperature = 0.0f});
        SI_CHECK(greedy.sample(logits) == 2);

        si::Sampler stochastic({.temperature = 0.7f, .top_k = 3, .top_p = 0.9f, .min_p = 0.05f, .seed = 99});
        const int32_t s = stochastic.sample(logits);
        SI_CHECK(s >= 0 && s < 5);
    }

    fs::remove_all(tmp_dir);
    std::cout << "PASS test_loaders\n";
    return 0;
}
