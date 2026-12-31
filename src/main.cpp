#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "comm/transfer.h"
#include "core/log.h"
#include "core/timer.h"
#include "hal/probe.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/batch_scheduler.h"
#include "runtime/cvec.h"
#include "runtime/disagg.h"
#include "runtime/kld.h"
#include "runtime/kv_quant.h"
#include "runtime/lora.h"
#include "runtime/scheduler.h"
#include "runtime/speculative.h"
#include "runtime/vision.h"
#include "server/api.h"
#include "server/http.h"
#include "smoothinfer/config.h"
#include "smoothinfer/hal.h"

namespace {

si::HttpServer* g_active_server = nullptr;

void handle_shutdown_signal(int) {
    if (g_active_server) g_active_server->stop();
}

std::string format_bytes_gib(uint64_t bytes) {
    char buf[32];
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::snprintf(buf, sizeof(buf), "%.1f GiB", gib);
    return buf;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += c; break;
        }
    }
    return out;
}

void print_usage() {
    std::cout
        << "Smoothinfer " << SI_VERSION_STRING << " — Heterogeneous LLM Inference Engine\n\n"
        << "Usage:\n"
        << "  smoothinfer --devices [options]\n"
        << "  smoothinfer --inspect <model.gguf | .rad | .strata | .basalt | .onnx | .pt | hf_dir> [options]\n"
        << "  smoothinfer --model <model.gguf | .rad | .strata | .basalt | .onnx | .pt | hf_dir> --prompt <text> [options]\n"
        << "  smoothinfer --serve --model <path> [--host 0.0.0.0] [--port 8080] [options]\n"
        << "  smoothinfer --version | --help\n\n"
        << "Options:\n"
        << "  --devices             Discover and display heterogeneous compute topology\n"
        << "  --json                Output device topology as JSON (with --devices)\n"
        << "  --no-probe            Skip live memory-bandwidth & GEMM calibration probes\n"
        << "  --reprobe             Force re-calibration and overwrite cached device profiles\n"
        << "  --inspect <path>      Inspect model (GGUF/Safetensors/vLLM/MXFP4/EXL3/BnB/.rad/.strata/.basalt/.onnx/.pt) & placement\n"
        << "  --model <path>        Load model (GGUF, Safetensors/vLLM/MXFP4/EXL3/BnB/MLX, .rad, .strata, .basalt, .onnx, .pt)\n"
        << "  --alias <name>        Served model ID alias (with --serve)\n"
        << "  --embed-model [a=]<p> Dedicated embedding model for /v1/embeddings (repeatable)\n"
        << "  --embed-alias <name>  Alias for --embed-model when not using alias=path\n"
        << "  --embed-devices <csv> Target device IDs for the embedding model(s)\n"
        << "  --rerank-model [a=]<p> Dedicated reranker model for /v1/rerank (repeatable)\n"
        << "  --rerank-alias <name> Alias for --rerank-model when not using alias=path\n"
        << "  --rerank-devices <c>  Target device IDs for the reranker model(s)\n"
        << "  --embed               Run CLI embedding mode on --prompt (or --query) (prints JSON vector)\n"
        << "  --rerank              Run CLI reranking mode on --query and --doc <text> (repeatable)\n"
        << "  --query <text>        Query text for --rerank (or --embed)\n"
        << "  --doc <text>          Candidate document for --rerank (may be passed multiple times)\n"
        << "  --raw-scores          Return raw pre-sigmoid log-odds scores for --rerank\n"
        << "  --max-length <N>      Optional per-pair/per-block token limit for --rerank\n"
        << "  --pooling <mode>      Pooling mode for --embed: auto, mean, cls, last, none\n"
        << "  --dimensions <N>      Matryoshka (MRL) embedding truncation dimension\n"
        << "  --task <name>         Task LoRA adapter name (e.g. retrieval.query for Jina-v3)\n"
        << "  --instruction <text>  Instruction prefix for Qwen3-Embedding / Qwen3-Reranker\n"
        << "  --top-n <N>           Limit top-N results for --rerank\n"
        << "  --draft-model <path>  Optional draft model for heterogeneous speculative decoding\n"
        << "  --draft-devices <csv> Target device IDs for the draft model (e.g. cpu:0)\n"
        << "  --draft-k <N>         Draft tokens proposed per verify step (default: 4)\n"
        << "  --mtp <N>             Native Qwen4 blk.40 MTP speculative draft depth (0=off, 1..5)\n"
        << "  --serve               Start OpenAI + Anthropic + Aimee HTTP/SSE inference server\n"
        << "  --host <addr>         HTTP bind address (default: 0.0.0.0)\n"
        << "  --port <port>         HTTP listen port (default: 8080; 0 disables TCP if --unix-socket set)\n"
        << "  --unix-socket <path>  Bind a zero-TCP-overhead Unix Domain Socket for local Aimee IPC\n"
        << "  --max-kv-slots <N>    Multi-session & native-bank KV + recurrent slots (default: 12)\n"
        << "  --prompt <text>       Prompt text for CLI inference\n"
        << "  --max-tokens <N>      Maximum tokens to generate (default: 64)\n"
        << "  --max-seq-len <N>     Maximum KV cache sequence length (default: 2048)\n"
        << "  --kv-dtype <fmt>      KV cache quantization: f32, f16, i8, i6r, i4r, fp8, mxfp8, mxfp4, nvfp4, q8-nvfp4, f16-nvfp4, q8-nvint4, f16-nvint4, q8-nvint4-j2p, f16-nvint4-j2p (default: f32)\n"
        << "  --qs <tier>           Quality/speed preset: qs1 (q8-nvfp4+L1), qs2 (q8-nvfp4+L2), auto (q8-nvint4+adaptive L2/L3), qs3 (q8-nvint4-j2p+L3), qs4 (f16-nvint4-j2p+L3)\n"
        << "  --lora <path>         Attach & activate a hot-swappable PEFT LoRA adapter\n"
        << "  --lora-merge          Permanently fold --lora weights into base weights (0 overhead)\n"
        << "  --cvec <spec>         Attach control vector: <path>[:<scale>[:project|add]]\n"
        << "  --mmproj <path>       Load multimodal vision/audio projector (GGUF/Safetensors/RAD)\n"
        << "  --image <path>        Image file (PNG/JPEG/BMP/PPM) to encode and splice into prompt (repeatable)\n"
        << "  --audio <path>        Audio file (WAV PCM/float) to encode and splice into prompt (repeatable)\n"
        << "  --video-frame <path>  Video frame image (repeatable to form a multi-frame video sequence)\n"
        << "  --kld                 Evaluate KL-divergence & perplexity vs reference backend/model\n"
        << "  --ref-model <path>    Optional second reference checkpoint for --kld comparison\n"
        << "  --kld-mode <mode>     KLD mode: prefill, decode, or both (default: both)\n"
        << "  --kld-prefix <N>      Prefix tokens before M=1 forced-decode steps (0 = auto)\n"
        << "  --ref-devices <list>  Reference devices for --kld (default: cpu:0)\n"
        << "  --ref-kv-dtype <fmt>  Reference KV cache dtype for --kld (default: f32)\n"
        << "  --devices-use <list>  Comma-separated device IDs (e.g. vulkan:0,cpu:0)\n"
        << "  --prefill-devices <l> Disaggregated prefill device list (requires --decode-devices)\n"
        << "  --decode-devices <l>  Disaggregated decode device list (requires --prefill-devices)\n"
        << "  --max-batch-size <N>  Continuous batching max concurrent slots (default: 4)\n"
        << "  --prefill-chunk <N>   Continuous batching prefill chunk size (default: 512)\n"
        << "  --split <ratios>      Comma-separated split ratios (e.g. 0.6,0.4)\n"
        << "  --tp                  Use Weighted Heterogeneous Tensor Parallelism (Hetero-TP)\n"
        << "  --auto-parallel       Auto-select Hetero-TP vs Asymmetric PP via live all-reduce probe\n"
        << "  --npu-hybrid          Offload prefill GEMMs to coherent NPU via zero-copy DMA-BUF\n"
        << "  --npu-prefill-thresh  Minimum prompt batch M for NPU prefill offload (default: 4)\n"
        << "  --apu-hybrid          Zero-copy Unified-G1 collaborative iGPU+CPU prefill + iGPU decode\n"
        << "  --apu-cpu-frac <f>    CPU row fraction for --apu-hybrid prefill (default: 0.22)\n"
        << "  --temp <float>        Sampling temperature (0.0 = greedy, default: 0.0)\n"
        << "  --top-k <N>           Top-k sampling cutoff (default: 40)\n"
        << "  --top-p <float>       Nucleus top-p cutoff (default: 0.95)\n"
        << "  --min-p <float>       Min-p cutoff (default: 0.05)\n"
        << "  --seed <N>            RNG seed for stochastic sampling (default: 42)\n"
        << "  --repeat-penalty <f>  Repetition penalty (>1.0 discourages repeats, default: 1.0)\n"
        << "  --freq-penalty <f>    Frequency penalty per repeat occurrence (default: 0.0)\n"
        << "  --pres-penalty <f>    Presence penalty for seen tokens (default: 0.0)\n"
        << "  --backends-dir <dir>  Additional search directory for libsi_*.so plugins\n"
        << "  --disable <backend>   Disable a backend by name (cpu, vulkan, xdna, ...)\n"
        << "  --allow-cpu-vulkan    Include software Vulkan devices (e.g. llvmpipe)\n"
        << "  -v, --verbose         Enable verbose debug logging\n";
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start < s.size()) {
        auto comma = s.find(',', start);
        if (comma == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, comma - start));
        start = comma + 1;
    }
    return out;
}

void print_devices_json(const si::DeviceRegistry& reg) {
    const auto& devs = reg.devices();
    std::cout << "{\n  \"version\": \"" << SI_VERSION_STRING << "\",\n  \"devices\": [\n";
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& d = devs[i]->info();
        std::cout << "    {\n"
                  << "      \"id\": \"" << json_escape(d.id) << "\",\n"
                  << "      \"backend\": \"" << json_escape(d.backend_name) << "\",\n"
                  << "      \"kind\": \"" << si::device_kind_name(d.kind) << "\",\n"
                  << "      \"name\": \"" << json_escape(d.name) << "\",\n"
                  << "      \"vendor\": \"" << json_escape(d.vendor) << "\",\n"
                  << "      \"arch\": \"" << json_escape(d.arch) << "\",\n"
                  << "      \"mem_total_bytes\": " << d.mem_total_bytes << ",\n"
                  << "      \"mem_avail_bytes\": " << d.mem_avail_bytes << ",\n"
                  << "      \"unified_memory\": " << (d.unified_memory ? "true" : "false") << ",\n"
                  << "      \"supports_dmabuf\": " << (d.supports_dmabuf ? "true" : "false") << ",\n"
                  << "      \"coherent_host_group_id\": " << d.coherent_host_group_id << ",\n"
                  << "      \"compute_units\": " << d.compute_units << ",\n"
                  << "      \"clock_mhz\": " << d.clock_mhz << ",\n"
                  << "      \"bw_read_gbps\": " << std::fixed << std::setprecision(2) << d.bw_read_gbps << ",\n"
                  << "      \"tflops_f32\": " << std::fixed << std::setprecision(3) << d.tflops_f32 << ",\n"
                  << "      \"tflops_int8\": " << std::fixed << std::setprecision(2) << d.tflops_int8 << ",\n"
                  << "      \"supported_ops\": \"" << si::format_ops_bitmask(d.supported_ops) << "\",\n"
                  << "      \"supported_quants\": \"" << si::format_quants_bitmask(d.supported_quants) << "\",\n"
                  << "      \"extra_info\": \"" << json_escape(d.extra_info) << "\"\n"
                  << "    }" << (i + 1 < devs.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n  \"interconnect\": [\n";
    bool first = true;
    for (std::size_t i = 0; i < devs.size(); ++i) {
        for (std::size_t j = i + 1; j < devs.size(); ++j) {
            if (!first) std::cout << ",\n";
            first = false;
            const auto path = si::TransferEngine::select_path(*devs[i], *devs[j]);
            std::cout << "    {\"src\": \"" << json_escape(devs[i]->info().id)
                      << "\", \"dst\": \"" << json_escape(devs[j]->info().id)
                      << "\", \"path\": \"" << si::transfer_path_name(path) << "\"}";
        }
    }
    std::cout << "\n  ]\n}\n";
}

void print_devices_table(const si::DeviceRegistry& reg, bool probed) {
    const auto& devs = reg.devices();
    std::cout << "Smoothinfer " << SI_VERSION_STRING << " — Heterogeneous Device Inventory\n";
    std::cout << "Loaded backends:";
    for (const auto& b : reg.loaded_backends()) {
        std::cout << " " << b;
    }
    std::cout << "\n\n";

    std::cout << std::left
              << std::setw(11) << "ID"
              << std::setw(6)  << "Kind"
              << std::setw(12) << "Arch"
              << std::setw(11) << "Memory"
              << std::setw(9)  << "Domain"
              << std::setw(7)  << "Grp"
              << std::setw(12) << "BW(GB/s)"
              << std::setw(12) << "Compute"
              << "Name\n";
    std::cout << std::string(112, '-') << "\n";

    for (const si::Device* dev : devs) {
        const auto& d = dev->info();
        std::ostringstream bw_ss;
        if (probed && d.bw_read_gbps > 0.0) {
            bw_ss << std::fixed << std::setprecision(1) << d.bw_read_gbps;
        } else {
            bw_ss << "-";
        }

        std::ostringstream comp_ss;
        if (d.kind == si::DeviceKind::Npu && d.tflops_int8 > 0.0) {
            comp_ss << std::fixed << std::setprecision(1) << d.tflops_int8 << " TOPS";
        } else if (d.tflops_f32 > 0.0) {
            comp_ss << std::fixed << std::setprecision(2) << d.tflops_f32 << " TF32";
        } else if (d.tflops_int8 > 0.0) {
            comp_ss << std::fixed << std::setprecision(1) << d.tflops_int8 << " TOPS";
        } else {
            comp_ss << "-";
        }

        const std::string domain_str = d.unified_memory ? (d.supports_dmabuf ? "UMA+DMA" : "UMA")
                                                        : (d.supports_dmabuf ? "VRAM+DMA" : "VRAM");
        const std::string grp_str = d.coherent_host_group_id > 0
                                        ? ("G" + std::to_string(d.coherent_host_group_id))
                                        : "-";

        std::cout << std::left
                  << std::setw(11) << d.id
                  << std::setw(6)  << si::device_kind_name(d.kind)
                  << std::setw(12) << d.arch
                  << std::setw(11) << format_bytes_gib(d.mem_total_bytes)
                  << std::setw(9)  << domain_str
                  << std::setw(7)  << grp_str
                  << std::setw(12) << bw_ss.str()
                  << std::setw(12) << comp_ss.str()
                  << d.name << "\n";
    }

    std::cout << "\nDevice Details:\n";
    for (const si::Device* dev : devs) {
        const auto& d = dev->info();
        std::cout << "  [" << d.id << "] " << d.extra_info << "\n"
                  << "           ops=" << si::format_ops_bitmask(d.supported_ops)
                  << "  dtypes=" << si::format_quants_bitmask(d.supported_quants) << "\n";
    }

    // Zero-copy coherent host groups
    std::map<uint32_t, std::vector<std::string>> groups;
    for (const si::Device* dev : devs) {
        if (dev->info().coherent_host_group_id > 0) {
            groups[dev->info().coherent_host_group_id].push_back(dev->info().id);
        }
    }
    if (!groups.empty()) {
        std::cout << "\nCoherent Zero-Copy Memory Groups:\n";
        for (const auto& [gid, members] : groups) {
            std::cout << "  Group G" << gid << ": ";
            for (std::size_t i = 0; i < members.size(); ++i) {
                if (i > 0) std::cout << " <-> ";
                std::cout << members[i];
            }
            std::cout << "\n";
        }
    }

    // Interconnect matrix
    if (devs.size() > 1) {
        std::cout << "\nInterconnect Transfer Matrix:\n";
        for (std::size_t i = 0; i < devs.size(); ++i) {
            for (std::size_t j = i + 1; j < devs.size(); ++j) {
                const auto path = si::TransferEngine::select_path(*devs[i], *devs[j]);
                std::cout << "  " << std::left << std::setw(10) << devs[i]->info().id
                          << " <-> " << std::setw(10) << devs[j]->info().id
                          << " : " << si::transfer_path_name(path) << "\n";
            }
        }
    }
}

} // namespace


si::Device* resolve_multimodal_device(si::Device* embed_dev, si::DeviceRegistry& registry,
                                      const std::vector<si::Device*>& fallback_devs) {
    if (const char* vd = std::getenv("SI_VISION_DEVICE"); vd && *vd) {
        if (si::Device* d = registry.find_device(vd)) return d;
    }
    if (embed_dev && embed_dev->info().kind != si::DeviceKind::Cpu) {
        const std::size_t fb = embed_dev->query_free_mem_bytes();
        if (fb == 0u || fb >= (2048ull << 20)) return embed_dev;
    }
    if (si::Device* cpu = registry.find_device("cpu:0")) return cpu;
    return embed_dev ? embed_dev : (fallback_devs.empty() ? nullptr : fallback_devs.front());
}

bool attach_multimodal_encoders(si::TransformerModel& model, const si::ModelArchive& ar,
                                si::Device* embed_dev, si::DeviceRegistry& registry,
                                const std::vector<si::Device*>& fallback_devs,
                                const std::string& mmproj_path) {
    si::Device* mdev = resolve_multimodal_device(embed_dev, registry, fallback_devs);
    if (!mmproj_path.empty()) {
        if (!mdev) { std::cerr << "No device available for --mmproj\n"; return false; }
        bool loaded_any = false;
        auto venc_or = si::VisionEncoder::load(mmproj_path, *mdev);
        if (venc_or) { model.set_vision_encoder(std::move(*venc_or)); loaded_any = true; }
        auto aenc_or = si::AudioEncoder::load(mmproj_path, *mdev);
        if (aenc_or) { model.set_audio_encoder(std::move(*aenc_or)); loaded_any = true; }
        if (!loaded_any) {
            std::cerr << "Multimodal (--mmproj) load failed: vision=(" << venc_or.status().to_string()
                      << "), audio=(" << aenc_or.status().to_string() << ")\n";
            return false;
        }
        return true;
    }
    if (mdev) {
        if (!model.has_vision() && si::VisionEncoder::archive_has_vision_tower(ar)) {
            auto venc_or = si::VisionEncoder::load_embedded(ar, *mdev);
            if (venc_or) model.set_vision_encoder(std::move(*venc_or));
            else std::cerr << "Warning: embedded VisionEncoder load failed on " << mdev->info().id
                           << ": " << venc_or.status().to_string() << "\n";
        }
        if (!model.has_audio() && si::AudioEncoder::archive_has_audio_tower(ar)) {
            auto aenc_or = si::AudioEncoder::load_embedded(ar, *mdev);
            if (aenc_or) model.set_audio_encoder(std::move(*aenc_or));
            else std::cerr << "Warning: embedded AudioEncoder load failed on " << mdev->info().id
                           << ": " << aenc_or.status().to_string() << "\n";
        }
    }
    return true;
}

int main(int argc, char** argv) {
    bool show_devices = false;
    bool json_output = false;
    bool run_probe = true;
    bool serve_mode = false;
    std::string host = "0.0.0.0";
    uint16_t port = 8080;
    bool port_explicit = false;
    std::string unix_socket_path;
    uint32_t max_kv_slots = 12;
    uint32_t max_batch_size = 1;
    uint32_t prefill_chunk = 512;
    std::string inspect_path;
    std::string model_path;
    std::string model_alias;
    std::vector<std::string> embed_model_specs;
    std::string embed_alias;
    std::string embed_devices_csv;
    std::vector<std::string> rerank_model_specs;
    std::string rerank_alias;
    std::string rerank_devices_csv;
    bool cli_embed_mode = false;
    bool cli_rerank_mode = false;
    bool cli_raw_scores = false;
    uint32_t cli_max_length = 0u;
    std::string cli_query;
    std::vector<std::string> cli_docs;
    std::string cli_pooling;
    uint32_t cli_dimensions = 0u;
    std::string cli_task;
    std::string cli_instruction;
    uint32_t cli_top_n = 0u;
    std::string draft_model_path;
    std::string draft_devices_csv;
    uint32_t draft_k = 4;
    std::string mtp_model_path;
    int32_t mtp_depth = -1;
    std::string prompt;
    std::string devices_use_csv;
    std::string prefill_devices_csv;
    std::string decode_devices_csv;
    std::string split_csv_str;
    bool enable_hetero_tp = false;
    bool auto_parallel = false;
    bool enable_npu_hybrid = false;
    uint32_t npu_prefill_thresh = 4;
    bool enable_apu_hybrid = false;
    float apu_cpu_frac = 0.22f;
    uint32_t max_tokens = 64;
    uint32_t max_seq_len = 2048;
    si::KVDType kv_dtype = si::KVDType::F32;
    std::string lora_path;
    bool lora_merge = false;
    std::vector<std::string> cvec_specs;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    std::vector<std::string> audio_paths;
    std::vector<std::string> video_frame_paths;
    bool run_kld = false;
    std::string ref_model_path;
    si::KldEvalOptions kld_opts{};
    std::string ref_devices_csv = "cpu:0";
    si::KVDType ref_kv_dtype = si::KVDType::F32;
    si::SamplerConfig sampler_cfg{};
    si::EngineConfig config{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--version") {
            std::cout << "smoothinfer " << SI_VERSION_STRING << "\n";
            return 0;
        }
        if (arg == "--devices") {
            show_devices = true;
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg == "--no-probe") {
            run_probe = false;
        } else if (arg == "--reprobe") {
            config.probe.force_reprobe = true;
        } else if (arg == "--serve") {
            serve_mode = true;
        } else if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            port = static_cast<uint16_t>(std::stoul(argv[++i]));
            port_explicit = true;
        } else if (arg == "--unix-socket" && i + 1 < argc) {
            unix_socket_path = argv[++i];
        } else if (arg == "--max-kv-slots" && i + 1 < argc) {
            max_kv_slots = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--alias" && i + 1 < argc) {
            model_alias = argv[++i];
        } else if (arg == "--embed-model" && i + 1 < argc) {
            embed_model_specs.push_back(argv[++i]);
        } else if (arg == "--embed-alias" && i + 1 < argc) {
            embed_alias = argv[++i];
        } else if (arg == "--embed-devices" && i + 1 < argc) {
            embed_devices_csv = argv[++i];
        } else if (arg == "--rerank-model" && i + 1 < argc) {
            rerank_model_specs.push_back(argv[++i]);
        } else if (arg == "--rerank-alias" && i + 1 < argc) {
            rerank_alias = argv[++i];
        } else if (arg == "--rerank-devices" && i + 1 < argc) {
            rerank_devices_csv = argv[++i];
        } else if (arg == "--embed") {
            cli_embed_mode = true;
        } else if (arg == "--rerank") {
            cli_rerank_mode = true;
        } else if (arg == "--raw-scores") {
            cli_raw_scores = true;
        } else if (arg == "--max-length" && i + 1 < argc) {
            cli_max_length = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--query" && i + 1 < argc) {
            cli_query = argv[++i];
        } else if (arg == "--doc" && i + 1 < argc) {
            cli_docs.push_back(argv[++i]);
        } else if (arg == "--pooling" && i + 1 < argc) {
            cli_pooling = argv[++i];
        } else if (arg == "--dimensions" && i + 1 < argc) {
            cli_dimensions = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--task" && i + 1 < argc) {
            cli_task = argv[++i];
        } else if (arg == "--instruction" && i + 1 < argc) {
            cli_instruction = argv[++i];
        } else if (arg == "--top-n" && i + 1 < argc) {
            cli_top_n = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--draft-model" && i + 1 < argc) {
            draft_model_path = argv[++i];
        } else if (arg == "--draft-devices" && i + 1 < argc) {
            draft_devices_csv = argv[++i];
        } else if (arg == "--draft-k" && i + 1 < argc) {
            draft_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--mtp-model" && i + 1 < argc) {
            mtp_model_path = argv[++i];
        } else if (arg == "--mtp-depth" && i + 1 < argc) {
            mtp_depth = static_cast<int32_t>(std::stol(argv[++i]));
        } else if (arg == "--mtp" && i + 1 < argc) {
            setenv("SI_MTP_DRAFT", argv[++i], 1);
        } else if (arg == "--allow-cpu-vulkan") {
            config.allow_cpu_vulkan = true;
        } else if (arg == "-v" || arg == "--verbose") {
            config.verbose = true;
            si::set_log_level(si::LogLevel::Debug);
        } else if (arg == "--backends-dir" && i + 1 < argc) {
            config.backend_search_dirs.push_back(argv[++i]);
        } else if (arg == "--disable" && i + 1 < argc) {
            config.disabled_backends.push_back(argv[++i]);
        } else if (arg == "--inspect" && i + 1 < argc) {
            inspect_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--devices-use" && i + 1 < argc) {
            devices_use_csv = argv[++i];
        } else if (arg == "--prefill-devices" && i + 1 < argc) {
            prefill_devices_csv = argv[++i];
        } else if (arg == "--decode-devices" && i + 1 < argc) {
            decode_devices_csv = argv[++i];
        } else if (arg == "--max-batch-size" && i + 1 < argc) {
            max_batch_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--prefill-chunk" && i + 1 < argc) {
            prefill_chunk = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--split" && i + 1 < argc) {
            split_csv_str = argv[++i];
        } else if (arg == "--tp") {
            enable_hetero_tp = true;
        } else if (arg == "--auto-parallel") {
            auto_parallel = true;
        } else if (arg == "--npu-hybrid") {
            enable_npu_hybrid = true;
        } else if (arg == "--npu-prefill-thresh" && i + 1 < argc) {
            npu_prefill_thresh = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--apu-hybrid") {
            enable_apu_hybrid = true;
        } else if (arg == "--apu-cpu-frac" && i + 1 < argc) {
            apu_cpu_frac = std::stof(argv[++i]);
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-seq-len" && i + 1 < argc) {
            max_seq_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--kv-dtype" && i + 1 < argc) {
            const std::string kv_s = argv[++i];
            if (!si::parse_kv_dtype(kv_s, kv_dtype)) {
                std::cerr << "Invalid --kv-dtype '" << kv_s << "' (expected f32, f16, i8, i6r, i4r, fp8, mxfp8, mxfp4, nvfp4, q8-nvfp4, f16-nvfp4, q8-nvint4, f16-nvint4, q8-nvint4-j2p, or f16-nvint4-j2p)\n";
                return 2;
            }
        } else if ((arg == "--qs" || arg == "--quality-preset") && i + 1 < argc) {
            const std::string qs = argv[++i];
            auto set_env_var = [](const char* k, const char* v) {
#if defined(_WIN32)
                _putenv_s(k, v);
#else
                setenv(k, v, 1);
#endif
            };
            if (qs == "qs1" || qs == "QS1" || qs == "1") {
                kv_dtype = si::KVDType::Q8_NVFP4;
                set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "1");
            } else if (qs == "qs2" || qs == "QS2" || qs == "2") {
                kv_dtype = si::KVDType::Q8_NVFP4;
                set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "2");
            } else if (qs == "qs3" || qs == "QS3" || qs == "3") {
                kv_dtype = si::KVDType::Q8_NVINT4_J2P;
                set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "3");
            } else if (qs == "qs4" || qs == "QS4" || qs == "4") {
                kv_dtype = si::KVDType::F16_NVINT4_J2P;
                set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "3");
            } else if (qs == "auto" || qs == "AUTO" || qs == "qs-auto" || qs == "QS-AUTO" || qs == "qs_auto") {
                kv_dtype = si::KVDType::Q8_NVINT4_2P;
                set_env_var("SI_CUDA_NVFP4_GEMM_LEVELS", "auto");
            } else {
                std::cerr << "Invalid --qs '" << qs << "' (expected qs1, qs2, qs3, qs4, or auto)\n";
                return 2;
            }
        } else if (arg == "--lora" && i + 1 < argc) {
            lora_path = argv[++i];
        } else if (arg == "--lora-merge") {
            lora_merge = true;
        } else if (arg == "--cvec" && i + 1 < argc) {
            cvec_specs.push_back(argv[++i]);
        } else if (arg == "--mmproj" && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if (arg == "--audio" && i + 1 < argc) {
            audio_paths.push_back(argv[++i]);
        } else if (arg == "--video-frame" && i + 1 < argc) {
            video_frame_paths.push_back(argv[++i]);
        } else if (arg == "--kld") {
            run_kld = true;
        } else if (arg == "--ref-model" && i + 1 < argc) {
            ref_model_path = argv[++i];
        } else if (arg == "--kld-mode" && i + 1 < argc) {
            const std::string ms = argv[++i];
            if (ms == "prefill") kld_opts.mode = si::KldEvalOptions::Mode::PrefillBatch;
            else if (ms == "decode") kld_opts.mode = si::KldEvalOptions::Mode::ForcedDecode;
            else if (ms == "both") kld_opts.mode = si::KldEvalOptions::Mode::Both;
            else {
                std::cerr << "Invalid --kld-mode '" << ms << "' (expected prefill, decode, or both)\n";
                return 2;
            }
        } else if (arg == "--kld-prefix" && i + 1 < argc) {
            kld_opts.decode_prefix_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--ref-devices" && i + 1 < argc) {
            ref_devices_csv = argv[++i];
        } else if (arg == "--ref-kv-dtype" && i + 1 < argc) {
            const std::string kv_s = argv[++i];
            if (!si::parse_kv_dtype(kv_s, ref_kv_dtype)) {
                std::cerr << "Invalid --ref-kv-dtype '" << kv_s << "' (expected f32, f16, i8, i6r, i4r, fp8, mxfp8, mxfp4, nvfp4, q8-nvfp4, or f16-nvfp4)\n";
                return 2;
            }
        } else if (arg == "--temp" && i + 1 < argc) {
            sampler_cfg.temperature = std::stof(argv[++i]);
        } else if (arg == "--top-k" && i + 1 < argc) {
            sampler_cfg.top_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--top-p" && i + 1 < argc) {
            sampler_cfg.top_p = std::stof(argv[++i]);
        } else if (arg == "--min-p" && i + 1 < argc) {
            sampler_cfg.min_p = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            sampler_cfg.seed = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if ((arg == "--repeat-penalty" || arg == "--repetition-penalty") && i + 1 < argc) {
            sampler_cfg.repetition_penalty = std::stof(argv[++i]);
        } else if ((arg == "--freq-penalty" || arg == "--frequency-penalty") && i + 1 < argc) {
            sampler_cfg.frequency_penalty = std::stof(argv[++i]);
        } else if ((arg == "--pres-penalty" || arg == "--presence-penalty") && i + 1 < argc) {
            sampler_cfg.presence_penalty = std::stof(argv[++i]);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    if (!show_devices && !serve_mode && inspect_path.empty() && model_path.empty()) {
        print_usage();
        return 0;
    }

    si::DeviceRegistry registry;
    si::Status st = registry.discover(config);
    if (!st) {
        std::cerr << "Device discovery failed: " << st.to_string() << "\n";
        return 1;
    }

    if (show_devices) {
        if (run_probe) {
            si::probe_all_devices(registry.devices(), config.probe);
        }
        if (json_output) {
            print_devices_json(registry);
        } else {
            print_devices_table(registry, run_probe);
        }
        if (!serve_mode && inspect_path.empty() && model_path.empty()) return 0;
    }

    auto resolve_candidates_and_opts = [&](const std::string& dev_csv,
                                           const std::string& sp_csv,
                                           std::vector<si::Device*>& cands,
                                           si::PlacementOptions& popts) -> bool {
        if (!dev_csv.empty()) {
            popts.preserve_device_order = true;
            for (const auto& id : split_csv(dev_csv)) {
                si::Device* d = registry.find_device(id);
                if (!d) {
                    std::cerr << "Requested device not found: " << id << "\n";
                    return false;
                }
                cands.push_back(d);
            }
        } else {
            cands = registry.devices();
        }
        if (!sp_csv.empty()) {
            popts.preserve_device_order = true;
            for (const auto& rs : split_csv(sp_csv)) {
                popts.split_ratios.push_back(std::stod(rs));
            }
        }
        popts.enable_hetero_tp = enable_hetero_tp;
        popts.auto_parallel_mode = auto_parallel;
        popts.enable_npu_hybrid = enable_npu_hybrid;
        popts.npu_prefill_thresh = npu_prefill_thresh;
        popts.enable_apu_hybrid = enable_apu_hybrid;
        popts.apu_cpu_prefill_frac = apu_cpu_frac;
        if (!draft_model_path.empty() && si::Gemma4AssistantDrafter::is_gemma4_assistant_checkpoint(draft_model_path)) {
            popts.extra_vram_reserve_bytes = 896ull * 1024ull * 1024ull;
        }
        return true;
    };

    auto load_draft_model_if_requested = [&]() -> si::StatusOr<std::unique_ptr<si::TransformerModel>> {
        if (draft_model_path.empty()) return std::unique_ptr<si::TransformerModel>{};
        auto dar_or = si::load_model_archive(draft_model_path);
        if (!dar_or) return dar_or.status();
        std::vector<si::Device*> dcands;
        si::PlacementOptions dpopts{};
        if (!draft_devices_csv.empty()) {
            if (!resolve_candidates_and_opts(draft_devices_csv, "", dcands, dpopts)) {
                return si::Status::not_found("Requested draft device not found");
            }
        } else {
            // Default draft placement: prefer CPU auxiliary device if present, else registry default.
            if (si::Device* cpu = registry.find_device("cpu:0")) {
                dcands = {cpu};
                dpopts.preserve_device_order = true;
            } else {
                dcands = registry.devices();
            }
        }
        dpopts.enable_hetero_tp = false;
        dpopts.auto_parallel_mode = false;
        dpopts.enable_npu_hybrid = false;
        auto dplan_or = si::PlacementPlanner::plan((*dar_or)->config, dcands, dpopts);
        if (!dplan_or) return dplan_or.status();
        std::cout << "Loaded draft model '" << draft_model_path << "' (k=" << draft_k << ")\n"
                  << dplan_or->summary();
        return si::TransformerModel::load(**dar_or, *dplan_or, max_seq_len, kv_dtype);
    };

    if (serve_mode) {
        si::FleetSchedulerConfig sched_cfg{};
        sched_cfg.max_kv_slots = std::max<uint32_t>(1u, max_kv_slots);
        sched_cfg.max_batch_size = std::max<uint32_t>(1u, max_batch_size);
        sched_cfg.prefill_chunk_size = std::max<uint32_t>(16u, prefill_chunk);
        si::FleetScheduler scheduler(sched_cfg);
        if (!model_path.empty()) {
            auto ar_or = si::load_model_archive(model_path);
            if (!ar_or) {
                std::cerr << "Failed to load model '" << model_path << "': "
                          << ar_or.status().to_string() << "\n";
                return 1;
            }
            std::vector<si::Device*> cands;
            si::PlacementOptions popts{};
            if (!resolve_candidates_and_opts(devices_use_csv, split_csv_str, cands, popts)) return 1;
            auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, cands, popts);
            if (!plan_or) {
                std::cerr << "Placement planning failed: " << plan_or.status().to_string() << "\n";
                return 1;
            }
            auto m_or = si::TransformerModel::load(**ar_or, *plan_or, max_seq_len, kv_dtype);
            if (!m_or) {
                std::cerr << "Model load failed: " << m_or.status().to_string() << "\n";
                return 1;
            }
            if (!mtp_model_path.empty()) {
                const uint32_t d = (mtp_depth >= 0) ? static_cast<uint32_t>(mtp_depth) : 3u;
                si::Status mst = (*m_or)->load_mtp_model(mtp_model_path, d);
                if (!mst) {
                    std::cerr << "MTP model load failed: " << mst.to_string() << "\n";
                    return 1;
                }
            } else if (mtp_depth >= 0) {
                (*m_or)->set_mtp_depth(static_cast<uint32_t>(mtp_depth));
            }
            std::unique_ptr<si::TransformerModel> draft_ptr;
            if (!draft_model_path.empty() && si::DFlash2Drafter::is_dflash2_checkpoint(draft_model_path)) {
                si::Status dst = (*m_or)->load_dflash2_model(draft_model_path);
                if (!dst) {
                    std::cerr << "DFlash2 drafter load failed: " << dst.to_string() << "\n";
                    return 1;
                }
            } else if (!draft_model_path.empty() && si::Gemma4AssistantDrafter::is_gemma4_assistant_checkpoint(draft_model_path)) {
                si::Status dst = (*m_or)->load_gemma4_assistant_model(draft_model_path, draft_k, registry.find_device("cpu:0"));
                if (!dst) {
                    std::cerr << "Gemma4 assistant drafter load failed: " << dst.to_string() << "\n";
                    return 1;
                }
            } else {
                auto draft_or = load_draft_model_if_requested();
                if (!draft_or) {
                    std::cerr << "Draft model load failed: " << draft_or.status().to_string() << "\n";
                    return 1;
                }
                draft_ptr = std::move(*draft_or);
            }
            auto default_model_id = [](const std::string& p, const std::string& fallback) {
                std::string cleaned = p;
                while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
                std::string stem = std::filesystem::path(cleaned).stem().string();
                if (!stem.empty()) return stem;
                return fallback.empty() ? std::string("model") : fallback;
            };
            if (!attach_multimodal_encoders(**m_or, **ar_or, plan_or->embed_device, registry, cands, mmproj_path)) return 1;

            const std::string mid = !model_alias.empty()
                                        ? model_alias
                                        : default_model_id(model_path, (*ar_or)->config.name);
            std::cout << "Loaded chat model '" << mid << "'" << ((*m_or)->has_vision() ? " [vision]" : "")
                      << "\n" << plan_or->summary();
            st = scheduler.add_model(mid, "chat", std::move(*m_or), std::move(draft_ptr), draft_k);
            if (!st) {
                std::cerr << st.to_string() << "\n";
                return 1;
            }
        }
        auto parse_spec_alias_path = [](const std::string& spec, const std::string& explicit_alias,
                                        const std::string& fallback_name) -> std::pair<std::string, std::string> {
            std::string al;
            std::string path = spec;
            const auto eq = spec.find('=');
            if (eq != std::string::npos && eq > 0 && !std::filesystem::exists(spec)) {
                al = spec.substr(0, eq);
                path = spec.substr(eq + 1);
            }
            if (al.empty() && !explicit_alias.empty()) al = explicit_alias;
            if (al.empty()) {
                std::string cleaned = path;
                while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
                al = std::filesystem::path(cleaned).stem().string();
                if (al.empty()) al = fallback_name;
            }
            return {al, path};
        };

        for (std::size_t ei = 0; ei < embed_model_specs.size(); ++ei) {
            const std::string use_al = (ei == 0 && !embed_alias.empty()) ? embed_alias
                : (ei == 0 && model_path.empty() && rerank_model_specs.empty() ? model_alias : std::string{});
            auto [eid, epath] = parse_spec_alias_path(embed_model_specs[ei], use_al, "embeddings");
            auto ear_or = si::load_model_archive(epath);
            if (!ear_or) {
                std::cerr << "Failed to load embedding model '" << epath << "': " << ear_or.status().to_string() << "\n";
                return 1;
            }
            std::vector<si::Device*> ecands;
            si::PlacementOptions epopts{};
            if (!resolve_candidates_and_opts(embed_devices_csv.empty() ? devices_use_csv : embed_devices_csv, "", ecands, epopts)) return 1;
            auto eplan_or = si::PlacementPlanner::plan((*ear_or)->config, ecands, epopts);
            if (!eplan_or) {
                std::cerr << "Embedding placement failed: " << eplan_or.status().to_string() << "\n";
                return 1;
            }
            auto em_or = si::TransformerModel::load(**ear_or, *eplan_or, max_seq_len, kv_dtype);
            if (!em_or) {
                std::cerr << "Embedding load failed: " << em_or.status().to_string() << "\n";
                return 1;
            }
            std::cout << "Loaded embedding model '" << eid << "'\n" << eplan_or->summary();
            st = scheduler.add_model(eid, "embeddings", std::move(*em_or));
            if (!st) {
                std::cerr << st.to_string() << "\n";
                return 1;
            }
        }
        for (std::size_t ri = 0; ri < rerank_model_specs.size(); ++ri) {
            const std::string use_al = (ri == 0 && !rerank_alias.empty()) ? rerank_alias
                : (ri == 0 && model_path.empty() && embed_model_specs.empty() ? model_alias : std::string{});
            auto [rid, rpath] = parse_spec_alias_path(rerank_model_specs[ri], use_al, "rerank");
            auto rar_or = si::load_model_archive(rpath);
            if (!rar_or) {
                std::cerr << "Failed to load reranker model '" << rpath << "': " << rar_or.status().to_string() << "\n";
                return 1;
            }
            std::vector<si::Device*> rcands;
            si::PlacementOptions rpopts{};
            if (!resolve_candidates_and_opts(rerank_devices_csv.empty() ? devices_use_csv : rerank_devices_csv, "", rcands, rpopts)) return 1;
            auto rplan_or = si::PlacementPlanner::plan((*rar_or)->config, rcands, rpopts);
            if (!rplan_or) {
                std::cerr << "Reranker placement failed: " << rplan_or.status().to_string() << "\n";
                return 1;
            }
            auto rm_or = si::TransformerModel::load(**rar_or, *rplan_or, max_seq_len, kv_dtype);
            if (!rm_or) {
                std::cerr << "Reranker load failed: " << rm_or.status().to_string() << "\n";
                return 1;
            }
            std::cout << "Loaded reranker model '" << rid << "'\n" << rplan_or->summary();
            st = scheduler.add_model(rid, "rerank", std::move(*rm_or));
            if (!st) {
                std::cerr << st.to_string() << "\n";
                return 1;
            }
        }

        si::ApiRouter router(registry, scheduler);
        if (!unix_socket_path.empty()) {
            router.set_unix_socket_path(unix_socket_path);
        }
        si::HttpServer server;
        server.set_handler([&router](const si::HttpRequest& r, si::HttpResponseWriter& w) {
            router.handle(r, w);
        });
        const bool start_tcp = unix_socket_path.empty() || !port_explicit || port > 0;
        if (start_tcp) {
            st = server.start(host, port);
            if (!st) {
                std::cerr << "Failed to start HTTP server: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (!unix_socket_path.empty()) {
            st = server.start_unix(unix_socket_path);
            if (!st) {
                std::cerr << "Failed to start Unix Domain Socket server: " << st.to_string() << "\n";
                return 1;
            }
        }
        g_active_server = &server;
        std::signal(SIGINT, handle_shutdown_signal);
        std::signal(SIGTERM, handle_shutdown_signal);
        std::cout << "Smoothinfer server listening:";
        if (start_tcp) {
            std::cout << " http://" << host << ":" << server.bound_port();
        }
        if (!unix_socket_path.empty()) {
            std::cout << " unix://" << unix_socket_path;
        }
        std::cout << "\n  OpenAI:       /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/rerank, /v1/models"
                  << "\n  Anthropic:    /v1/messages"
                  << "\n  Aimee Native: /v1/native/banks, /v1/native/banks/delete (native_bank_id)"
                  << "\n  Ops:          /health, /metrics, /v1/devices\n" << std::flush;
        server.wait();
        g_active_server = nullptr;
        scheduler.shutdown();
        return 0;
    }

    const std::string target_path = !model_path.empty() ? model_path : inspect_path;
    auto archive_or = si::load_model_archive(target_path);
    if (!archive_or) {
        std::cerr << "Failed to load model '" << target_path << "': "
                  << archive_or.status().to_string() << "\n";
        return 1;
    }
    const auto& ar = **archive_or;
    const auto& mc = ar.config;

    std::vector<si::Device*> candidates;
    si::PlacementOptions popts{};
    if (!resolve_candidates_and_opts(devices_use_csv, split_csv_str, candidates, popts)) return 1;

    auto plan_or = si::PlacementPlanner::plan(mc, candidates, popts);
    if (!plan_or) {
        std::cerr << "Placement planning failed: " << plan_or.status().to_string() << "\n";
        return 1;
    }

    const bool has_cli_action = !prompt.empty() || cli_embed_mode || cli_rerank_mode;
    if (!inspect_path.empty() || !has_cli_action) {
        std::cout << "Model: " << (mc.name.empty() ? target_path : mc.name) << "\n"
                  << "  Format: " << si::model_format_name(ar.format)
                  << "  Arch: " << mc.arch << (mc.is_moe() ? " (MoE)" : " (Dense)") << "\n"
                  << "  Layers: " << mc.num_layers << "  Hidden: " << mc.hidden_size
                  << "  FFN: " << mc.intermediate_size
                  << "  Heads: " << mc.num_heads << "/" << mc.num_kv_heads
                  << " (hd=" << mc.head_dim << ")  Vocab: " << mc.vocab_size << "\n";
        if (mc.is_moe()) {
            std::cout << "  MoE: " << mc.num_experts << " experts, top-" << mc.num_experts_per_tok
                      << ", moe_ffn=" << mc.moe_intermediate_size << "\n";
        }
        std::cout << "  Tensors: " << ar.tensors.size()
                  << "  Total Weights: " << format_bytes_gib(ar.total_weight_bytes()) << "\n\n"
                  << plan_or->summary();
        if (model_path.empty() || !has_cli_action) return 0;
    }

    // Disaggregated Prefill / Decode execution mode (--prefill-devices + --decode-devices)
    if (!prefill_devices_csv.empty() && !decode_devices_csv.empty() && !prompt.empty()) {
        std::vector<si::Device*> pre_cands, dec_cands;
        si::PlacementOptions pre_popts{}, dec_popts{};
        if (!resolve_candidates_and_opts(prefill_devices_csv, "", pre_cands, pre_popts)) return 1;
        if (!resolve_candidates_and_opts(decode_devices_csv, "", dec_cands, dec_popts)) return 1;
        auto pre_plan = si::PlacementPlanner::plan(mc, pre_cands, pre_popts);
        auto dec_plan = si::PlacementPlanner::plan(mc, dec_cands, dec_popts);
        if (!pre_plan) { std::cerr << "Prefill placement failed: " << pre_plan.status().to_string() << "\n"; return 1; }
        if (!dec_plan) { std::cerr << "Decode placement failed: " << dec_plan.status().to_string() << "\n"; return 1; }
        auto pre_model = si::TransformerModel::load(ar, *pre_plan, max_seq_len, kv_dtype);
        auto dec_model = si::TransformerModel::load(ar, *dec_plan, max_seq_len, kv_dtype);
        if (!pre_model) { std::cerr << "Prefill model load failed: " << pre_model.status().to_string() << "\n"; return 1; }
        if (!dec_model) { std::cerr << "Decode model load failed: " << dec_model.status().to_string() << "\n"; return 1; }
        const auto p_ids = (*pre_model)->tokenizer().encode(prompt, ar.tokenizer.add_bos);
        if (p_ids.empty()) { std::cerr << "Empty prompt\n"; return 1; }

        std::cout << "[disagg] prefill=" << prefill_devices_csv
                  << " decode=" << decode_devices_csv
                  << " kv_dtype=" << si::kv_dtype_name(kv_dtype) << "\n"
                  << prompt << std::flush;
        si::DisaggregatedEngine disagg(**pre_model, **dec_model);
        auto gen_or = disagg.generate(p_ids, max_tokens, sampler_cfg, [&](int32_t tok) {
            if (!mc.is_eos_token(tok)) {
                std::cout << (*dec_model)->tokenizer().decode_token(tok) << std::flush;
            }
        });
        std::cout << "\n";
        if (!gen_or) { std::cerr << "Disaggregated generation failed: " << gen_or.status().to_string() << "\n"; return 1; }
        const auto& ds = disagg.stats();
        const double pre_tps = ds.prefill_ms > 0.0 ? (ds.prompt_tokens * 1000.0 / ds.prefill_ms) : 0.0;
        const double dec_tps = ds.decode_ms > 0.0 ? (ds.generated_tokens * 1000.0 / ds.decode_ms) : 0.0;
        std::cerr << "\n[disagg stats] prefill=" << ds.prompt_tokens << " tok ("
                  << std::fixed << std::setprecision(1) << pre_tps << " tok/s), "
                  << "kv_xfer=" << ds.kv_transfer_bytes << " B (" << std::setprecision(2) << ds.kv_transfer_ms << " ms), "
                  << "decode=" << ds.generated_tokens << " tok (" << std::setprecision(1) << dec_tps << " tok/s)\n";
        return 0;
    }
    (void)max_batch_size;
    (void)prefill_chunk;

    auto model_or = si::TransformerModel::load(ar, *plan_or, max_seq_len, kv_dtype);
    if (!model_or) {
        std::cerr << "Model weight load failed: " << model_or.status().to_string() << "\n";
        return 1;
    }
    auto& model = **model_or;
    if (!lora_path.empty()) {
        auto lora_or = si::LoraAdapter::load(lora_path);
        if (!lora_or) {
            std::cerr << "LoRA load failed: " << lora_or.status().to_string() << "\n";
            return 1;
        }
        if (lora_merge) {
            si::Status mst = model.merge_lora(**lora_or);
            if (!mst) {
                std::cerr << "LoRA merge failed: " << mst.to_string() << "\n";
                return 1;
            }
        } else {
            model.attach_lora((*lora_or)->name(), *lora_or);
            (void)model.set_active_lora((*lora_or)->name());
        }
    }
    for (const auto& cspec_s : cvec_specs) {
        auto spec_or = si::parse_cvec_spec(cspec_s);
        if (!spec_or) {
            std::cerr << "ControlVector spec error: " << spec_or.status().to_string() << "\n";
            return 1;
        }
        auto cv_or = si::ControlVector::load_gguf(spec_or->path, spec_or->scale, spec_or->mode);
        if (!cv_or) {
            std::cerr << "ControlVector load failed: " << cv_or.status().to_string() << "\n";
            return 1;
        }
        model.attach_control_vector(*cv_or);
    }
    if (cli_embed_mode) {
        const std::string embed_input = !prompt.empty() ? prompt : cli_query;
        if (embed_input.empty()) {
            std::cerr << "--embed requires --prompt <text> (or --query <text>)\n";
            return 1;
        }
        std::string txt = cli_instruction.empty() ? embed_input : ("Instruct: " + cli_instruction + "\nQuery: " + embed_input);
        std::vector<int32_t> eids = model.tokenizer().encode(txt, !mc.use_bidirectional_attn && !mc.append_eos_for_embed);
        if (mc.use_bidirectional_attn) {
            const int32_t cls_id = model.tokenizer().token_to_id("[CLS]") >= 0
                ? model.tokenizer().token_to_id("[CLS]") : model.tokenizer().token_to_id("<s>");
            const int32_t sep_id = model.tokenizer().token_to_id("[SEP]") >= 0
                ? model.tokenizer().token_to_id("[SEP]") : model.tokenizer().token_to_id("</s>");
            if (cls_id >= 0 && (eids.empty() || eids.front() != cls_id)) eids.insert(eids.begin(), cls_id);
            if (sep_id >= 0 && (eids.empty() || eids.back() != sep_id)) eids.push_back(sep_id);
        }
        si::TransformerModel::EmbedOptions eo;
        if (cli_pooling == "mean") eo.pooling = si::ModelConfig::PoolingType::Mean;
        else if (cli_pooling == "cls") eo.pooling = si::ModelConfig::PoolingType::Cls;
        else if (cli_pooling == "last") eo.pooling = si::ModelConfig::PoolingType::Last;
        else if (cli_pooling == "none") eo.pooling = si::ModelConfig::PoolingType::None;
        eo.dimensions = cli_dimensions;
        eo.task = cli_task;
        auto eout_or = model.embed_ex(eids, eo);
        if (!eout_or) { std::cerr << "Embedding failed: " << eout_or.status().to_string() << "\n"; return 1; }
        std::cout << "[";
        for (std::size_t i = 0; i < eout_or->embedding.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << std::fixed << std::setprecision(6) << eout_or->embedding[i];
        }
        std::cout << "]\n";
        return 0;
    }
    if (cli_rerank_mode) {
        if (cli_query.empty() || cli_docs.empty()) {
            std::cerr << "--rerank requires --query <text> and at least one --doc <text>\n";
            return 1;
        }
        si::TransformerModel::RerankOptions ro;
        ro.instruction = cli_instruction;
        ro.top_n = cli_top_n;
        ro.max_length = cli_max_length;
        ro.task = cli_task;
        ro.apply_sigmoid = !cli_raw_scores;
        auto rout_or = model.rerank(cli_query, cli_docs, ro);
        if (!rout_or) { std::cerr << "Rerank failed: " << rout_or.status().to_string() << "\n"; return 1; }
        for (const auto& item : rout_or->results) {
            std::cout << "[" << item.index << "] score=" << std::fixed << std::setprecision(6)
                      << item.score << " raw=" << item.raw_score << " | " << cli_docs[item.index] << "\n";
        }
        return 0;
    }

    const auto prompt_ids = model.tokenizer().encode(prompt, ar.tokenizer.add_bos);
    if (prompt_ids.empty()) {
        std::cerr << "Tokenizer produced empty prompt token sequence\n";
        return 1;
    }

    if (!image_paths.empty() || !audio_paths.empty() || !video_frame_paths.empty()) {
        if (!attach_multimodal_encoders(model, ar, plan_or->embed_device, registry, candidates, mmproj_path)) return 1;
        if ((!image_paths.empty() || !video_frame_paths.empty()) && !model.has_vision()) {
            std::cerr << "Model has no embedded vision tower; pass --mmproj <path>\n";
            return 1;
        }
        if (!audio_paths.empty() && !model.has_audio()) {
            std::cerr << "Model has no embedded audio tower; pass --mmproj <path>\n";
            return 1;
        }
        std::vector<si::RgbImage> imgs;
        imgs.reserve(image_paths.size());
        for (const auto& ip : image_paths) {
            auto img_or = si::RgbImage::load_file(ip);
            if (!img_or) { std::cerr << "Image load failed (" << ip << "): " << img_or.status().to_string() << "\n"; return 1; }
            imgs.push_back(std::move(*img_or));
        }
        std::vector<si::AudioClip> auds;
        auds.reserve(audio_paths.size());
        for (const auto& ap : audio_paths) {
            auto aud_or = si::AudioClip::load_file(ap);
            if (!aud_or) { std::cerr << "Audio load failed (" << ap << "): " << aud_or.status().to_string() << "\n"; return 1; }
            auds.push_back(std::move(*aud_or));
        }
        std::vector<std::vector<si::RgbImage>> vids;
        if (!video_frame_paths.empty()) {
            std::vector<si::RgbImage> vf;
            vf.reserve(video_frame_paths.size());
            for (const auto& fp : video_frame_paths) {
                auto img_or = si::RgbImage::load_file(fp);
                if (!img_or) { std::cerr << "Video frame load failed (" << fp << "): " << img_or.status().to_string() << "\n"; return 1; }
                vf.push_back(std::move(*img_or));
            }
            vids.push_back(std::move(vf));
        }
        auto mm_or = model.prepare_multimodal_prompt(prompt, imgs, ar.tokenizer.add_bos, auds, vids);
        if (!mm_or) { std::cerr << "Multimodal preparation failed: " << mm_or.status().to_string() << "\n"; return 1; }

        std::cout << "[multimodal] encoded image=" << mm_or->vision_tokens
                  << " audio=" << mm_or->audio_tokens
                  << " video=" << mm_or->video_tokens
                  << " (" << mm_or->total_tokens << " total)\n" << std::flush;
        model.reset_kv();
        model.reset_recurrent_state();
        auto logits_or = model.forward_embeddings_with_tokens(mm_or->embeddings, mm_or->tokens, 0);
        if (!logits_or) { std::cerr << "Multimodal prefill failed: " << logits_or.status().to_string() << "\n"; return 1; }
        si::Sampler sampler(sampler_cfg);
        int32_t next_tok = sampler.sample(*logits_or);
        uint32_t pos = mm_or->total_tokens;
        for (uint32_t step = 0; step < max_tokens; ++step) {
            if (mc.is_eos_token(next_tok)) break;
            std::cout << model.tokenizer().decode_token(next_tok) << std::flush;
            if (step + 1u >= max_tokens) break;
            auto sl = model.forward(std::span<const int32_t>(&next_tok, 1), pos++);
            if (!sl) { std::cerr << "Decode failed: " << sl.status().to_string() << "\n"; return 1; }
            next_tok = sampler.sample(*sl);
        }
        std::cout << "\n";
        return 0;
    }

    if (run_kld) {
        if (ref_model_path.empty() && !devices_use_csv.empty() && ref_devices_csv == devices_use_csv) {
            auto kld_or = si::evaluate_model_kv_kld(model, ref_kv_dtype, kv_dtype, prompt_ids, kld_opts);
            if (!kld_or) {
                std::cerr << "Isolated KV KLD evaluation failed: " << kld_or.status().to_string() << "\n";
                return 1;
            }
            std::cout << "[Isolated Single-Model KV KLD] devices=" << devices_use_csv
                      << " ref_kv=" << si::kv_dtype_name(ref_kv_dtype)
                      << " cand_kv=" << si::kv_dtype_name(kv_dtype) << "\n";
            std::cout << kld_or->format_table();
            const auto& cs = model.stats();
            std::cout << "Execution Telemetry (GEMM dispatches):\n"
                      << "  cand: nvfp4_w4a4=" << cs.gemm_native_nvfp4_w4a4
                      << " nvfp4_w4a8=" << cs.gemm_native_nvfp4_w4a8
                      << " nvfp4_w4a16=" << cs.gemm_native_nvfp4_w4a16
                      << " native_w8a8=" << cs.gemm_native_w8a8
                      << " f16_compat=" << cs.gemm_f16_compat_fallback << "\n";
            return 0;
        }
        std::vector<si::Device*> ref_cands;
        si::PlacementOptions ref_popts{};
        if (!resolve_candidates_and_opts(ref_devices_csv, "", ref_cands, ref_popts)) return 1;
        ref_popts.enable_hetero_tp = false;
        ref_popts.auto_parallel_mode = false;

        std::unique_ptr<si::ModelArchive> ref_ar_owned;
        const si::ModelArchive* ref_ar_ptr = &ar;
        if (!ref_model_path.empty()) {
            auto rar_or = si::load_model_archive(ref_model_path);
            if (!rar_or) {
                std::cerr << "Reference model archive load failed: " << rar_or.status().to_string() << "\n";
                return 1;
            }
            if ((*rar_or)->config.vocab_size != mc.vocab_size) {
                std::cerr << "Reference model vocab_size (" << (*rar_or)->config.vocab_size
                          << ") != candidate vocab_size (" << mc.vocab_size << ")\n";
                return 1;
            }
            ref_ar_owned = std::move(*rar_or);
            ref_ar_ptr = ref_ar_owned.get();
        }
        auto ref_plan_or = si::PlacementPlanner::plan(ref_ar_ptr->config, ref_cands, ref_popts);
        if (!ref_plan_or) {
            std::cerr << "Reference placement failed: " << ref_plan_or.status().to_string() << "\n";
            return 1;
        }
        auto ref_model_or = si::TransformerModel::load(*ref_ar_ptr, *ref_plan_or, max_seq_len, ref_kv_dtype);
        if (!ref_model_or) {
            std::cerr << "Reference model load failed: " << ref_model_or.status().to_string() << "\n";
            return 1;
        }
        auto kld_or = si::evaluate_model_kld(**ref_model_or, model, prompt_ids, kld_opts);
        if (!kld_or) {
            std::cerr << "KLD evaluation failed: " << kld_or.status().to_string() << "\n";
            return 1;
        }
        std::cout << kld_or->format_table();
        const auto& cs = model.stats();
        const auto& rs = (*ref_model_or)->stats();
        std::cout << "Execution Telemetry (GEMM dispatches):\n"
                  << "  cand: nvfp4_w4a4=" << cs.gemm_native_nvfp4_w4a4
                  << " nvfp4_w4a8=" << cs.gemm_native_nvfp4_w4a8
                  << " nvfp4_w4a16=" << cs.gemm_native_nvfp4_w4a16
                  << " native_w8a8=" << cs.gemm_native_w8a8
                  << " f16_compat=" << cs.gemm_f16_compat_fallback << "\n"
                  << "  ref : nvfp4_w4a4=" << rs.gemm_native_nvfp4_w4a4
                  << " nvfp4_w4a8=" << rs.gemm_native_nvfp4_w4a8
                  << " nvfp4_w4a16=" << rs.gemm_native_nvfp4_w4a16
                  << " native_w8a8=" << rs.gemm_native_w8a8
                  << " f16_compat=" << rs.gemm_f16_compat_fallback << "\n";
        return 0;
    }

    if (!mtp_model_path.empty()) {
        const uint32_t d = (mtp_depth >= 0) ? static_cast<uint32_t>(mtp_depth) : 3u;
        si::Status mst = model.load_mtp_model(mtp_model_path, d);
        if (!mst) {
            std::cerr << "MTP model load failed: " << mst.to_string() << "\n";
            return 1;
        }
    } else if (mtp_depth >= 0) {
        model.set_mtp_depth(static_cast<uint32_t>(mtp_depth));
    }

    if (!draft_model_path.empty() && si::DFlash2Drafter::is_dflash2_checkpoint(draft_model_path)) {
        si::Status dst = model.load_dflash2_model(draft_model_path);
        if (!dst) {
            std::cerr << "DFlash2 drafter load failed: " << dst.to_string() << "\n";
            return 1;
        }
        draft_model_path.clear();
    } else if (!draft_model_path.empty() && si::Gemma4AssistantDrafter::is_gemma4_assistant_checkpoint(draft_model_path)) {
        si::Status dst = model.load_gemma4_assistant_model(draft_model_path, draft_k, registry.find_device("cpu:0"));
        if (!dst) {
            std::cerr << "Gemma4 assistant drafter load failed: " << dst.to_string() << "\n";
            return 1;
        }
        draft_model_path.clear();
    }

    std::cout << plan_or->summary() << "\n" << prompt << std::flush;
    if (!draft_model_path.empty()) {
        auto draft_or = load_draft_model_if_requested();
        if (!draft_or) {
            std::cerr << "Draft model load failed: " << draft_or.status().to_string() << "\n";
            return 1;
        }
        si::SpeculativeDecoder spec(model, **draft_or, draft_k);
        si::Timer spec_timer;
        auto gen_or = spec.generate(prompt_ids, max_tokens, [&](int32_t tok) {
            if (!mc.is_eos_token(tok)) {
                std::cout << model.tokenizer().decode_token(tok) << std::flush;
            }
        });
        std::cout << "\n";
        if (!gen_or) {
            std::cerr << "Speculative generation failed: " << gen_or.status().to_string() << "\n";
            return 1;
        }
        (void)spec_timer;
        const auto& ss = spec.stats();
        const double sp_pp = ss.prefill_ms > 0.0 ? (static_cast<double>(ss.prompt_tokens) * 1000.0 / ss.prefill_ms) : 0.0;
        const double sp_tg = ss.decode_ms > 0.0 ? (static_cast<double>(ss.total_generated) * 1000.0 / ss.decode_ms) : 0.0;
        std::cerr << "\n[speculative] prompt=" << ss.prompt_tokens << " tok (" << std::fixed
                  << std::setprecision(1) << sp_pp << " tok/s), generated=" << ss.total_generated
                  << " tok (" << sp_tg << " tok/s), rounds=" << ss.verify_rounds
                  << " accepted=" << ss.draft_accepted << "/" << ss.draft_proposed
                  << " (" << (ss.acceptance_rate() * 100.0)
                  << "%) bonus=" << ss.bonus_tokens << "\n";
        return 0;
    }

    auto gen_or = model.generate(prompt_ids, max_tokens, sampler_cfg, [&](int32_t tok) {
        if (!mc.is_eos_token(tok)) {
            std::cout << model.tokenizer().decode_token(tok) << std::flush;
        }
    });
    std::cout << "\n";
    if (!gen_or) {
        std::cerr << "Generation failed: " << gen_or.status().to_string() << "\n";
        return 1;
    }

    const auto& stats = model.stats();
    const double prefill_tps = stats.prefill_ms > 0.0
                                   ? (stats.prompt_tokens * 1000.0 / stats.prefill_ms)
                                   : 0.0;
    const double decode_tps = stats.decode_ms > 0.0
                                  ? (stats.generated_tokens * 1000.0 / stats.decode_ms)
                                  : 0.0;
    std::cerr << "\n[stats] prompt=" << stats.prompt_tokens << " tok (" << std::fixed
              << std::setprecision(1) << prefill_tps << " tok/s), generated="
              << stats.generated_tokens << " tok (" << decode_tps << " tok/s), "
              << "cross_dev_xfers=" << stats.cross_device_transfers
              << " (" << stats.cross_device_bytes << " B)";
    const uint64_t tier_total = stats.moe_gpu_cache_hits + stats.moe_ram_cache_hits + stats.moe_nvme_cache_hits;
    if (tier_total > 0) {
        const double inv = 100.0 / static_cast<double>(tier_total);
        std::cerr << ", tiers[VRAM=" << stats.moe_gpu_cache_hits << " (" << std::setprecision(1)
                  << (stats.moe_gpu_cache_hits * inv) << "%), RAM=" << stats.moe_ram_cache_hits
                  << " (" << (stats.moe_ram_cache_hits * inv) << "%), NVMe=" << stats.moe_nvme_cache_hits
                  << " (" << (stats.moe_nvme_cache_hits * inv) << "%), vram_promos=" << stats.moe_expert_promotions << "]";
    }
    if (model.has_dflash2() && model.dflash2_stats().steps > 0) {
        const auto& ds = model.dflash2_stats();
        std::cerr << ", dflash2[steps=" << ds.steps
                  << " acc=" << ds.accepted << "/" << ds.proposed
                  << " (" << std::setprecision(1) << (ds.acceptance_rate() * 100.0) << "%)"
                  << " tok/step=" << std::setprecision(2) << ds.avg_tokens_per_step();
        if (ds.verify_ms > 0.0 || ds.query_ms > 0.0) {
            std::cerr << " ctx=" << std::setprecision(1) << ds.context_ms
                      << "ms qry=" << ds.query_ms
                      << "ms head=" << ds.head_ms
                      << "ms sel=" << ds.select_ms
                      << "ms ver=" << ds.verify_ms << "ms";
        }
        std::cerr << "]";
    }
    if (model.has_gemma4_assistant() && model.gemma4_assistant_stats().steps > 0) {
        const auto& gs = model.gemma4_assistant_stats();
        std::cerr << ", g4_asst[steps=" << gs.steps
                  << " acc=" << gs.accepted << "/" << gs.proposed
                  << " (" << std::setprecision(1) << (gs.acceptance_rate() * 100.0) << "%)"
                  << " tok/step=" << std::setprecision(2) << gs.avg_tokens_per_step()
                  << " draft=" << std::setprecision(1) << gs.draft_ms
                  << "ms ver=" << gs.verify_ms << "ms]";
    }
    if (model.mtp_stats().verify_steps > 0) {
        const auto& ms = model.mtp_stats();
        std::cerr << ", mtp[acc=" << ms.tokens_accepted << "/" << ms.tokens_drafted
                  << " (" << std::setprecision(1) << (ms.acceptance_rate() * 100.0)
                  << "%), tok/step=" << std::setprecision(2) << ms.avg_tokens_per_step() << "]";
    } else if (stats.mtp_drafted_tokens > 0) {
        const double acc_pct = 100.0 * static_cast<double>(stats.mtp_accepted_tokens) /
                               static_cast<double>(stats.mtp_drafted_tokens);
        const double avg_step = stats.mtp_verify_steps > 0
                                    ? static_cast<double>(stats.mtp_accepted_tokens + stats.mtp_verify_steps) /
                                          static_cast<double>(stats.mtp_verify_steps)
                                    : 1.0;
        std::cerr << ", mtp[acc=" << stats.mtp_accepted_tokens << "/" << stats.mtp_drafted_tokens
                  << " (" << std::setprecision(1) << acc_pct << "%), tok/step="
                  << std::setprecision(2) << avg_step << "]";
    }
    std::cerr << "\n";
    return 0;
}
