#include "runtime/cvec.h"

#include <cmath>
#include <cstring>
#include <filesystem>

#include "core/log.h"
#include "model/model_config.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

void normalize_unit(std::vector<float>& v) noexcept {
    double ss = 0.0;
    for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
    if (ss > 1e-24) {
        const float inv = static_cast<float>(1.0 / std::sqrt(ss));
        for (float& x : v) x *= inv;
    }
}

} // namespace

StatusOr<CvecSpec> parse_cvec_spec(const std::string& spec) {
    if (spec.empty()) return Status::invalid_argument("Empty --cvec specification");
    CvecSpec out;

    // Split from the right on ':' so paths with colons work cleanly.
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= spec.size()) {
        auto pos = spec.find(':', start);
        if (pos == std::string::npos) {
            parts.push_back(spec.substr(start));
            break;
        }
        parts.push_back(spec.substr(start, pos - start));
        start = pos + 1;
    }

    if (parts.size() == 1) {
        out.path = parts[0];
    } else if (parts.size() == 2) {
        out.path = parts[0];
        if (parts[1] == "project") {
            out.mode = CvecMode::Project;
        } else if (parts[1] == "add") {
            out.mode = CvecMode::Add;
        } else {
            try {
                out.scale = std::stof(parts[1]);
            } catch (...) {
                return Status::invalid_argument("Invalid --cvec scale: " + parts[1]);
            }
        }
    } else {
        const std::string& mode_s = parts.back();
        const std::string& scale_s = parts[parts.size() - 2];
        if (mode_s == "project") out.mode = CvecMode::Project;
        else if (mode_s == "add") out.mode = CvecMode::Add;
        else return Status::invalid_argument("Invalid --cvec mode (expected project or add): " + mode_s);
        try {
            out.scale = std::stof(scale_s);
        } catch (...) {
            return Status::invalid_argument("Invalid --cvec scale: " + scale_s);
        }
        out.path.clear();
        for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
            if (i > 0) out.path += ':';
            out.path += parts[i];
        }
    }
    return out;
}

std::shared_ptr<ControlVector> ControlVector::create(
    const std::string& name, uint32_t hidden_size, float scale, CvecMode mode) {
    auto cv = std::make_shared<ControlVector>();
    cv->name_ = name;
    cv->hidden_size_ = hidden_size;
    cv->global_scale_ = scale;
    cv->mode_ = mode;
    return cv;
}

void ControlVector::set_layer_direction(uint32_t layer, std::vector<float> dir, float layer_scale) {
    if (hidden_size_ == 0) hidden_size_ = static_cast<uint32_t>(dir.size());
    if (dir.size() != hidden_size_) return;
    if (mode_ == CvecMode::Project) {
        normalize_unit(dir);
    }
    layers_[layer] = LayerDir{.vec = std::move(dir), .scale = layer_scale};
}

StatusOr<std::shared_ptr<ControlVector>> ControlVector::load_gguf(
    const std::string& path, float scale, CvecMode mode) {
    auto ar_or = si::load_model_archive(path);
    if (!ar_or) return ar_or.status();
    const auto& ar = **ar_or;

    auto cv = std::make_shared<ControlVector>();
    cv->name_ = std::filesystem::path(path).filename().string();
    cv->global_scale_ = scale;
    cv->mode_ = mode;

    for (const auto& [tname, wt] : ar.tensors) {
        if (tname.rfind("direction.", 0) != 0) continue;
        uint32_t layer_idx = 0;
        try {
            layer_idx = static_cast<uint32_t>(std::stoul(tname.substr(10)));
        } catch (...) {
            continue;
        }
        uint64_t n = 1;
        for (int64_t d : wt.shape) n *= static_cast<uint64_t>(d);
        if (wt.shape.empty() || n == 0) continue;
        if (cv->hidden_size_ == 0) {
            cv->hidden_size_ = static_cast<uint32_t>(n);
        } else if (cv->hidden_size_ != static_cast<uint32_t>(n)) {
            return Status::invalid_argument("ControlVector dimension mismatch at " + tname);
        }
        std::vector<float> dir(static_cast<std::size_t>(n));
        dequantize_row(wt.dtype, wt.data, dir.data(), static_cast<uint32_t>(n));
        if (wt.tensor_scale != 1.0f) {
            for (float& v : dir) v *= wt.tensor_scale;
        }
        cv->set_layer_direction(layer_idx, std::move(dir), 1.0f);
    }

    if (cv->layers_.empty()) {
        return Status::invalid_argument("No 'direction.<layer>' tensors found in control vector: " + path);
    }
    SI_LOG_INFO("Loaded ControlVector '%s': %zu steered layers, dim=%u, scale=%.3f, mode=%s",
                cv->name_.c_str(), cv->layers_.size(), cv->hidden_size_, cv->global_scale_,
                cv->mode_ == CvecMode::Project ? "project" : "add");
    return cv;
}

void ControlVector::apply_inplace(uint32_t layer, float* hidden, uint32_t seq_q) const noexcept {
    auto it = layers_.find(layer);
    if (it == layers_.end() || !hidden || seq_q == 0 || hidden_size_ == 0) return;

    const LayerDir& ld = it->second;
    const float s = global_scale_ * ld.scale;
    if (s == 0.0f) return;

    const float* v = ld.vec.data();
    const uint32_t H = hidden_size_;

    if (mode_ == CvecMode::Project) {
        // Orthogonal projection: h <- h - s * (h . v) * v
        for (uint32_t t = 0; t < seq_q; ++t) {
            float* row = hidden + static_cast<std::size_t>(t) * H;
            float dot = 0.0f;
            for (uint32_t d = 0; d < H; ++d) dot += row[d] * v[d];
            const float coeff = s * dot;
            for (uint32_t d = 0; d < H; ++d) row[d] -= coeff * v[d];
        }
    } else {
        // Additive steering: h <- h + s * v
        for (uint32_t t = 0; t < seq_q; ++t) {
            float* row = hidden + static_cast<std::size_t>(t) * H;
            for (uint32_t d = 0; d < H; ++d) row[d] += s * v[d];
        }
    }
}

} // namespace si
