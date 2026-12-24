#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "smoothinfer/status.h"

namespace si {

// Steering mode (adapted from Smooth-Radiance core/cvec.h):
//   Project: orthogonal projection  h <- h - s_l * (h . v_l) * v_l   (unit-norm v_l)
//   Add:     linear steering        h <- h + s_l * v_l
enum class CvecMode : uint32_t {
    Project = 0,
    Add     = 1,
};

struct CvecSpec {
    std::string path;
    float scale = 1.0f;
    CvecMode mode = CvecMode::Project;
};

// Parses "<path>[:<scale>[:project|add]]" CLI control-vector specification.
StatusOr<CvecSpec> parse_cvec_spec(const std::string& spec);

class ControlVector {
public:
    struct LayerDir {
        std::vector<float> vec;  // [hidden_size] (unit-normalized if mode == Project)
        float scale = 1.0f;
    };

    // Loads a llama.cpp / Smooth-Radiance control vector GGUF ("direction.<l>" tensors).
    static StatusOr<std::shared_ptr<ControlVector>> load_gguf(
        const std::string& path, float scale = 1.0f, CvecMode mode = CvecMode::Project);

    // Programmatic builder for in-memory steering vectors & tests.
    static std::shared_ptr<ControlVector> create(
        const std::string& name, uint32_t hidden_size,
        float scale = 1.0f, CvecMode mode = CvecMode::Project);

    void set_layer_direction(uint32_t layer, std::vector<float> dir, float layer_scale = 1.0f);

    const std::string& name() const noexcept { return name_; }
    uint32_t hidden_size() const noexcept { return hidden_size_; }
    CvecMode mode() const noexcept { return mode_; }
    float scale() const noexcept { return global_scale_; }
    std::size_t num_layers() const noexcept { return layers_.size(); }
    bool has_layer(uint32_t layer) const noexcept { return layers_.find(layer) != layers_.end(); }

    // Applies steering in-place to hidden[seq_q, hidden_size] after layer `layer`.
    void apply_inplace(uint32_t layer, float* hidden, uint32_t seq_q) const noexcept;

private:
    std::string name_;
    uint32_t hidden_size_ = 0;
    float global_scale_ = 1.0f;
    CvecMode mode_ = CvecMode::Project;
    std::unordered_map<uint32_t, LayerDir> layers_;
};

} // namespace si
