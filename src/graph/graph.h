#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/tensor.h"

namespace si {

enum class OpKind : uint32_t {
    Embedding = 0,
    RmsNorm,
    Gemm,
    Rope,
    SiluMul,
    Softmax,
    Attention,
    Add,
    ScaleAdd,
    BiasAdd,
    MoeRoute,
    Transfer,
};

inline const char* op_kind_name(OpKind k) noexcept {
    switch (k) {
        case OpKind::Embedding: return "Embedding";
        case OpKind::RmsNorm:   return "RmsNorm";
        case OpKind::Gemm:      return "Gemm";
        case OpKind::Rope:      return "Rope";
        case OpKind::SiluMul:   return "SiluMul";
        case OpKind::Softmax:   return "Softmax";
        case OpKind::Attention: return "Attention";
        case OpKind::Add:       return "Add";
        case OpKind::ScaleAdd:  return "ScaleAdd";
        case OpKind::BiasAdd:   return "BiasAdd";
        case OpKind::MoeRoute:  return "MoeRoute";
        case OpKind::Transfer:  return "Transfer";
    }
    return "Unknown";
}

struct GraphNode {
    uint32_t id = 0;
    OpKind op = OpKind::Add;
    std::string label;
    Device* device = nullptr;
    Device* dst_device = nullptr;  // Non-null only for OpKind::Transfer
    std::vector<uint32_t> inputs;
    TensorDesc output_desc{};
};

struct ComputeGraph {
    std::vector<GraphNode> nodes;

    uint32_t add_node(OpKind op, std::string label, Device* dev,
                      std::vector<uint32_t> inputs, TensorDesc out_desc,
                      Device* dst_dev = nullptr) {
        const uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.push_back(GraphNode{
            .id = id,
            .op = op,
            .label = std::move(label),
            .device = dev,
            .dst_device = dst_dev,
            .inputs = std::move(inputs),
            .output_desc = out_desc,
        });
        return id;
    }
};

} // namespace si
