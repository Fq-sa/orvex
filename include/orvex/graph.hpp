#pragma once

#include "abi.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace orvex {

enum class OpKind : uint16_t {
    Input = 0,
    Const,
    Neg,
    Exp,
    Relu,
    Silu,
    Gelu,
    Rsqrt,
    Add,
    Sub,
    Mul,
    Div,
    RMSNorm,
    FlashAttn,
    CrossEntropy,
    MatMul,
    FusedSwiGLU,
    FusedSwiGLUAdd,
    FusedGemmBias,
    FusedElementwise
};

struct IRNode {
    uint32_t id = 0;
    OpKind op = OpKind::Input;
    std::vector<uint32_t> inputs;
    std::vector<int64_t> shape;
    float scalar = 0.0f;
    uint64_t structural_hash = 0;
    std::string debug_name;
    std::vector<uint32_t> fused_subgraph;
    std::vector<uint32_t> external_inputs;
};

struct RewriteStats {
    size_t original_nodes = 0;
    size_t optimized_nodes = 0;
    size_t algebraic_fusions = 0;
    size_t elementwise_chains_fused = 0;
    size_t hash_cons_dedups = 0;
    double optimize_us = 0.0;
};

class EGraphIR {
public:
    EGraphIR() = default;

    uint32_t add_input(const std::vector<int64_t>& shape, const std::string& name = "");
    uint32_t add_const(float val, const std::vector<int64_t>& shape);
    uint32_t add_op(OpKind op, const std::vector<uint32_t>& inputs,
                    const std::vector<int64_t>& shape, float scalar = 0.0f);

    const IRNode& node(uint32_t id) const { return nodes_.at(id); }
    size_t size() const { return nodes_.size(); }

    uint32_t optimize(uint32_t root_id, RewriteStats* out_stats = nullptr);

    static bool is_elementwise(OpKind op);
    static const char* op_name(OpKind op);

private:
    uint64_t compute_hash(OpKind op, const std::vector<uint32_t>& inputs,
                          const std::vector<int64_t>& shape, float scalar) const;

    std::vector<IRNode> nodes_;
    std::unordered_map<uint64_t, uint32_t> hash_cons_table_;
    size_t dedup_count_ = 0;
};

class KernelCodegen {
public:
    struct GeneratedKernel {
        orvx_backend_t target;
        std::string kernel_name;
        std::string source_code;
        uint64_t cache_key;
        size_t num_inputs;
    };

    static GeneratedKernel emit_fused_elementwise(const EGraphIR& ir,
                                                  uint32_t fused_node_id,
                                                  orvx_backend_t target);

    static std::string emit_expr(const EGraphIR& ir, uint32_t node_id,
                                 const std::unordered_map<uint32_t, std::string>& input_vars,
                                 orvx_backend_t target);
};

}
