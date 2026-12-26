#include "orvex/graph.hpp"
#include <chrono>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <functional>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace orvex {

static uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

bool EGraphIR::is_elementwise(OpKind op) {
    switch (op) {
        case OpKind::Neg:
        case OpKind::Exp:
        case OpKind::Relu:
        case OpKind::Silu:
        case OpKind::Gelu:
        case OpKind::Rsqrt:
        case OpKind::Add:
        case OpKind::Sub:
        case OpKind::Mul:
        case OpKind::Div:
        case OpKind::FusedSwiGLU:
        case OpKind::FusedSwiGLUAdd:
            return true;
        default:
            return false;
    }
}

const char* EGraphIR::op_name(OpKind op) {
    switch (op) {
        case OpKind::Input: return "Input";
        case OpKind::Const: return "Const";
        case OpKind::Neg: return "Neg";
        case OpKind::Exp: return "Exp";
        case OpKind::Relu: return "ReLU";
        case OpKind::Silu: return "SiLU";
        case OpKind::Gelu: return "GELU";
        case OpKind::Rsqrt: return "Rsqrt";
        case OpKind::Add: return "Add";
        case OpKind::Sub: return "Sub";
        case OpKind::Mul: return "Mul";
        case OpKind::Div: return "Div";
        case OpKind::RMSNorm: return "RMSNorm";
        case OpKind::FlashAttn: return "FlashAttn";
        case OpKind::CrossEntropy: return "CrossEntropy";
        case OpKind::MatMul: return "MatMul";
        case OpKind::FusedSwiGLU: return "FusedSwiGLU";
        case OpKind::FusedSwiGLUAdd: return "FusedSwiGLUAdd";
        case OpKind::FusedGemmBias: return "FusedGemmBias";
        case OpKind::FusedElementwise: return "FusedElementwise";
    }
    return "Unknown";
}

uint64_t EGraphIR::compute_hash(OpKind op, const std::vector<uint32_t>& inputs,
                                const std::vector<int64_t>& shape, float scalar) const {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix(h, static_cast<uint64_t>(op));
    for (uint32_t in : inputs) h = fnv1a_mix(h, in);
    for (int64_t d : shape) h = fnv1a_mix(h, static_cast<uint64_t>(d));
    uint32_t sbits = 0;
    std::memcpy(&sbits, &scalar, sizeof(sbits));
    h = fnv1a_mix(h, sbits);
    return h;
}

uint32_t EGraphIR::add_input(const std::vector<int64_t>& shape, const std::string& name) {
    IRNode n;
    n.id = static_cast<uint32_t>(nodes_.size());
    n.op = OpKind::Input;
    n.shape = shape;
    n.debug_name = name;
    n.structural_hash = fnv1a_mix(14695981039346656037ULL, n.id + 0x9e3779b97f4a7c15ULL);
    nodes_.push_back(std::move(n));
    return nodes_.back().id;
}

uint32_t EGraphIR::add_const(float val, const std::vector<int64_t>& shape) {
    uint64_t h = compute_hash(OpKind::Const, {}, shape, val);
    auto it = hash_cons_table_.find(h);
    if (it != hash_cons_table_.end()) {
        ++dedup_count_;
        return it->second;
    }
    IRNode n;
    n.id = static_cast<uint32_t>(nodes_.size());
    n.op = OpKind::Const;
    n.shape = shape;
    n.scalar = val;
    n.structural_hash = h;
    nodes_.push_back(std::move(n));
    hash_cons_table_[h] = nodes_.back().id;
    return nodes_.back().id;
}

uint32_t EGraphIR::add_op(OpKind op, const std::vector<uint32_t>& inputs,
                          const std::vector<int64_t>& shape, float scalar) {
    for (auto id : inputs) {
        if (id >= nodes_.size()) throw std::out_of_range("Invalid IR input");
    }
    if (is_elementwise(op)) {
        const size_t arity = op == OpKind::FusedSwiGLUAdd ? 3 :
            (op == OpKind::Add || op == OpKind::Sub || op == OpKind::Mul ||
             op == OpKind::Div || op == OpKind::FusedSwiGLU) ? 2 : 1;
        if (inputs.size() != arity) throw std::invalid_argument("Wrong elementwise arity");
    }
    std::vector<uint32_t> canon_in = inputs;
    if ((op == OpKind::Add || op == OpKind::Mul) && canon_in.size() == 2 && canon_in[0] > canon_in[1]) {
        std::swap(canon_in[0], canon_in[1]);
    }
    uint64_t h = compute_hash(op, canon_in, shape, scalar);
    auto it = hash_cons_table_.find(h);
    if (it != hash_cons_table_.end()) {
        ++dedup_count_;
        return it->second;
    }
    IRNode n;
    n.id = static_cast<uint32_t>(nodes_.size());
    n.op = op;
    n.inputs = std::move(canon_in);
    n.shape = shape;
    n.scalar = scalar;
    n.structural_hash = h;
    nodes_.push_back(std::move(n));
    hash_cons_table_[h] = nodes_.back().id;
    return nodes_.back().id;
}

uint32_t EGraphIR::optimize(uint32_t root_id, RewriteStats* out_stats) {
    auto t0 = std::chrono::high_resolution_clock::now();
    RewriteStats stats;
    stats.hash_cons_dedups = dedup_count_;

    std::unordered_set<uint32_t> visited;
    std::function<void(uint32_t)> count_reachable = [&](uint32_t id) {
        if (!visited.insert(id).second) return;
        for (uint32_t in : nodes_.at(id).inputs) count_reachable(in);
    };
    count_reachable(root_id);
    stats.original_nodes = visited.size();

    std::unordered_map<uint32_t, uint32_t> memo;
    std::function<uint32_t(uint32_t)> rewrite = [&](uint32_t id) -> uint32_t {
        auto it = memo.find(id);
        if (it != memo.end()) return it->second;

        IRNode cur = nodes_.at(id);
        if (cur.op == OpKind::Input || cur.op == OpKind::Const) {
            return memo[id] = id;
        }

        std::vector<uint32_t> new_in;
        new_in.reserve(cur.inputs.size());
        for (uint32_t child : cur.inputs) new_in.push_back(rewrite(child));

        if (cur.op == OpKind::Mul && new_in.size() == 2) {
            const IRNode& lhs = nodes_[new_in[0]];
            const IRNode& rhs = nodes_[new_in[1]];
            if (lhs.op == OpKind::Silu && lhs.inputs.size() == 1) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedSwiGLU, {lhs.inputs[0], rhs.id}, cur.shape);
            }
            if (rhs.op == OpKind::Silu && rhs.inputs.size() == 1) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedSwiGLU, {rhs.inputs[0], lhs.id}, cur.shape);
            }
        }

        if (cur.op == OpKind::Add && new_in.size() == 2) {
            const IRNode& lhs = nodes_[new_in[0]];
            const IRNode& rhs = nodes_[new_in[1]];
            if (lhs.op == OpKind::FusedSwiGLU && lhs.inputs.size() == 2) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedSwiGLUAdd, {lhs.inputs[0], lhs.inputs[1], rhs.id}, cur.shape);
            }
            if (rhs.op == OpKind::FusedSwiGLU && rhs.inputs.size() == 2) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedSwiGLUAdd, {rhs.inputs[0], rhs.inputs[1], lhs.id}, cur.shape);
            }
            if (lhs.op == OpKind::MatMul && lhs.inputs.size() == 2) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedGemmBias, {lhs.inputs[0], lhs.inputs[1], rhs.id}, cur.shape);
            }
            if (rhs.op == OpKind::MatMul && rhs.inputs.size() == 2) {
                ++stats.algebraic_fusions;
                return memo[id] = add_op(OpKind::FusedGemmBias, {rhs.inputs[0], rhs.inputs[1], lhs.id}, cur.shape);
            }
        }

        return memo[id] = add_op(cur.op, new_in, cur.shape, cur.scalar);
    };

    uint32_t rewritten_root = rewrite(root_id);

    const IRNode& rnode = nodes_[rewritten_root];
    if (is_elementwise(rnode.op)) {
        std::vector<uint32_t> subgraph;
        std::vector<uint32_t> ext_inputs;
        std::unordered_set<uint32_t> seen_sub;
        std::unordered_set<uint32_t> seen_ext;

        std::function<void(uint32_t)> collect = [&](uint32_t nid) {
            const IRNode& n = nodes_[nid];
            if (!is_elementwise(n.op) && n.op != OpKind::Const) {
                if (seen_ext.insert(nid).second) ext_inputs.push_back(nid);
                return;
            }
            if (!seen_sub.insert(nid).second) return;
            for (uint32_t c : n.inputs) collect(c);
            subgraph.push_back(nid);
        };
        collect(rewritten_root);

        if (subgraph.size() >= 2) {
            IRNode fused;
            fused.id = static_cast<uint32_t>(nodes_.size());
            fused.op = OpKind::FusedElementwise;
            fused.inputs = ext_inputs;
            fused.external_inputs = ext_inputs;
            fused.fused_subgraph = subgraph;
            fused.shape = rnode.shape;
            fused.structural_hash = compute_hash(OpKind::FusedElementwise, subgraph, rnode.shape, 0.0f);
            nodes_.push_back(std::move(fused));
            rewritten_root = nodes_.back().id;
            ++stats.elementwise_chains_fused;
        }
    }

    visited.clear();
    count_reachable(rewritten_root);
    stats.optimized_nodes = visited.size();

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.optimize_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (out_stats) *out_stats = stats;
    return rewritten_root;
}

std::string KernelCodegen::emit_expr(
    const EGraphIR& ir, uint32_t node_id,
    const std::unordered_map<uint32_t, std::string>& input_vars,
    orvx_backend_t target) {
    auto it = input_vars.find(node_id);
    if (it != input_vars.end()) return it->second;

    const IRNode& n = ir.node(node_id);
    if (n.op == OpKind::Const) {
        std::ostringstream ss;
        ss << std::scientific << std::setprecision(std::numeric_limits<float>::max_digits10) << n.scalar;
        if (target != ORVX_BACKEND_WGSL) ss << "f";
        return ss.str();
    }

    auto arg = [&](size_t idx) {
        return emit_expr(ir, n.inputs[idx], input_vars, target);
    };

    switch (n.op) {
        case OpKind::Neg:   return "(-(" + arg(0) + "))";
        case OpKind::Exp:   return "exp(" + arg(0) + ")";
        case OpKind::Relu:  return "max(" + arg(0) + (target == ORVX_BACKEND_WGSL ? ", 0.0)" : ", 0.0f)");
        case OpKind::Rsqrt: return (target == ORVX_BACKEND_WGSL ? "inverseSqrt(" : "rsqrt(") + arg(0) + ")";
        case OpKind::Silu: {
            std::string x = arg(0);
            std::string one = (target == ORVX_BACKEND_WGSL) ? "1.0" : "1.0f";
            return "((" + x + ") / (" + one + " + exp(-(" + x + "))))";
        }
        case OpKind::Gelu: {
            std::string x = arg(0);
            if (target == ORVX_BACKEND_WGSL) {
                return "(0.5 * (" + x + ") * (1.0 + tanh(0.79788456 * ((" + x + ") + 0.044715 * (" + x + ") * (" + x + ") * (" + x + ")))))";
            }
            return "(0.5f * (" + x + ") * (1.0f + tanh(0.79788456f * ((" + x + ") + 0.044715f * (" + x + ") * (" + x + ") * (" + x + ")))))";
        }
        case OpKind::Add: return "(" + arg(0) + " + " + arg(1) + ")";
        case OpKind::Sub: return "(" + arg(0) + " - " + arg(1) + ")";
        case OpKind::Mul: return "(" + arg(0) + " * " + arg(1) + ")";
        case OpKind::Div: return "(" + arg(0) + " / " + arg(1) + ")";
        case OpKind::FusedSwiGLU: {
            std::string a = arg(0), b = arg(1);
            std::string one = (target == ORVX_BACKEND_WGSL) ? "1.0" : "1.0f";
            return "(((" + a + ") / (" + one + " + exp(-(" + a + ")))) * (" + b + "))";
        }
        case OpKind::FusedSwiGLUAdd: {
            std::string a = arg(0), b = arg(1), c = arg(2);
            std::string one = (target == ORVX_BACKEND_WGSL) ? "1.0" : "1.0f";
            return "((((" + a + ") / (" + one + " + exp(-(" + a + ")))) * (" + b + ")) + (" + c + "))";
        }
        default:
            throw std::invalid_argument("Unsupported operation in elementwise kernel");
    }
}

KernelCodegen::GeneratedKernel KernelCodegen::emit_fused_elementwise(
    const EGraphIR& ir, uint32_t fused_node_id, orvx_backend_t target) {
    if (target < ORVX_BACKEND_METAL || target > ORVX_BACKEND_WGSL)
        throw std::invalid_argument("Unsupported kernel target");
    const IRNode& node = ir.node(fused_node_id);
    const auto& ext_in = node.external_inputs.empty() ? node.inputs : node.external_inputs;
    GeneratedKernel gk;
    gk.target = target;
    gk.num_inputs = ext_in.size();

    std::unordered_map<uint32_t, std::string> vars;
    for (size_t i = 0; i < ext_in.size(); ++i) vars[ext_in[i]] = "v" + std::to_string(i);

    uint32_t root_sub = node.fused_subgraph.empty() ? fused_node_id : node.fused_subgraph.back();
    std::string body_expr = emit_expr(ir, root_sub, vars, target);

    // Node IDs are local to one IR. Include the expression and target so
    // separately built graphs cannot silently reuse a different program.
    uint64_t key = fnv1a_mix(14695981039346656037ULL, target);
    key = fnv1a_mix(key, ext_in.size());
    for (unsigned char c : body_expr) key = fnv1a_mix(key, c);
    gk.cache_key = key;
    std::ostringstream name_ss;
    name_ss << "orvex_fused_" << std::hex << key;
    gk.kernel_name = name_ss.str();

    std::ostringstream src;
    if (target == ORVX_BACKEND_METAL) {
        src << "#include <metal_stdlib>\nusing namespace metal;\n\n";
        src << "kernel void " << gk.kernel_name << "(\n";
        for (size_t i = 0; i < ext_in.size(); ++i) {
            src << "    device const float* in" << i << " [[buffer(" << i << ")]],\n";
        }
        src << "    device float* out [[buffer(" << ext_in.size() << ")]],\n";
        src << "    constant uint& N [[buffer(" << (ext_in.size() + 1) << ")]],\n";
        src << "    uint gid [[thread_position_in_grid]])\n{\n";
        src << "    if (gid >= N) return;\n";
        for (size_t i = 0; i < ext_in.size(); ++i) src << "    float v" << i << " = in" << i << "[gid];\n";
        src << "    out[gid] = " << body_expr << ";\n}\n";
    } else if (target == ORVX_BACKEND_CUDA || target == ORVX_BACKEND_HIP) {
        if (target == ORVX_BACKEND_HIP) src << "#include <hip/hip_runtime.h>\n";
        src << "extern \"C\" __global__ void " << gk.kernel_name << "(\n";
        for (size_t i = 0; i < ext_in.size(); ++i) src << "    const float* __restrict__ in" << i << ",\n";
        src << "    float* __restrict__ out, unsigned int N)\n{\n";
        src << "    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;\n";
        src << "    if (gid >= N) return;\n";
        for (size_t i = 0; i < ext_in.size(); ++i) src << "    float v" << i << " = in" << i << "[gid];\n";
        src << "    out[gid] = " << body_expr << ";\n}\n";
    } else if (target == ORVX_BACKEND_WGSL) {
        for (size_t i = 0; i < ext_in.size(); ++i) {
            src << "@group(0) @binding(" << i << ") var<storage, read> in" << i << ": array<f32>;\n";
        }
        src << "@group(0) @binding(" << ext_in.size() << ") var<storage, read_write> out: array<f32>;\n";
        src << "@group(0) @binding(" << (ext_in.size() + 1) << ") var<uniform> N: u32;\n\n";
        src << "@compute @workgroup_size(256)\n";
        src << "fn " << gk.kernel_name << "(@builtin(global_invocation_id) gid_vec: vec3<u32>) {\n";
        src << "    let gid = gid_vec.x;\n    if (gid >= N) { return; }\n";
        for (size_t i = 0; i < ext_in.size(); ++i) src << "    let v" << i << " = in" << i << "[gid];\n";
        src << "    out[gid] = " << body_expr << ";\n}\n";
    }

    gk.source_code = src.str();
    return gk;
}

}
