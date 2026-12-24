import ctypes
from pathlib import Path
import numpy as np

BACKEND_METAL = 2
BACKEND_CUDA = 3
BACKEND_HIP = 4
BACKEND_WGSL = 5

def _find_library():
    here = Path(__file__).resolve().parent
    for p in [
        here / "liborvex.dylib",
        here / "liborvex.so",
        here.parent.parent / "build" / "liborvex.dylib",
        here.parent.parent / "build" / "liborvex.so",
    ]:
        if p.exists():
            return str(p)
    raise RuntimeError("liborvex not found; build with cmake -B build && cmake --build build -j")

_lib = ctypes.CDLL(_find_library())
_FP = ctypes.POINTER(ctypes.c_float)
_IP = ctypes.POINTER(ctypes.c_int32)

_lib.orvex_init.restype = ctypes.c_int
_lib.orvex_device_name.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
_lib.orvex_matmul_f32.argtypes = [_FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.orvex_matmul_f32.restype = ctypes.c_int
_lib.orvex_fused_swiglu_f32.argtypes = [_FP, _FP, _FP, ctypes.c_size_t]
_lib.orvex_fused_swiglu_f32.restype = ctypes.c_int
_lib.orvex_fused_swiglu_backward_f32.argtypes = [_FP, _FP, _FP, _FP, _FP, ctypes.c_size_t]
_lib.orvex_fused_swiglu_backward_f32.restype = ctypes.c_int
_lib.orvex_rms_norm_f32.argtypes = [_FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_rms_norm_f32.restype = ctypes.c_int
_lib.orvex_rms_norm_backward_f32.argtypes = [_FP, _FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_rms_norm_backward_f32.restype = ctypes.c_int
_lib.orvex_causal_attention_f32.argtypes = [_FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.orvex_causal_attention_f32.restype = ctypes.c_int
_lib.orvex_causal_attention_backward_f32.argtypes = [_FP, _FP, _FP, _FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.orvex_causal_attention_backward_f32.restype = ctypes.c_int
_lib.orvex_apply_rope_f32.argtypes = [_FP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_apply_rope_f32.restype = ctypes.c_int
_lib.orvex_apply_rope_backward_f32.argtypes = [_FP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_apply_rope_backward_f32.restype = ctypes.c_int
_lib.orvex_layer_norm_f32.argtypes = [_FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_layer_norm_f32.restype = ctypes.c_int
_lib.orvex_layer_norm_backward_f32.argtypes = [_FP, _FP, _FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.orvex_layer_norm_backward_f32.restype = ctypes.c_int
_lib.orvex_gelu_f32.argtypes = [_FP, _FP, ctypes.c_size_t]
_lib.orvex_gelu_f32.restype = ctypes.c_int
_lib.orvex_gelu_backward_f32.argtypes = [_FP, _FP, _FP, ctypes.c_size_t]
_lib.orvex_gelu_backward_f32.restype = ctypes.c_int
_lib.orvex_conv2d_f32.argtypes = [_FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.orvex_conv2d_f32.restype = ctypes.c_int
_lib.orvex_conv2d_backward_f32.argtypes = [_FP, _FP, _FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.orvex_conv2d_backward_f32.restype = ctypes.c_int
_lib.orvex_cross_entropy_f32.argtypes = [_FP, _IP, _FP, ctypes.c_int, ctypes.c_int]
_lib.orvex_cross_entropy_f32.restype = ctypes.c_int
_lib.orvex_cross_entropy_backward_f32.argtypes = [_FP, _IP, _FP, _FP, ctypes.c_int, ctypes.c_int]
_lib.orvex_cross_entropy_backward_f32.restype = ctypes.c_int
_lib.orvex_grpo_loss_f32.argtypes = [_FP, _FP, _FP, _IP, _FP, _FP, _FP, _FP, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
_lib.orvex_grpo_loss_f32.restype = ctypes.c_int
_lib.orvex_fused_adamw_f32.argtypes = [_FP, _FP, _FP, _FP, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int]
_lib.orvex_fused_adamw_f32.restype = ctypes.c_int
_lib.orvex_emit_kernel.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
_lib.orvex_emit_kernel.restype = ctypes.c_int

_lib.orvex_init()

def _check(rc: int, op: str):
    if rc != 0:
        raise RuntimeError(f"orvex {op} failed with error code {rc}")

def _fp(arr: np.ndarray):
    return arr.ctypes.data_as(_FP)

def _ip(arr: np.ndarray):
    return arr.ctypes.data_as(_IP)

def device_name() -> str:
    buf = ctypes.create_string_buffer(256)
    _lib.orvex_device_name(buf, 256)
    return buf.value.decode("utf-8")

def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(f"matmul shape mismatch: {a.shape} vs {b.shape}")
    n = b.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    _check(_lib.orvex_matmul_f32(_fp(a), _fp(b), _fp(out), m, n, k), "matmul")
    return out

def fused_swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    gate = np.ascontiguousarray(gate, dtype=np.float32)
    up = np.ascontiguousarray(up, dtype=np.float32)
    out = np.empty_like(gate)
    _check(_lib.orvex_fused_swiglu_f32(_fp(gate), _fp(up), _fp(out), gate.size), "fused_swiglu")
    return out

def fused_swiglu_backward(gate: np.ndarray, up: np.ndarray, dy: np.ndarray):
    gate = np.ascontiguousarray(gate, dtype=np.float32)
    up = np.ascontiguousarray(up, dtype=np.float32)
    dy = np.ascontiguousarray(dy, dtype=np.float32)
    dg = np.zeros_like(gate)
    du = np.zeros_like(up)
    _check(_lib.orvex_fused_swiglu_backward_f32(_fp(gate), _fp(up), _fp(dy), _fp(dg), _fp(du), gate.size), "fused_swiglu_backward")
    return dg, du

def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(weight, dtype=np.float32)
    rows, cols = x.shape
    out = np.empty_like(x)
    _check(_lib.orvex_rms_norm_f32(_fp(x), _fp(w), _fp(out), rows, cols, float(eps)), "rms_norm")
    return out

def rms_norm_backward(x: np.ndarray, weight: np.ndarray, dy: np.ndarray, eps: float = 1e-6):
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(weight, dtype=np.float32)
    dy = np.ascontiguousarray(dy, dtype=np.float32)
    rows, cols = x.shape
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    _check(_lib.orvex_rms_norm_backward_f32(_fp(x), _fp(w), _fp(dy), _fp(dx), _fp(dw), rows, cols, float(eps)), "rms_norm_backward")
    return dx, dw

def causal_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, num_heads: int) -> np.ndarray:
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    seq_len, d_model = q.shape
    head_dim = d_model // num_heads
    out = np.empty_like(q)
    _check(_lib.orvex_causal_attention_f32(_fp(q), _fp(k), _fp(v), _fp(out), seq_len, num_heads, head_dim), "causal_attention")
    return out

def causal_attention_backward(q: np.ndarray, k: np.ndarray, v: np.ndarray, do: np.ndarray, num_heads: int):
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    do = np.ascontiguousarray(do, dtype=np.float32)
    seq_len, d_model = q.shape
    head_dim = d_model // num_heads
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)
    _check(_lib.orvex_causal_attention_backward_f32(_fp(q), _fp(k), _fp(v), _fp(do), _fp(dq), _fp(dk), _fp(dv), seq_len, num_heads, head_dim), "causal_attention_backward")
    return dq, dk, dv

def apply_rope(x: np.ndarray, num_heads: int, theta: float = 10000.0) -> np.ndarray:
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    seq_len, d_model = out.shape
    _check(_lib.orvex_apply_rope_f32(_fp(out), seq_len, num_heads, d_model // num_heads, float(theta)), "apply_rope")
    return out

def apply_rope_backward(dx: np.ndarray, num_heads: int, theta: float = 10000.0) -> np.ndarray:
    out = np.ascontiguousarray(dx, dtype=np.float32).copy()
    seq_len, d_model = out.shape
    _check(_lib.orvex_apply_rope_backward_f32(_fp(out), seq_len, num_heads, d_model // num_heads, float(theta)), "apply_rope_backward")
    return out

def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    gamma = np.ascontiguousarray(gamma, dtype=np.float32)
    beta = np.ascontiguousarray(beta, dtype=np.float32)
    out = np.empty_like(x)
    rows = x.size // x.shape[-1]
    cols = x.shape[-1]
    _check(_lib.orvex_layer_norm_f32(_fp(x), _fp(gamma), _fp(beta), _fp(out), rows, cols, float(eps)), "layer_norm")
    return out

def layer_norm_backward(x: np.ndarray, gamma: np.ndarray, dy: np.ndarray, eps: float = 1e-5):
    x = np.ascontiguousarray(x, dtype=np.float32)
    gamma = np.ascontiguousarray(gamma, dtype=np.float32)
    dy = np.ascontiguousarray(dy, dtype=np.float32)
    rows = x.size // x.shape[-1]
    cols = x.shape[-1]
    dx = np.zeros_like(x)
    dg = np.zeros_like(gamma)
    db = np.zeros_like(gamma)
    _check(_lib.orvex_layer_norm_backward_f32(_fp(x), _fp(gamma), _fp(dy), _fp(dx), _fp(dg), _fp(db), rows, cols, float(eps)), "layer_norm_backward")
    return dx, dg, db

def gelu(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(x)
    _check(_lib.orvex_gelu_f32(_fp(x), _fp(out), x.size), "gelu")
    return out

def gelu_backward(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    dy = np.ascontiguousarray(dy, dtype=np.float32)
    dx = np.zeros_like(x)
    _check(_lib.orvex_gelu_backward_f32(_fp(x), _fp(dy), _fp(dx), x.size), "gelu_backward")
    return dx

def conv2d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray = None, stride: int = 1, padding: int = 0) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    N, C_in, H, W = x.shape
    C_out, _, KH, KW = weight.shape
    OH = (H + 2 * padding - KH) // stride + 1
    OW = (W + 2 * padding - KW) // stride + 1
    out = np.empty((N, C_out, OH, OW), dtype=np.float32)
    b_ptr = None
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        b_ptr = _fp(bias)
    _check(_lib.orvex_conv2d_f32(_fp(x), _fp(weight), b_ptr, _fp(out), N, C_in, H, W, C_out, KH, KW, int(stride), int(padding)), "conv2d")
    return out

def conv2d_backward(x: np.ndarray, weight: np.ndarray, dy: np.ndarray, has_bias: bool = False, stride: int = 1, padding: int = 0):
    x = np.ascontiguousarray(x, dtype=np.float32)
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    dy = np.ascontiguousarray(dy, dtype=np.float32)
    N, C_in, H, W = x.shape
    C_out, _, KH, KW = weight.shape
    dx = np.zeros_like(x)
    dw = np.zeros_like(weight)
    db = np.zeros((C_out,), dtype=np.float32) if has_bias else None
    _check(_lib.orvex_conv2d_backward_f32(
        _fp(x), _fp(weight), _fp(dy), _fp(dx), _fp(dw), _fp(db) if has_bias else None,
        N, C_in, H, W, C_out, KH, KW, int(stride), int(padding)
    ), "conv2d_backward")
    return dx, dw, db

def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    rows, vocab = logits.shape
    loss = ctypes.c_float(0.0)
    _check(_lib.orvex_cross_entropy_f32(_fp(logits), _ip(targets), ctypes.byref(loss), rows, vocab), "cross_entropy")
    return float(loss.value)

def cross_entropy_with_grad(logits: np.ndarray, targets: np.ndarray):
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    rows, vocab = logits.shape
    loss = ctypes.c_float(0.0)
    dlogits = np.zeros_like(logits)
    _check(_lib.orvex_cross_entropy_backward_f32(_fp(logits), _ip(targets), ctypes.byref(loss), _fp(dlogits), rows, vocab), "cross_entropy_backward")
    return float(loss.value), dlogits

def grpo_loss(policy_logits: np.ndarray, old_logprobs: np.ndarray, ref_logprobs: np.ndarray,
              actions: np.ndarray, advantages: np.ndarray, clip_eps: float = 0.2, kl_coef: float = 0.04):
    pl = np.ascontiguousarray(policy_logits, dtype=np.float32)
    ol = np.ascontiguousarray(old_logprobs, dtype=np.float32)
    rl = np.ascontiguousarray(ref_logprobs, dtype=np.float32)
    act = np.ascontiguousarray(actions, dtype=np.int32)
    adv = np.ascontiguousarray(advantages, dtype=np.float32)
    rows, vocab = pl.shape
    dlogits = np.zeros_like(pl)
    out_loss = ctypes.c_float(0.0)
    out_kl = ctypes.c_float(0.0)
    _check(_lib.orvex_grpo_loss_f32(
        _fp(pl), _fp(ol), _fp(rl), _ip(act), _fp(adv), _fp(dlogits),
        ctypes.byref(out_loss), ctypes.byref(out_kl), rows, vocab, float(clip_eps), float(kl_coef)
    ), "grpo_loss")
    return float(out_loss.value), float(out_kl.value), dlogits

def fused_adamw_step(param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray,
                     lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, step: int):
    _check(_lib.orvex_fused_adamw_f32(
        _fp(param), _fp(grad), _fp(m), _fp(v), param.size,
        float(lr), float(beta1), float(beta2), float(eps), float(weight_decay), int(step)
    ), "fused_adamw")

def emit_kernel(target: int = BACKEND_METAL) -> str:
    buf = ctypes.create_string_buffer(4096)
    _check(_lib.orvex_emit_kernel(target, buf, 4096), "emit_kernel")
    return buf.value.decode("utf-8")

from .autograd import Tensor, AdamW, OrvexSCNO, LoRALinear, no_grad, update_orvex as update
