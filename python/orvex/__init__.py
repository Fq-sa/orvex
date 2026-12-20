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
        here.parent.parent / "build" / "liborvex.dylib",
        here.parent.parent / "build" / "liborvex.so",
        here / "liborvex.dylib",
        here / "liborvex.so",
    ]:
        if p.exists():
            return str(p)
    raise RuntimeError("liborvex not found; build with cmake -B build && cmake --build build -j")

_lib = ctypes.CDLL(_find_library())
_lib.orvex_init.restype = ctypes.c_int
_lib.orvex_device_name.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
_lib.orvex_matmul_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int
]
_lib.orvex_fused_swiglu_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
]
_lib.orvex_rms_norm_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_float
]
_lib.orvex_causal_attention_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_int
]
_lib.orvex_cross_entropy_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int
]
_lib.orvex_emit_kernel.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]

_lib.orvex_init()

def device_name() -> str:
    buf = ctypes.create_string_buffer(256)
    _lib.orvex_device_name(buf, 256)
    return buf.value.decode("utf-8")

def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    m, k = a.shape
    n = b.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    _lib.orvex_matmul_f32(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m, n, k,
    )
    return out

def fused_swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    gate = np.ascontiguousarray(gate, dtype=np.float32)
    up = np.ascontiguousarray(up, dtype=np.float32)
    out = np.empty_like(gate)
    _lib.orvex_fused_swiglu_f32(
        gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        gate.size,
    )
    return out

def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(weight, dtype=np.float32)
    rows, cols = x.shape
    out = np.empty_like(x)
    _lib.orvex_rms_norm_f32(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rows, cols, eps,
    )
    return out

def causal_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, num_heads: int) -> np.ndarray:
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    seq_len, d_model = q.shape
    head_dim = d_model // num_heads
    out = np.empty_like(q)
    _lib.orvex_causal_attention_f32(
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seq_len, num_heads, head_dim,
    )
    return out

def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    rows, vocab = logits.shape
    loss = ctypes.c_float(0.0)
    _lib.orvex_cross_entropy_f32(
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        targets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(loss), rows, vocab,
    )
    return float(loss.value)

def emit_kernel(target: int = BACKEND_METAL) -> str:
    buf = ctypes.create_string_buffer(4096)
    _lib.orvex_emit_kernel(target, buf, 4096)
    return buf.value.decode("utf-8")

from .autograd import Tensor, AdamW, OrvexSCNO, update_orvex as update
