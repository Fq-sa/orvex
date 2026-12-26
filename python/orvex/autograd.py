import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import numpy as np

_GRAD_ENABLED = ContextVar("orvex_grad_enabled", default=True)

@contextmanager
def no_grad():
    token = _GRAD_ENABLED.set(False)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)

def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad

class Tensor:
    def __init__(self, data, requires_grad=False, _children=(), _op=""):
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.requires_grad = bool(requires_grad and _GRAD_ENABLED.get()) if _children else bool(requires_grad)
        self.grad = np.zeros_like(self.data) if self.requires_grad else None
        self._backward = lambda: None
        self._prev = set(_children) if self.requires_grad else set()
        self._op = _op

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def __neg__(self):
        out = Tensor(-self.data, self.requires_grad and _GRAD_ENABLED.get(), (self,), "neg")
        def _bwd():
            if self.requires_grad:
                self.grad -= out.grad
        if out.requires_grad:
            out._backward = _bwd
        return out

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = _GRAD_ENABLED.get() and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data + other.data, req, (self, other), "add")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(out.grad, other.shape)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = _GRAD_ENABLED.get() and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data - other.data, req, (self, other), "sub")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad -= _unbroadcast(out.grad, other.shape)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = _GRAD_ENABLED.get() and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data * other.data, req, (self, other), "mul")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(other.data * out.grad, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(self.data * out.grad, other.shape)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = _GRAD_ENABLED.get() and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data / other.data, req, (self, other), "div")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad / other.data, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(-out.grad * self.data / (other.data * other.data), other.shape)
        if out.requires_grad:
            out._backward = _bwd
        return out

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return Tensor(other) - self

    def __rtruediv__(self, other):
        return Tensor(other) / self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(self.data.reshape(shape), _GRAD_ENABLED.get() and self.requires_grad, (self,), "reshape")
        def _bwd():
            if self.requires_grad:
                self.grad += out.grad.reshape(self.shape)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def transpose(self, *axes):
        ax = axes if axes else None
        out = Tensor(np.ascontiguousarray(self.data.transpose(ax)), _GRAD_ENABLED.get() and self.requires_grad, (self,), "transpose")
        def _bwd():
            if self.requires_grad:
                if ax is None:
                    self.grad += out.grad.T
                else:
                    inv = np.argsort(np.asarray(ax) % self.data.ndim)
                    self.grad += out.grad.transpose(tuple(inv))
        if out.requires_grad:
            out._backward = _bwd
        return out

    def sum(self):
        out = Tensor(np.array([np.sum(self.data)], dtype=np.float32), _GRAD_ENABLED.get() and self.requires_grad, (self,), "sum")
        def _bwd():
            if self.requires_grad:
                self.grad += np.full_like(self.data, float(out.grad.flat[0]))
        if out.requires_grad:
            out._backward = _bwd
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), _GRAD_ENABLED.get() and self.requires_grad, (self,), "relu")
        def _bwd():
            if self.requires_grad:
                self.grad += out.grad * (self.data > 0.0).astype(np.float32)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def silu(self):
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -60.0, 60.0)))
        out = Tensor(self.data * sig, _GRAD_ENABLED.get() and self.requires_grad, (self,), "silu")
        def _bwd():
            if self.requires_grad:
                dsilu = sig * (1.0 + self.data * (1.0 - sig))
                self.grad += out.grad * dsilu
        if out.requires_grad:
            out._backward = _bwd
        return out

    def gelu(self):
        from . import gelu as c_gelu, gelu_backward as c_gelu_bwd
        res = c_gelu(self.data)
        out = Tensor(res, _GRAD_ENABLED.get() and self.requires_grad, (self,), "gelu")
        def _bwd():
            if self.requires_grad:
                self.grad += c_gelu_bwd(self.data, out.grad)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def layer_norm(self, gamma, beta, eps=1e-5):
        from . import layer_norm as c_ln, layer_norm_backward as c_ln_bwd
        res = c_ln(self.data, gamma.data, beta.data, eps)
        req = _GRAD_ENABLED.get() and (self.requires_grad or gamma.requires_grad or beta.requires_grad)
        out = Tensor(res, req, (self, gamma, beta), "layer_norm")
        def _bwd():
            dx, dg, db = c_ln_bwd(self.data, gamma.data, out.grad, eps)
            if self.requires_grad:
                self.grad += dx
            if gamma.requires_grad:
                gamma.grad += dg
            if beta.requires_grad:
                beta.grad += db
        if out.requires_grad:
            out._backward = _bwd
        return out

    def rope(self, num_heads, theta=10000.0):
        from . import apply_rope as c_rope, apply_rope_backward as c_rope_bwd
        res = c_rope(self.data, num_heads, theta)
        out = Tensor(res, _GRAD_ENABLED.get() and self.requires_grad, (self,), "rope")
        def _bwd():
            if self.requires_grad:
                self.grad += c_rope_bwd(out.grad, num_heads, theta)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def causal_attention(self, k, v, num_heads):
        from . import causal_attention as c_attn, causal_attention_backward as c_attn_bwd
        res = c_attn(self.data, k.data, v.data, num_heads)
        req = _GRAD_ENABLED.get() and (self.requires_grad or k.requires_grad or v.requires_grad)
        out = Tensor(res, req, (self, k, v), "causal_attn")
        def _bwd():
            dq, dk, dv = c_attn_bwd(self.data, k.data, v.data, out.grad, num_heads)
            if self.requires_grad:
                self.grad += dq
            if k.requires_grad:
                k.grad += dk
            if v.requires_grad:
                v.grad += dv
        if out.requires_grad:
            out._backward = _bwd
        return out

    def conv2d(self, weight, bias=None, stride=1, padding=0):
        from . import conv2d as c_conv2d, conv2d_backward as c_conv2d_bwd
        res = c_conv2d(self.data, weight.data, bias.data if bias is not None else None, stride, padding)
        children = (self, weight, bias) if bias is not None else (self, weight)
        req = _GRAD_ENABLED.get() and (self.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
        out = Tensor(res, req, children, "conv2d")
        def _bwd():
            dx, dw, db = c_conv2d_bwd(self.data, weight.data, out.grad, bias is not None, stride, padding)
            if self.requires_grad:
                self.grad += dx
            if weight.requires_grad:
                weight.grad += dw
            if bias is not None and bias.requires_grad and db is not None:
                bias.grad += db
        if out.requires_grad:
            out._backward = _bwd
        return out

    def __matmul__(self, other):
        from . import matmul as c_matmul
        res = c_matmul(self.data, other.data)
        req = _GRAD_ENABLED.get() and (self.requires_grad or other.requires_grad)
        out = Tensor(res, req, (self, other), "matmul")
        def _bwd():
            if self.requires_grad:
                self.grad += c_matmul(out.grad, other.data.T)
            if other.requires_grad:
                other.grad += c_matmul(self.data.T, out.grad)
        if out.requires_grad:
            out._backward = _bwd
        return out

    def swiglu(self, up):
        from . import fused_swiglu as c_swiglu, fused_swiglu_backward as c_swiglu_bwd
        res = c_swiglu(self.data, up.data)
        req = _GRAD_ENABLED.get() and (self.requires_grad or up.requires_grad)
        out = Tensor(res, req, (self, up), "swiglu")
        def _bwd():
            dg, du = c_swiglu_bwd(self.data, up.data, out.grad)
            if self.requires_grad:
                self.grad += dg
            if up.requires_grad:
                up.grad += du
        if out.requires_grad:
            out._backward = _bwd
        return out

    def rms_norm(self, weight, eps=1e-6):
        from . import rms_norm as c_rms, rms_norm_backward as c_rms_bwd
        res = c_rms(self.data, weight.data, eps)
        req = _GRAD_ENABLED.get() and (self.requires_grad or weight.requires_grad)
        out = Tensor(res, req, (self, weight), "rms_norm")
        def _bwd():
            dx, dw = c_rms_bwd(self.data, weight.data, out.grad, eps)
            if self.requires_grad:
                self.grad += dx
            if weight.requires_grad:
                weight.grad += dw
        if out.requires_grad:
            out._backward = _bwd
        return out

    def cross_entropy(self, targets):
        from . import cross_entropy_with_grad as c_ce_grad
        loss_val, dlogits = c_ce_grad(self.data, targets)
        out = Tensor(np.array([loss_val], dtype=np.float32), _GRAD_ENABLED.get() and self.requires_grad, (self,), "ce")
        def _bwd():
            if self.requires_grad:
                self.grad += dlogits * float(out.grad.flat[0])
        if out.requires_grad:
            out._backward = _bwd
        return out

    def grpo_loss(self, old_logprobs, ref_logprobs, actions, advantages, clip_eps=0.2, kl_coef=0.04):
        from . import grpo_loss as c_grpo
        loss_val, kl_val, dlogits = c_grpo(self.data, old_logprobs, ref_logprobs, actions, advantages, clip_eps, kl_coef)
        out = Tensor(np.array([loss_val], dtype=np.float32), _GRAD_ENABLED.get() and self.requires_grad, (self,), "grpo")
        out.kl = kl_val
        def _bwd():
            if self.requires_grad:
                self.grad += dlogits * float(out.grad.flat[0])
        if out.requires_grad:
            out._backward = _bwd
        return out

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward on a tensor without gradients")
        seed = np.ones_like(self.data) if gradient is None else np.asarray(gradient, dtype=np.float32)
        if seed.shape != self.shape:
            raise ValueError("Gradient shape must match the output shape")
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, complete = stack.pop()
            if complete:
                topo.append(node)
            elif node not in visited and node.requires_grad:
                visited.add(node)
                stack.append((node, True))
                stack.extend((child, False) for child in node._prev)
        for node in topo:
            if node._prev:
                node.zero_grad()
        self.grad += seed
        for node in reversed(topo):
            node._backward()

class AdamW:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        from . import fused_adamw_step as c_adamw
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            p.data = np.ascontiguousarray(p.data, dtype=np.float32)
            g = np.ascontiguousarray(p.grad, dtype=np.float32)
            c_adamw(p.data, g, self.m[i], self.v[i], self.lr, self.beta1, self.beta2, self.eps, self.wd, self.t)

def _newton_schulz_5(G, iters=5):
    from . import matmul as c_matmul
    a, b, c = 3.4445, -4.7750, 2.0315
    X = np.ascontiguousarray(G, dtype=np.float32)
    trans = X.shape[0] > X.shape[1]
    if trans:
        X = np.ascontiguousarray(X.T)
    X = X / (np.linalg.norm(X) + 1e-7)
    for _ in range(iters):
        A = c_matmul(X, X.T)
        B = b * A + c * c_matmul(A, A)
        X = a * X + c_matmul(B, X)
    if trans:
        X = np.ascontiguousarray(X.T)
    aspect = np.sqrt(max(G.shape) / min(G.shape))
    return X * aspect

class OrvexSCNO:
    def __init__(self, params, lr=0.01, beta_fast=0.9, beta_slow=0.99, alpha_slow=1.5, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.bf = beta_fast
        self.bs = beta_slow
        self.alpha = alpha_slow
        self.wd = weight_decay
        self.mf = [np.zeros_like(p.data) for p in self.params]
        self.ms = [np.zeros_like(p.data) for p in self.params]
        self.v1d = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        self.t += 1
        decay = 1.0 - self.lr * self.wd
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.mf[i] = self.bf * self.mf[i] + (1.0 - self.bf) * g
            self.ms[i] = self.bs * self.ms[i] + (1.0 - self.bs) * g
            if p.data.ndim == 2 and min(p.data.shape) >= 4:
                u = _newton_schulz_5(g + self.bf * self.mf[i] + self.alpha * self.ms[i])
                mask = (u * g > 0).astype(np.float32)
                caution = min(2.5, float(u.size) / (float(np.sum(mask)) + 1.0))
                gate = np.where(mask > 0, 1.0, 0.15)
                p.data *= decay
                p.data -= (self.lr * caution) * gate * u
            else:
                self.v1d[i] = 0.999 * self.v1d[i] + 0.001 * (g * g)
                u = self.mf[i] + self.alpha * self.ms[i]
                gate = np.where(u * g > 0, 1.0, 0.15)
                bc1 = 1.0 - self.bf ** self.t
                bc2 = 1.0 - 0.999 ** self.t
                p.data *= decay
                p.data -= (self.lr * 0.25 / bc1) * gate * u / (np.sqrt(self.v1d[i] / bc2) + 1e-8)

class LoRALinear:
    def __init__(self, base_weight, rank=8, alpha=16.0, seed=42):
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        rng = np.random.default_rng(seed)
        in_f, out_f = base_weight.shape
        self.base_weight = Tensor(base_weight, requires_grad=False)
        self.A = Tensor(rng.normal(0.0, 1.0 / np.sqrt(in_f), size=(in_f, rank)).astype(np.float32), requires_grad=True)
        self.B = Tensor(np.zeros((rank, out_f), dtype=np.float32), requires_grad=True)
        self.scale = float(alpha) / float(rank)

    def parameters(self):
        return [self.A, self.B]

    def __call__(self, x):
        base = x @ self.base_weight
        delta = (x @ self.A) @ self.B
        return base + (delta * self.scale)

def update_orvex():
    repo_root = Path(__file__).resolve().parent.parent.parent
    if (repo_root / ".git").exists() and (repo_root / "CMakeLists.txt").exists():
        subprocess.run([str(repo_root / "scripts" / "orvex-update")], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(repo_root)], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "orvex-ai"], check=True)
    subprocess.run([sys.executable, "-c", "import orvex; print(orvex.device_name())"], check=True)
    return 0
