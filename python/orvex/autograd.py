import subprocess
from pathlib import Path
import numpy as np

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
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.broadcast_to(other, self.shape))
        out = Tensor(self.data + other.data, self.requires_grad or other.requires_grad, (self, other), "add")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = _bwd
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.broadcast_to(other, self.shape))
        out = Tensor(self.data * other.data, self.requires_grad or other.requires_grad, (self, other), "mul")
        def _bwd():
            if self.requires_grad:
                self.grad += _unbroadcast(other.data * out.grad, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(self.data * out.grad, other.shape)
        out._backward = _bwd
        return out

    def sum(self):
        out = Tensor(np.array([np.sum(self.data)], dtype=np.float32), self.requires_grad, (self,), "sum")
        def _bwd():
            if self.requires_grad:
                self.grad += np.full_like(self.data, float(out.grad.flat[0]))
        out._backward = _bwd
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), self.requires_grad, (self,), "relu")
        def _bwd():
            if self.requires_grad:
                self.grad += out.grad * (self.data > 0.0).astype(np.float32)
        out._backward = _bwd
        return out

    def silu(self):
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -60.0, 60.0)))
        out = Tensor(self.data * sig, self.requires_grad, (self,), "silu")
        def _bwd():
            if self.requires_grad:
                dsilu = sig * (1.0 + self.data * (1.0 - sig))
                self.grad += out.grad * dsilu
        out._backward = _bwd
        return out

    def __matmul__(self, other):
        from . import matmul as c_matmul
        res = c_matmul(self.data, other.data)
        out = Tensor(res, self.requires_grad or other.requires_grad, (self, other), "matmul")
        def _bwd():
            if self.requires_grad:
                self.grad += c_matmul(out.grad, other.data.T)
            if other.requires_grad:
                other.grad += c_matmul(self.data.T, out.grad)
        out._backward = _bwd
        return out

    def swiglu(self, up):
        from . import fused_swiglu as c_swiglu
        res = c_swiglu(self.data, up.data)
        out = Tensor(res, self.requires_grad or up.requires_grad, (self, up), "swiglu")
        def _bwd():
            g = self.data
            sig = 1.0 / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))
            silu = g * sig
            dsilu = sig * (1.0 + g * (1.0 - sig))
            if self.requires_grad:
                self.grad += out.grad * up.data * dsilu
            if up.requires_grad:
                up.grad += out.grad * silu
        out._backward = _bwd
        return out

    def rms_norm(self, weight, eps=1e-6):
        from . import rms_norm as c_rms
        res = c_rms(self.data, weight.data, eps)
        out = Tensor(res, self.requires_grad or weight.requires_grad, (self, weight), "rms_norm")
        def _bwd():
            x = self.data
            w = weight.data
            dy = out.grad
            inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            if weight.requires_grad:
                weight.grad += np.sum(dy * x * inv_rms, axis=0)
            if self.requires_grad:
                dot = np.mean(dy * w * x, axis=-1, keepdims=True)
                self.grad += dy * w * inv_rms - x * dot * (inv_rms ** 3)
        out._backward = _bwd
        return out

    def cross_entropy(self, targets):
        tgt = np.ascontiguousarray(targets, dtype=np.int32)
        rows, vocab = self.data.shape
        mx = np.max(self.data, axis=-1, keepdims=True)
        ex = np.exp(self.data - mx)
        sm = np.sum(ex, axis=-1, keepdims=True)
        probs = ex / sm
        loss_val = float(np.mean((mx[:, 0] + np.log(sm[:, 0])) - self.data[np.arange(rows), tgt]))
        out = Tensor(np.array([loss_val], dtype=np.float32), self.requires_grad, (self,), "ce")
        def _bwd():
            if self.requires_grad:
                d = probs.copy()
                d[np.arange(rows), tgt] -= 1.0
                self.grad += d * (1.0 / rows) * float(out.grad[0])
        out._backward = _bwd
        return out

    def backward(self):
        topo = []
        visited = set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        if self.grad is None:
            self.grad = np.ones_like(self.data)
        else:
            self.grad.fill(1.0)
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
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p.data *= (1.0 - self.lr * self.wd)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def _newton_schulz_5(G, iters=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float32)
    trans = X.shape[0] > X.shape[1]
    if trans:
        X = X.T
    X = X / (np.linalg.norm(X) + 1e-7)
    for _ in range(iters):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if trans:
        X = X.T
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

def update_orvex():
    repo_root = Path(__file__).resolve().parent.parent.parent
    subprocess.run(["git", "-C", str(repo_root), "pull", "--ff-only", "origin", "main"], check=True)
    subprocess.run(["cmake", "-S", str(repo_root), "-B", str(repo_root / "build"), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(repo_root / "build"), "-j"], check=True)
    subprocess.run([str(repo_root / "build" / "orvex-audit")], check=True)
    return True
