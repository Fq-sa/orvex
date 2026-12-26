import concurrent.futures
import io
import unittest
import sys
from pathlib import Path

import numpy as np
import orvex as o

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_qwen35 import quantize, write_tensor

close = np.testing.assert_allclose


class PythonTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(14)
        self.x = self.rng.normal(size=(3, 8)).astype(np.float32)

    def test_matmul_and_broadcasting(self):
        x = o.Tensor(self.x, True)
        b = o.Tensor(np.ones((1, 8)), True)
        y = ((2 * x + b) @ x.transpose()).sum()
        y.backward()
        close(b.grad, 3 * self.x.sum(axis=0, keepdims=True), atol=2e-5)
        g = x.grad.copy()
        y.backward()
        close(x.grad, g * 2, atol=2e-5)

    def test_no_grad_detaches(self):
        x = o.Tensor(self.x, True)
        with o.no_grad():
            y = x + 1
            with o.no_grad():
                z = x @ y.transpose()
            self.assertFalse(z.requires_grad)
        with self.assertRaises(RuntimeError):
            y.backward()
        (x * y).sum().backward()
        close(x.grad, self.x + 1)

    def test_deep_graph(self):
        x = o.Tensor([0], True)
        y = x
        for _ in range(1500):
            y = y + 1
        y.backward()
        close(x.grad, [1.0])

    def test_attention(self):
        x = self.x
        q = x.reshape(3, 2, 4).transpose(1, 0, 2)
        scores = q @ q.transpose(0, 2, 1) / 2
        scores[(slice(None),) + np.triu_indices(3, 1)] = -np.inf
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        expected = (p @ q).transpose(1, 0, 2).reshape(3, 8)
        close(o.causal_attention(x, x, x, 2), expected, atol=1e-5)
        close(o.apply_rope_backward(o.apply_rope(x, 2), 2), x, atol=1e-5)

    def test_cross_entropy(self):
        loss, grad = o.cross_entropy_with_grad(np.full((2, 8), 1e9), [0, 3])
        close(loss, np.log(8), atol=1e-5)
        close(grad, (0.125 - np.eye(8)[[0, 3]]) / 2, atol=1e-6)

    def test_gradients(self):
        x = self.x
        dy = self.rng.normal(size=x.shape).astype(np.float32)
        w = x[0].copy()
        ops = [
            (lambda a: o.layer_norm(a, w, w), o.layer_norm_backward(x, w, dy)[0]),
            (lambda a: o.rms_norm(a, w), o.rms_norm_backward(x, w, dy)[0]),
            (o.gelu, o.gelu_backward(x, dy)),
            (lambda a: o.fused_swiglu(a, x), o.fused_swiglu_backward(x, x, dy)[0]),
            (lambda a: o.causal_attention(a, x, x, 2), o.causal_attention_backward(x, x, x, dy, 2)[0]),
        ]
        for fn, grad in ops:
            offset = np.zeros_like(x)
            offset[2, 3] = 0.001
            numeric = np.sum((fn(x + offset) - fn(x - offset)) * dy) / 0.002
            close(grad[2, 3], numeric, atol=0.002)

    def test_conv2d(self):
        x = o.Tensor(np.ones((1, 1, 2, 2)), True)
        w = o.Tensor(np.ones((1, 1, 3, 3)), True)
        b = o.Tensor([2], True)
        y = x.conv2d(w, b, padding=1)
        close(y.data, 6.)
        y.sum().backward()
        close(x.grad, 4.)
        close(b.grad, 4.)
        close(w.grad[0, 0], [[1, 2, 1], [2, 4, 2], [1, 2, 1]])

    def test_grpo(self):
        lp = np.full(2, -np.log(2))
        loss, kl, grad = o.grpo_loss(np.zeros((2, 2)), lp, lp, [0, 1], [1, -1])
        close([loss, kl], 0, atol=1e-6)
        close(grad, [[-.25, .25], [-.25, .25]], atol=1e-6)

    def test_lora_and_optimizers(self):
        for optimizer in (o.AdamW, o.OrvexSCNO):
            layer = o.LoRALinear(np.eye(8), rank=4)
            x = o.Tensor(self.x)
            opt = optimizer(layer.parameters())
            out = layer(x)
            close(out.data, self.x, atol=1e-6)
            out.sum().backward()
            opt.step()
            self.assertLess(layer(x).data.sum(), self.x.sum())
            opt.zero_grad()
            close(layer.B.grad, 0)

    def test_reject_invalid_buffers(self):
        x = self.x
        malformed = [
            lambda: o.matmul(x, np.ones((8, 2, 3))),
            lambda: o.cross_entropy(x, [1, 2]),
            lambda: o.cross_entropy(x, [0, 1, 8]),
            lambda: o.cross_entropy(x, [0, 1, 2**32]),
            lambda: o.cross_entropy(x, [0.1, 1, 2]),
            lambda: o.grpo_loss(x, [1], [1], [0], [1]),
            lambda: o.causal_attention(x, x, x, 3),
            lambda: o.causal_attention(x, x[:2], x, 2),
            lambda: o.apply_rope(x, 0),
            lambda: o.rms_norm(x, np.ones(7)),
            lambda: o.layer_norm(x, x[0], x[0, :5]),
            lambda: o.fused_swiglu(x, x[0]),
            lambda: o.gelu_backward(x, x[0]),
            lambda: o.conv2d(x[None, None], x[None, None], stride=0),
            lambda: o.conv2d_backward(x[None, None], x[None, None], x),
            lambda: o.fused_adamw_step(x.astype(float), x, x, x, .1, .9, .99, 1e-8, .01, 1),
        ]
        for fn in malformed:
            with self.assertRaises(ValueError):
                fn()

    def test_q4_roundtrip(self):
        rows = self.rng.normal(size=(3, 128)).astype(np.float32)
        rows[0] = 0
        packed, scales = quantize(rows)
        self.assertEqual(packed.nbytes + scales.nbytes, rows.size * 34 // 64)
        nibbles = np.stack([packed & 15, packed >> 4], axis=-1).astype(np.float32)
        decoded = (nibbles.reshape(-1, 64) - 8) * scales[:, None]
        self.assertTrue(np.all(np.abs(decoded - rows.reshape(-1, 64)) <= scales[:, None] * 0.501))

        # Exercise a BF16 source spanning two writer chunks with a nonzero file offset.
        values = self.rng.normal(size=(513, 64)).astype("<f4")
        bf16 = (values.view("<u4") >> 16).astype("<u2")
        expected, scales = quantize((bf16.astype("<u4") << 16).view("<f4"))
        out = io.BytesIO()
        out.write(b"prefix")
        record = write_tensor(out, bf16, True)
        self.assertEqual(record["packed_offset"], 6)
        self.assertEqual(record["scales_offset"], 6 + expected.nbytes)
        self.assertEqual(record["scales_bytes"], scales.nbytes)
        self.assertEqual(out.getvalue()[6:], expected.tobytes() + scales.tobytes())
        with self.assertRaises(ValueError):
            quantize(np.full((1, 64), np.nan))

    def test_concurrent_calls(self):
        def multiply(i):
            x = self.x * i
            close(o.matmul(x, x.T), x @ x.T, atol=1e-4, rtol=1e-5)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(multiply, range(20)))


if __name__ == "__main__":
    unittest.main()
