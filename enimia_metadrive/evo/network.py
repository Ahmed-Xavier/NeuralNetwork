"""Tiny pure-NumPy CNN + MLP policy network for neuroevolution.

Using pure NumPy avoids loading PyTorch DLLs in every spawned MetaDrive worker
process while keeping single-sample CPU inference sub-millisecond.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _conv2d_stride(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """Valid 2D convolution on a single sample.

    Args:
        x: (C_in, H, W) float32
        w: (C_out, C_in, kH, kW) float32
        b: (C_out,) float32
        stride: int
    Returns:
        (C_out, H_out, W_out) float32
    """
    _, _, kh, kw = w.shape
    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::stride, ::stride, :, :]
    # windows: (C_in, H_out, W_out, kH, kW)
    out = np.einsum("cxyij,ocij->oxy", windows, w, optimize=True) + b[:, None, None]
    return np.tanh(out).astype(np.float32, copy=False)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class PolicyNetwork:
    """Small strided CNN on cropped grayscale camera image + MLP with sensor vector."""

    def __init__(
        self,
        img_h: int = 48,
        img_w: int = 64,
        vec_dim: int = 43,
        conv1_filters: int = 4,
        conv2_filters: int = 6,
        hidden_dim: int = 16,
        out_dim: int = 3,
    ) -> None:
        self.img_h = img_h
        self.img_w = img_w
        self.vec_dim = vec_dim
        self.conv1_filters = conv1_filters
        self.conv2_filters = conv2_filters
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        # Fixed small strided conv kernels
        self.k1, self.s1 = 5, 4
        self.k2, self.s2 = 3, 2

        h1 = (img_h - self.k1) // self.s1 + 1
        w1 = (img_w - self.k1) // self.s1 + 1
        h2 = (h1 - self.k2) // self.s2 + 1
        w2 = (w1 - self.k2) // self.s2 + 1
        if h2 <= 0 or w2 <= 0:
            raise ValueError(f"Image size {img_h}x{img_w} too small for conv stack -> {h2}x{w2}")

        self.conv_out_shape = (conv2_filters, h2, w2)
        self.conv_flat_dim = conv2_filters * h2 * w2
        self.mlp_in_dim = self.conv_flat_dim + vec_dim

        # Parameter shapes in flat genome order
        self._shapes: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
            ("c1_w", (conv1_filters, 1, self.k1, self.k1)),
            ("c1_b", (conv1_filters,)),
            ("c2_w", (conv2_filters, conv1_filters, self.k2, self.k2)),
            ("c2_b", (conv2_filters,)),
            ("fc1_w", (hidden_dim, self.mlp_in_dim)),
            ("fc1_b", (hidden_dim,)),
            ("fc2_w", (out_dim, hidden_dim)),
            ("fc2_b", (out_dim,)),
        )
        self.genome_size = int(sum(int(np.prod(shape)) for _, shape in self._shapes))

        # Initialize parameters to zero (caller sets genome or calls init_random)
        self.params = {name: np.zeros(shape, dtype=np.float32) for name, shape in self._shapes}

    def init_random(self, rng: np.random.Generator, scale: float = 0.2) -> np.ndarray:
        """Xavier-scaled random initial genome."""
        chunks = []
        for name, shape in self._shapes:
            if name.endswith("_b"):
                arr = np.zeros(shape, dtype=np.float32)
            else:
                fan_in = int(np.prod(shape[1:]))
                std = scale / np.sqrt(max(1, fan_in))
                arr = rng.normal(0.0, std, size=shape).astype(np.float32)
            self.params[name] = arr
            chunks.append(arr.ravel())
        return np.concatenate(chunks).astype(np.float32)

    def set_genome(self, genome: np.ndarray) -> None:
        g = np.asarray(genome, dtype=np.float32).ravel()
        if g.shape != (self.genome_size,):
            raise ValueError(f"Expected genome of length {self.genome_size}, got {g.shape}")
        offset = 0
        for name, shape in self._shapes:
            n = int(np.prod(shape))
            self.params[name] = g[offset : offset + n].reshape(shape).copy()
            offset += n

    def get_genome(self) -> np.ndarray:
        return np.concatenate([self.params[name].ravel() for name, _ in self._shapes]).astype(np.float32)

    def forward(self, image_gray: np.ndarray, vec: np.ndarray) -> Tuple[float, float, float]:
        """Run one forward pass.

        Args:
            image_gray: (H, W) float32 in [0, 1]
            vec: (vec_dim,) float32
        Returns:
            (steer, throttle_target_frac, brake) with:
                steer in [-1, 1]
                throttle_target_frac in [0, 1]
                brake in [0, 1]
        """
        x = image_gray[None, :, :].astype(np.float32, copy=False)
        h = _conv2d_stride(x, self.params["c1_w"], self.params["c1_b"], self.s1)
        h = _conv2d_stride(h, self.params["c2_w"], self.params["c2_b"], self.s2)
        feat = np.concatenate([h.ravel(), vec.astype(np.float32, copy=False)])
        hid = np.tanh(self.params["fc1_w"] @ feat + self.params["fc1_b"])
        raw = self.params["fc2_w"] @ hid + self.params["fc2_b"]

        steer = float(np.tanh(raw[0]))
        target_speed_frac = float(_sigmoid(raw[1]))
        brake = float(_sigmoid(raw[2]))
        return steer, target_speed_frac, brake

    def forward_with_activations(self, image_gray: np.ndarray, vec: np.ndarray) -> Tuple[Tuple[float, float, float], dict]:
        """Forward pass that also returns intermediate CNN and hidden activations for the viewer."""
        x = image_gray[None, :, :].astype(np.float32, copy=False)
        c1 = _conv2d_stride(x, self.params["c1_w"], self.params["c1_b"], self.s1)
        c2 = _conv2d_stride(c1, self.params["c2_w"], self.params["c2_b"], self.s2)
        vec_f = vec.astype(np.float32, copy=False)
        feat = np.concatenate([c2.ravel(), vec_f])
        hid = np.tanh(self.params["fc1_w"] @ feat + self.params["fc1_b"]).astype(np.float32, copy=False)
        raw = self.params["fc2_w"] @ hid + self.params["fc2_b"]

        steer = float(np.tanh(raw[0]))
        target_speed_frac = float(_sigmoid(raw[1]))
        brake = float(_sigmoid(raw[2]))
        outputs = (steer, target_speed_frac, brake)
        acts = {
            "conv1": c1,
            "conv2": c2,
            "hidden": hid,
            "vec": vec_f,
            "outputs": outputs,
        }
        return outputs, acts

    def describe(self) -> str:
        lines = [
            f"PolicyNetwork (image 1x{self.img_h}x{self.img_w} + vec {self.vec_dim} -> 3 outputs):",
        ]
        for name, shape in self._shapes:
            lines.append(f"  {name:>6}: {str(shape):<18} ({int(np.prod(shape)):>5} params)")
        lines.append(f"  TOTAL : {self.genome_size:,} weights")
        return "\n".join(lines)
