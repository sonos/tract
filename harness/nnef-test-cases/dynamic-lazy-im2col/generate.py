"""Generate exact binary-fraction convolution cases; reference uses NumPy."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SHAPES = [(32, 64), (32, 64), (3, 3), (33, 31), (32, 512), (32, 64)]
CASES = {
    "same": (((1, 1), (1, 1)), (1, 1), (1, 1)),
    "asym": (((2, 1), (1, 2)), (2, 2), (2, 2)),
    "auto": (None, (2, 2), (1, 1)),
    "valid": (((0, 0), (0, 0)), (1, 1), (1, 1)),
}
rng = np.random.default_rng(42)
weights = rng.integers(-2, 3, size=(8, 32, 3, 3)).astype(np.float32) / 8
bias = np.arange(-4, 4, dtype=np.float32) / 16

def nnef_literal(values):
    return "[" + ", ".join(str(float(v)) for v in values.flat) + "]"

def reference(x, padding, stride, dilation):
    if padding is None:
        padding = []
        for n, s, d in zip(x.shape[2:], stride, dilation):
            out = (n + s - 1) // s
            total = max(0, (out - 1) * s + 2 * d + 1 - n)
            padding.append((total // 2, total - total // 2))
    p = np.pad(x, ((0, 0), (0, 0), *padding))
    kh, kw = 1 + 2 * dilation[0], 1 + 2 * dilation[1]
    windows = np.lib.stride_tricks.sliding_window_view(p, (kh, kw), axis=(2, 3))
    windows = windows[:, :, ::stride[0], ::stride[1], ::dilation[0], ::dilation[1]]
    return np.einsum("bchwij,ocij->bohw", windows, weights, optimize=True) + bias[None, :, None, None]

graph = """version 1.0;

extension tract_registry tract_core;
extension tract_symbol H;
extension tract_symbol W;
extension tract_assert H>=3;
extension tract_assert W>=3;

graph network(x) -> (same, asym, auto, valid)
{
    x = tract_core_external(shape = [1, 32, H, W], datum_type = 'f32');
"""
graph += f"    w = reshape({nnef_literal(weights)}, shape = [8, 32, 3, 3]);\n"
graph += f"    b = {nnef_literal(bias)};\n"
for name, (pads, strides, dilations) in CASES.items():
    graph += (
        f"    {name} = conv(x, w, b, border = 'constant', padding = {list(pads) if pads is not None else []}, "
        f"stride = {list(strides)}, dilation = {list(dilations)}, groups = 1);\n"
    )
graph += "}\n"
(HERE / "graph.nnef").write_text(graph)

# A repeated shape with different contents checks geometry caching, not results caching.
# A final return to the original shape checks invalidation after shape switches.
inputs = []
for turn, (h, w) in enumerate(SHAPES):
    # A deterministic nonuniform periodic sequence keeps the fixture compact.
    c, y, x = np.indices((32, h, w))
    data = (((c * 7 + y * 3 + x * 2 + turn * 3) % 5) - 2).astype(np.float32) / 8
    inputs.append(data[None, ...])
bundle = {f"turn_{i}/x": x for i, x in enumerate(inputs)}
for name, (pads, strides, dilations) in CASES.items():
    for i, x in enumerate(inputs):
        y = reference(x, pads, strides, dilations)
        assert np.isfinite(y).all()
        assert np.array_equal(y, y.astype(np.float16).astype(np.float32))
        bundle[f"turn_{i}/{name}"] = y
# Preserve consecutive groups of names in the NPZ directory for the CLI's multi-turn reader.
np.savez_compressed(HERE / "io.npz", **bundle)
np.savez_compressed(HERE / "io-f16.npz", **{k: v.astype(np.float16) for k, v in bundle.items()})
