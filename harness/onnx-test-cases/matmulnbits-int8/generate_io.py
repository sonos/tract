"""Generate 8-bit MatMulNBits fixtures and ONNX Runtime reference outputs."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent


def generate(name, k, block_size, scale, explicit_zero_points, sparse_input=False):
    n = 4
    blocks = (k + block_size - 1) // block_size
    rng = np.random.default_rng(3979)
    weights = rng.integers(0, 256, (n, blocks, block_size), dtype=np.uint8)
    weights[0, 0, :3] = [0, 128, 255]
    scales = (scale * (1 + np.arange(n * blocks) % 4)).astype(np.float32)
    initializers = {"B": weights, "scales": scales.reshape(n, blocks)}
    if explicit_zero_points:
        initializers["zero_points"] = rng.integers(0, 256, (n, blocks), dtype=np.uint8)
    node = helper.make_node(
        "MatMulNBits", ["A", *initializers], ["Y"], domain="com.microsoft",
        K=k, N=n, bits=8, block_size=block_size, accuracy_level=0,
    )
    graph = helper.make_graph(
        [node], name,
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, n])],
        [numpy_helper.from_array(value, key) for key, value in initializers.items()],
    )
    model = helper.make_model(
        graph, ir_version=10,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    path = ROOT / f"{name}.onnx"
    onnx.save(model, path)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if sparse_input:
        # Select a single weight from each row to check scale precision independently
        # of the accumulation order.
        a = np.zeros((2, k), dtype=np.float32)
        a[0, 0] = a[1, -1] = 1
    else:
        a = rng.integers(-4, 5, (2, k)).astype(np.float32)
    y, = session.run(None, {"A": a})
    np.savez_compressed(ROOT / f"{name}.npz", A=a, Y=y)


if __name__ == "__main__":
    generate("symmetric", k=64, block_size=32, scale=0.125, explicit_zero_points=False)
    generate("asymmetric", k=128, block_size=64, scale=0.25, explicit_zero_points=True)
    generate("partial_block", k=47, block_size=32, scale=0.125, explicit_zero_points=True)
    generate(
        "f32_scales", k=64, block_size=32, scale=1 + 2**-12, explicit_zero_points=False,
        sparse_input=True,
    )
