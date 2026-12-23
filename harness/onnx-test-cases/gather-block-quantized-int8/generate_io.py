"""ONNX Runtime reference cases for UINT8 GatherBlockQuantized."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(3979)


def make_case(name, rows, cols, block_size, indices, scale_dtype, explicit, constant):
    blocks = (cols + block_size - 1) // block_size
    data = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
    data[0, :2] = [0, 255]
    scales = rng.uniform(0.001, 0.01, (rows, blocks)).astype(scale_dtype)
    tensors = {"data": data, "scales": scales}
    if explicit:
        zero_points = rng.integers(0, 256, (rows, blocks), dtype=np.uint8)
        zero_points[0, :2] = [0, 255]
        tensors["zero_points"] = zero_points
    node = helper.make_node(
        "GatherBlockQuantized",
        ["data", "indices", "scales"] + (["zero_points"] if explicit else []),
        ["output"],
        domain="com.microsoft",
        bits=8,
        block_size=block_size,
        gather_axis=0,
        quantize_axis=1,
    )
    scale_type = TensorProto.FLOAT16 if scale_dtype == np.float16 else TensorProto.FLOAT
    vi = helper.make_tensor_value_info
    inputs = [vi("indices", TensorProto.INT64, list(indices.shape))]
    initializers = []
    if constant:
        initializers = [numpy_helper.from_array(value, key) for key, value in tensors.items()]
        feed = {"indices": indices}
    else:
        inputs += [
            vi(key, scale_type if key == "scales" else TensorProto.UINT8, value.shape)
            for key, value in tensors.items()
        ]
        feed = {"indices": indices, **tensors}
    graph = helper.make_graph(
        [node], name, inputs,
        [vi("output", scale_type, list(indices.shape) + [cols])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    path = ROOT / f"{name}.onnx"
    onnx.save(model, path)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output = session.run(None, feed)[0]
    np.savez_compressed(ROOT / f"{name}.npz", output=output, **feed)
    print(name, output.shape, output.dtype)


if __name__ == "__main__":
    batch = np.array([[0, -1, 2], [3, 2, -5]], dtype=np.int64)
    make_case("asymmetric", 5, 64, 32, batch, np.float32, True, False)
    make_case("implicit_zero", 5, 32, 16, np.array(-1, dtype=np.int64), np.float32, False, True)
    make_case("partial_block", 5, 50, 32, batch, np.float32, True, True)
    make_case("f16_scales", 5, 48, 16, batch, np.float16, True, False)
