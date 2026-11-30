"""Batch-first bidirectional LSTM with opposite candidate biases."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

root = Path(__file__).parent
x = np.zeros((3, 2, 1), np.float32)
bias = np.zeros((2, 8), np.float32)
bias[:, 3] = [1, -1]
weights = [
    numpy_helper.from_array(np.zeros((2, 4, 1), np.float32), name)
    for name in ("w", "r")
]
weights.append(numpy_helper.from_array(bias, "b"))


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


node = helper.make_node(
    "LSTM", ["x", "w", "r", "b"], ["y", "h", "c"],
    hidden_size=1, direction="bidirectional", layout=1,
)
graph = helper.make_graph(
    [node], "batch_first", [value("x", x.shape)],
    [value("y", [3, 2, 2, 1]), value("h", [3, 2, 1]), value("c", [3, 2, 1])],
    weights,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, root / "model.onnx")

# Each gate is 1/2. The backward direction visits the second timestep first.
c1 = np.float32(0.5 * np.tanh(1.0))
c2 = c1 + 0.5 * c1
h1, h2 = 0.5 * np.tanh([c1, c2])
def batches(values):
    return np.repeat(np.array(values, dtype=np.float32)[None, ..., None], 3, axis=0)


np.savez(root / "io.npz", x=x, y=batches([[h1, -h2], [h2, -h1]]),
         h=batches([h2, -h2]), c=batches([c2, -c2]))
