#!/usr/bin/env python3
"""Only count ceil-mode windows that start before the right padding."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

here = Path(__file__).resolve().parent
nodes = []
outputs = []
for op in ("MaxPool", "AveragePool"):
    nodes.extend([
        helper.make_node(op, ["X"], [op], kernel_shape=[2], strides=[2],
                         pads=[1, 1], ceil_mode=1),
        helper.make_node("Shape", [op], [op + "_dims"]),
        helper.make_node("Cast", [op + "_dims"], [op + "_shape"], to=TensorProto.FLOAT),
    ])
    outputs.append(helper.make_tensor_value_info(op + "_shape", TensorProto.FLOAT, [3]))

x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, "N"])
model = helper.make_model(
    helper.make_graph(nodes, "pool_symbolic_ceil", [x], outputs),
    opset_imports=[helper.make_opsetid("", 18)],
    ir_version=9,
)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, here / "model.onnx")

for n, length in [(3, 2), (4, 3)]:
    shape = np.array([1, 1, length], dtype=np.float32)
    np.savez(here / f"io-{n}.npz", X=np.arange(n, dtype=np.float32).reshape(1, 1, n),
             MaxPool_shape=shape, AveragePool_shape=shape)
