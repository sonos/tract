#!/usr/bin/env python3
"""A product by a matrix kept in a file beside the model, above 64 KiB to be read lazily."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIZE = 129
weights = np.arange(SIZE * SIZE, dtype=np.float32).reshape(SIZE, SIZE) / 1024
graph = helper.make_graph(
    [helper.make_node("MatMul", ["x", "weights"], ["y"], name="product")],
    "external-data",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, SIZE])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, SIZE])],
    [numpy_helper.from_array(weights, "weights")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "model.onnx", save_as_external_data=True, location="weights.bin", size_threshold=0)
x = np.ones((1, SIZE), dtype=np.float32)
np.savez("io.npz", x=x, y=x @ weights)
