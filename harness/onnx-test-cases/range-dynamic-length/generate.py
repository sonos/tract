#!/usr/bin/env python3
"""A Range whose limit is an input: its length is only known at run time."""

import onnx
from onnx import TensorProto, helper

graph = helper.make_graph(
    [
        helper.make_node("Range", ["start", "limit", "delta"], ["range"], name="range"),
        helper.make_node("Add", ["range", "one"], ["y"], name="add"),
    ],
    "range-dynamic-length",
    [helper.make_tensor_value_info("limit", TensorProto.INT64, [])],
    [helper.make_tensor_value_info("y", TensorProto.INT64, [None])],
    [
        helper.make_tensor("start", TensorProto.INT64, [], [0]),
        helper.make_tensor("delta", TensorProto.INT64, [], [1]),
        helper.make_tensor("one", TensorProto.INT64, [], [1]),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "model.onnx")
