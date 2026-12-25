#!/usr/bin/env python3
"""Generate an If on the rank of its input, with branches of different ranks."""
from pathlib import Path
import onnx
from onnx import TensorProto, helper


def branch(name, op, inputs, shape):
    return helper.make_graph(
        [helper.make_node(op, inputs, [name])], name, [],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)])


for name, rank, shape in [("then", 2, [2, 1, 3]), ("else", 3, [2, 3])]:
    graph = helper.make_graph(
        [helper.make_node("Shape", ["x"], ["shape"]),
         helper.make_node("Size", ["shape"], ["rank"]),
         helper.make_node("Equal", ["rank", "expected"], ["cond"]),
         helper.make_node("If", ["cond"], ["y"],
                          then_branch=branch("a", "Unsqueeze", ["x", "axis"], [2, 1, 3]),
                          else_branch=branch("b", "Identity", ["x"], [2, 3]))],
        "if_known_condition",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        [helper.make_tensor("expected", TensorProto.INT64, [], [rank]),
         helper.make_tensor("axis", TensorProto.INT64, [1], [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(__file__).resolve().parent / f"{name}.onnx")
