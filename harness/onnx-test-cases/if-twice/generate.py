#!/usr/bin/env python3
"""Generate a graph with two If nodes on the same runtime condition."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper


def choice(name, input, output):
    def branch(op):
        out = f"{name}_{op}"
        return helper.make_graph(
            [helper.make_node(op, [input], [out])], out, [],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [2])])
    return helper.make_node("If", ["cond"], [output], name=name,
                            then_branch=branch("Neg"), else_branch=branch("Abs"))


graph = helper.make_graph(
    [choice("first", "x", "m"), choice("second", "m", "y")], "if_twice",
    [helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
     helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
onnx.checker.check_model(model, full_check=True)
here = Path(__file__).resolve().parent
onnx.save(model, here / "model.onnx")
x = np.array([1, -2], np.float32)
np.savez(here / "true.npz", cond=np.array(True), x=x, y=x)
np.savez(here / "false.npz", cond=np.array(False), x=x, y=np.abs(x))
