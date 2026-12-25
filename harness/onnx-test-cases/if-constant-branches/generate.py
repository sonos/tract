#!/usr/bin/env python3
"""Generate an If on a runtime condition whose branches are two different constants."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper


def branch(name, values):
    value = helper.make_tensor(name, TensorProto.FLOAT, [2], values)
    return helper.make_graph(
        [helper.make_node("Constant", [], [name], value=value)], name, [],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])])


graph = helper.make_graph(
    [helper.make_node("If", ["cond"], ["chosen"], then_branch=branch("a", [1.0, 2.0]),
                      else_branch=branch("b", [3.0, 4.0])),
     helper.make_node("Neg", ["chosen"], ["y"])],
    "if_constant_branches",
    [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
onnx.checker.check_model(model, full_check=True)
here = Path(__file__).resolve().parent
onnx.save(model, here / "model.onnx")
np.savez(here / "true.npz", cond=np.array(True), y=np.array([-1, -2], np.float32))
np.savez(here / "false.npz", cond=np.array(False), y=np.array([-3, -4], np.float32))
