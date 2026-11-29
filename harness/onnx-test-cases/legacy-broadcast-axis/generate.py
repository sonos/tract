from pathlib import Path

import onnx
from onnx import TensorProto, helper

root = Path(__file__).resolve().parent
for op in ("Add", "Sub", "Mul", "Div"):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 2])
    w = helper.make_tensor_value_info("w", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 2])
    node = helper.make_node(op, ["x", "w"], ["y"], broadcast=1, axis=0)
    graph = helper.make_graph([node], "legacy_broadcast_axis", [x, w], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 6)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, root / (op.lower() + ".onnx"))
