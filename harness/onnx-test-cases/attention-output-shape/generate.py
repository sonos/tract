"""Pool an unannotated Attention result with different query and value widths."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def generate(rank):
    q = np.ones((1, 2, 3, 4), dtype=np.float32)
    k = np.ones((1, 1, 3, 4), dtype=np.float32)
    v = np.arange(6, dtype=np.float32).reshape(1, 1, 3, 2)
    inputs = {"Q": q, "K": k, "V": v}
    attrs = {}
    if rank == 3:
        attrs = {"q_num_heads": 2, "kv_num_heads": 1}
        inputs = {n: x.transpose(0, 2, 1, 3).reshape(1, 3, -1) for n, x in inputs.items()}
    nodes = [
        helper.make_node("Attention", list(inputs), ["Y"], **attrs),
        helper.make_node("ReduceMean", ["Y", "axes"], ["pooled"], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "attention_pool",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, x.shape) for n, x in inputs.items()],
        [helper.make_tensor_value_info("pooled", TensorProto.FLOAT, [1])],
        [numpy_helper.from_array(np.arange(1, rank, dtype=np.int64), "axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, f"rank{rank}.onnx")
    # Equal dot products give uniform attention over the values.
    np.savez(f"rank{rank}.npz", **inputs, pooled=np.array([v.mean()]))


for r in (3, 4):
    generate(r)
