"""Causal Attention offsets the query position by the number of cached keys."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

root = Path(__file__).parent


def info(name, length):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, length, 4])


def make_model(name, cached):
    inputs = [info("q", "Q"), info("k", "K"), info("v", "K")]
    outputs = [info("y", "Q")]
    names = ["q", "k", "v"]
    if cached:
        inputs.extend([info("pk", "P"), info("pv", "P")])
        outputs.extend([info("present_k", "T"), info("present_v", "T")])
        names.extend(["", "pk", "pv"])
    node = helper.make_node("Attention", names, [o.name for o in outputs], is_causal=1)
    graph = helper.make_graph([node], name, inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, root / f"{name}.onnx")


make_model("model", False)
make_model("cached", True)
for nq, nk, past in [(2, 4, 0), (4, 2, 0), (2, 4, 1)]:
    q = np.zeros((1, 1, nq, 4), dtype=np.float32)
    keys = np.zeros((1, 1, past + nk, 4), dtype=np.float32)
    values = keys + np.arange(1, 2 * (past + nk), 2, dtype=np.float32).reshape(1, 1, -1, 1)
    y = np.stack([values[:, :, : past + i + 1].mean(axis=2) for i in range(nq)], axis=2)
    io = dict(q=q, k=keys[:, :, past:], v=values[:, :, past:], y=y)
    if past:
        io.update(pk=keys[:, :, :past], pv=values[:, :, :past], present_k=keys, present_v=values)
    np.savez(root / ("cached.npz" if past else f"io-{nq}-{nk}.npz"), **io)
