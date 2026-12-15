"""ONNX Attention with fully masked rows, including one created by causal masking."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

root = Path(__file__).resolve().parent
for name, dtype, causal in [("boolean", T.BOOL, 1), ("additive", T.FLOAT, 0)]:
    inputs = [h.make_tensor_value_info(x, T.FLOAT, [1, 1, 3, 2]) for x in ("q", "k", "v")]
    inputs.append(h.make_tensor_value_info("mask", dtype, [3, 3]))
    y = h.make_tensor_value_info("y", T.FLOAT, [1, 1, 3, 2])
    node = h.make_node("Attention", ["q", "k", "v", "mask"], ["y"], is_causal=causal)
    model = h.make_model(
        h.make_graph([node], name, inputs, [y]),
        opset_imports=[h.make_opsetid("", 24)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, root / f"{name}.onnx")

    mask = (
        np.array([[False, True, True], [True, False, True], [True, False, True]])
        if causal
        else np.array([[-np.inf] * 3, [0, -np.inf, -np.inf], [-2, -np.inf, -2]], dtype=np.float32)
    )
    np.savez(
        root / f"{name}.npz",
        q=np.zeros((1, 1, 3, 2), dtype=np.float32),
        k=np.zeros((1, 1, 3, 2), dtype=np.float32),
        v=np.array([[[[2, 4], [6, 8], [10, 12]]]], dtype=np.float32),
        y=np.array([[[[0, 0], [2, 4], [6, 8]]]], dtype=np.float32),
        mask=mask,
    )
