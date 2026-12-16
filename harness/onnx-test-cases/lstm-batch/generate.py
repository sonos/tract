"""Single-direction LSTMs with several batch rows and no initial states.

The zero initial h and c are equal constants, which tract shares. References come
from onnxruntime.
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

root = Path(__file__).parent
rng = np.random.default_rng(0)
seq, inp, hid = 3, 3, 4


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def case(direction, batch):
    weights = {"w": (1, 4 * hid, inp), "r": (1, 4 * hid, hid), "b": (1, 8 * hid)}
    initializers = [
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, shape).astype(np.float32), name)
        for name, shape in weights.items()
    ]
    x = rng.uniform(-1, 1, (seq, batch, inp)).astype(np.float32)
    outputs = {"y": [seq, 1, batch, hid], "h": [1, batch, hid], "c": [1, batch, hid]}
    node = helper.make_node(
        "LSTM", ["x", *weights], list(outputs), hidden_size=hid, direction=direction
    )
    graph = helper.make_graph(
        [node], "lstm_batch", [value("x", x.shape)],
        [value(name, shape) for name, shape in outputs.items()], initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    expected = dict(zip(outputs, session.run(None, {"x": x})))
    name = f"{direction}-batch{batch}"
    onnx.save(model, root / f"{name}.onnx")
    np.savez(root / f"{name}.npz", x=x, **expected)


for direction in ("forward", "reverse"):
    for batch in (2, 4):
        case(direction, batch)
