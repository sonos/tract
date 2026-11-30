"""Batch-first bidirectional LSTM with opposite candidate biases."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

root = Path(__file__).parent
x = np.zeros((3, 2, 1), np.float32)
bias = np.zeros((2, 8), np.float32)
bias[:, 3] = [1, -1]
weights = [
    numpy_helper.from_array(np.zeros((2, 4, 1), np.float32), name)
    for name in ("w", "r")
]
weights.append(numpy_helper.from_array(bias, "b"))


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


node = helper.make_node(
    "LSTM", ["x", "w", "r", "b"], ["y", "h", "c"],
    hidden_size=1, direction="bidirectional", layout=1,
)
graph = helper.make_graph(
    [node], "batch_first", [value("x", x.shape)],
    [value("y", [3, 2, 2, 1]), value("h", [3, 2, 1]), value("c", [3, 2, 1])],
    weights,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, root / "model.onnx")

# Each gate is 1/2. The backward direction visits the second timestep first.
c1 = np.float32(0.5 * np.tanh(1.0))
c2 = c1 + 0.5 * c1
h1, h2 = 0.5 * np.tanh([c1, c2])
def batches(values):
    return np.repeat(np.array(values, dtype=np.float32)[None, ..., None], 3, axis=0)


np.savez(root / "io.npz", x=x, y=batches([[h1, -h2], [h2, -h1]]),
         h=batches([h2, -h2]), c=batches([c2, -c2]))


# Random weights and distinct batch rows, checked against onnxruntime. ORT only
# runs layout=0, so the reference is the same node in time-major form, transposed.
rng = np.random.default_rng(0)
batch, seq, inp, hid = 3, 5, 2, 4


def recurrent_case(name, op, gates, state_names, **attrs):
    tensors = {
        "w": rng.uniform(-0.5, 0.5, (2, gates * hid, inp)),
        "r": rng.uniform(-0.5, 0.5, (2, gates * hid, hid)),
        "b": rng.uniform(-0.5, 0.5, (2, 2 * gates * hid)),
    }
    feeds = {"x": rng.uniform(-1, 1, (batch, seq, inp))}
    for s in state_names:
        feeds[s] = rng.uniform(-1, 1, (batch, 2, hid))
    feeds = {k: v.astype(np.float32) for k, v in feeds.items()}
    initializers = [numpy_helper.from_array(v.astype(np.float32), k) for k, v in tensors.items()]
    outputs = ["y", "h", "c"][: 2 + (op == "LSTM")]

    def model(layout):
        def t(name, shape):
            return value(name, shape if layout else [shape[1], shape[0], *shape[2:]])
        node = helper.make_node(
            op, ["x", "w", "r", "b", "", *state_names], outputs,
            hidden_size=hid, direction="bidirectional", layout=layout, **attrs,
        )
        g = helper.make_graph(
            [node], name,
            [t("x", [batch, seq, inp])] + [t(s, [batch, 2, hid]) for s in state_names],
            [value("y", [batch, seq, 2, hid] if layout else [seq, 2, batch, hid])]
            + [t(o, [batch, 2, hid]) for o in outputs[1:]],
            initializers,
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
        onnx.checker.check_model(m, full_check=True)
        return m

    session = ort.InferenceSession(model(0).SerializeToString(), providers=["CPUExecutionProvider"])
    results = session.run(None, {k: v.swapaxes(0, 1) for k, v in feeds.items()})
    expected = {"y": results[0].transpose(2, 0, 1, 3)}
    expected.update({o: r.swapaxes(0, 1) for o, r in zip(outputs[1:], results[1:])})
    onnx.save(model(1), root / f"{name}.onnx")
    np.savez(root / f"{name}.npz", **feeds, **expected)


recurrent_case("lstm-states", "LSTM", 4, ["h0", "c0"])
recurrent_case("gru-states", "GRU", 3, ["h0"], linear_before_reset=1)
