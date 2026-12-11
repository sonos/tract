"""Write MediaPipe's selfie_multiclass_256x256 TFLite file as the ONNX graph the page runs.

The ONNX graph takes RGB as [1, 3, 256, 256] in [-1, 1] and returns one [1, 1, 256, 256]
person probability: one minus the background class of the model's six-class softmax.
Only the operators and options that this file uses are handled.
"""

import struct

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

ADD, CONV, DEPTHWISE, MUL, RESHAPE, RESIZE, SOFTMAX = 0, 3, 4, 18, 22, 23, 25
TRANSPOSE, TRANSPOSE_CONV, SUM, RESIZE_NEAREST = 39, 67, 74, 97
DTYPES = {0: "<f4", 2: "<i4"}
TO_NCHW, TO_NHWC = [0, 3, 1, 2], [0, 2, 3, 1]


class Table:
    """A FlatBuffers table. Fields are numbered as in TFLite's schema.fbs."""

    def __init__(self, data, offset):
        self.data, self.offset = data, offset
        self.vtable = offset - struct.unpack_from("<i", data, offset)[0]

    def at(self, field):
        slot = 4 + 2 * field
        if slot >= struct.unpack_from("<H", self.data, self.vtable)[0]:
            return None
        relative = struct.unpack_from("<H", self.data, self.vtable + slot)[0]
        return self.offset + relative if relative else None

    def scalar(self, field, kind, default=0):
        at = self.at(field)
        return default if at is None else struct.unpack_from("<" + kind, self.data, at)[0]

    def follow(self, at):
        return at + struct.unpack_from("<I", self.data, at)[0]

    def table(self, field):
        return Table(self.data, self.follow(self.at(field)))

    def vector(self, field):
        at = self.at(field)
        if at is None:
            return 0, 0
        at = self.follow(at)
        return at + 4, struct.unpack_from("<I", self.data, at)[0]

    def ints(self, field):
        at, count = self.vector(field)
        return list(struct.unpack_from(f"<{count}i", self.data, at))

    def tables(self, field):
        at, count = self.vector(field)
        return [Table(self.data, self.follow(at + 4 * i)) for i in range(count)]

    def bytes(self, field):
        at, count = self.vector(field)
        return self.data[at : at + count]


class Converter:
    """Tensors are tracked in the layout that made them: channels-first out of a
    convolution, TFLite's own order out of a reshape or a transpose."""

    def __init__(self, data):
        model = Table(data, struct.unpack_from("<I", data, 0)[0])
        self.opcodes = [max(c.scalar(0, "b"), c.scalar(3, "i")) for c in model.tables(1)]
        self.graph, self.buffers = model.tables(2)[0], model.tables(4)
        self.tensors = self.graph.tables(0)
        self.nodes, self.initializers, self.names = [], [], {}

    def shape(self, tensor):
        return self.tensors[tensor].ints(0)

    def constant(self, tensor):
        info = self.tensors[tensor]
        raw = self.buffers[info.scalar(2, "I")].bytes(0)
        return np.frombuffer(raw, DTYPES[info.scalar(1, "b")]).reshape(info.ints(0)) if raw else None

    def add(self, op, inputs, **attributes):
        output = f"t{len(self.nodes)}"
        self.nodes.append(helper.make_node(op, inputs, [output], name=f"{op}_{len(self.nodes)}", **attributes))
        return output

    def const(self, array):
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def get(self, tensor, layout):
        if (tensor, layout) not in self.names:
            other = "NHWC" if layout == "NCHW" else "NCHW"
            perm = TO_NCHW if layout == "NCHW" else TO_NHWC
            self.names[tensor, layout] = self.add("Transpose", [self.names[tensor, other]], perm=perm)
        return self.names[tensor, layout]

    def pads(self, node, source, kernel, strides):
        if node.scalar(0, "b") == 1:
            return [0, 0, 0, 0]
        before, after = [], []
        for size, k, s in zip(self.shape(source)[1:3], kernel, strides):
            total = max((-(-size // s) - 1) * s + k - size, 0)
            before.append(total // 2)
            after.append(total - total // 2)
        return before + after

    def convolution(self, node, inputs, depthwise):
        kernel = self.constant(inputs[1])
        strides = [node.scalar(2, "i"), node.scalar(1, "i")]
        size = list(kernel.shape[1:3])
        weights = kernel.transpose(3, 0, 1, 2) if depthwise else kernel.transpose(0, 3, 1, 2)
        output = self.add(
            "Conv",
            [self.get(inputs[0], "NCHW"), self.const(weights), self.const(self.constant(inputs[2]))],
            kernel_shape=size,
            strides=strides,
            pads=self.pads(node, inputs[0], size, strides),
            group=kernel.shape[3] if depthwise else 1,
        )
        activation = node.scalar(4 if depthwise else 3, "b")
        assert activation in (0, 1), f"activation {activation}"
        return self.add("Relu", [output]) if activation else output

    def binary(self, op, inputs):
        layout = "NCHW" if any((i, "NCHW") in self.names for i in inputs) else "NHWC"
        operands = []
        for i in inputs:
            value = self.constant(i)
            if value is None:
                operands.append(self.get(i, layout))
            else:
                channels = value.reshape(1, -1, 1, 1) if layout == "NCHW" else value
                operands.append(self.const(channels))
        return self.add(op, operands), layout

    def step(self, op):
        code, node = self.opcodes[op.scalar(0, "I")], op.table(4) if op.at(4) else None
        inputs, output = op.ints(1), op.ints(2)[0]
        layout = "NCHW"
        if code in (CONV, DEPTHWISE):
            name = self.convolution(node, inputs, code == DEPTHWISE)
        elif code in (ADD, MUL):
            name, layout = self.binary("Add" if code == ADD else "Mul", inputs)
        elif code in (RESIZE, RESIZE_NEAREST):
            sizes = [self.shape(output)[i] for i in TO_NCHW]
            name = self.add(
                "Resize",
                [self.get(inputs[0], "NCHW"), "", "", self.const(np.array(sizes, np.int64))],
                mode="linear" if code == RESIZE else "nearest",
                coordinate_transformation_mode="half_pixel",
                nearest_mode="round_prefer_ceil",
            )
        elif code == TRANSPOSE_CONV:
            kernel = self.constant(inputs[1])
            name = self.add(
                "ConvTranspose",
                [
                    self.get(inputs[2], "NCHW"),
                    self.const(kernel.transpose(3, 0, 1, 2)),
                    self.const(self.constant(inputs[3])),
                ],
                kernel_shape=list(kernel.shape[1:3]),
                strides=[node.scalar(2, "i"), node.scalar(1, "i")],
            )
        else:
            layout = "NHWC"
            source = self.get(inputs[0], "NHWC")
            if code == RESHAPE:
                name = self.add("Reshape", [source, self.const(np.array(self.shape(output), np.int64))])
            elif code == TRANSPOSE:
                name = self.add("Transpose", [source], perm=self.constant(inputs[1]).tolist())
            elif code == SOFTMAX:
                name = self.add("Softmax", [source], axis=-1)
            elif code == SUM:
                axes = self.constant(inputs[1]).reshape(-1).astype(np.int64)
                name = self.add("ReduceSum", [source, self.const(axes)], keepdims=1)
            else:
                raise SystemExit(f"selfie_multiclass: TFLite operator {code} is not handled")
        self.names[output, layout] = name

    def convert(self):
        self.names[self.graph.ints(1)[0], "NCHW"] = "pixel_values"
        for op in self.graph.tables(3):
            self.step(op)
        classes = self.add("Softmax", [self.get(self.graph.ints(2)[0], "NCHW")], axis=1)
        ends = [self.const(np.array(v, np.int64)) for v in ([0], [1], [1])]
        background = self.add("Slice", [classes, *ends])
        person = self.add("Sub", [self.const(np.float32(1)), background])
        self.nodes[-1].output[0] = person = "person"
        value = lambda name, channels: helper.make_tensor_value_info(
            name, TensorProto.FLOAT, [1, channels, 256, 256]
        )
        graph = helper.make_graph(
            self.nodes, "selfie_multiclass", [value("pixel_values", 3)], [value(person, 1)], self.initializers
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        return model


def convert(source, destination):
    save(Converter(source.read_bytes()).convert(), destination)
