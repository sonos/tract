#!/usr/bin/env python3
"""Weights and io.npz for the nnef-lazy-weights case.

A [1, 256] x [256, 128] matmul plus a bias: the 128 KB weight is over the default eager size
and loads lazily, the 512-byte bias loads as usual.
"""

import struct

import numpy as np


def write_dat(path, array):
    data = array.astype("<f4").tobytes()
    dims = list(array.shape) + [0] * (8 - array.ndim)
    header = struct.pack(
        "<2sBBII8IIHH32s44s", b"\x4e\xef", 1, 0, len(data), array.ndim, *dims, 32, 0, 0, b"", b""
    )
    assert len(header) == 128
    with open(path, "wb") as f:
        f.write(header + data)


rng = np.random.default_rng(3)
w = rng.standard_normal((256, 128)).astype(np.float32) / 16
b = rng.standard_normal((1, 128)).astype(np.float32)
x = rng.standard_normal((1, 256)).astype(np.float32)
write_dat("w.dat", w)
write_dat("b.dat", b)
np.savez("io.npz", input=x, output=x @ w + b)
