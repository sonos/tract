#!/usr/bin/env python3
"""Mod with a smaller dividend broadcast against a larger constant divisor."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto
for name,dtype,fmod in [("f32",TensorProto.FLOAT,1),("i64",TensorProto.INT64,0)]:
    np_dtype = np.float32 if dtype == TensorProto.FLOAT else np.int64
    divisor = onnx.numpy_helper.from_array(np.array([3,-3,2],dtype=np_dtype),"b")
    model=helper.make_model(helper.make_graph(
        [helper.make_node("Mod",["a","b"],["y"],fmod=fmod)],name,
        [helper.make_tensor_value_info("a",dtype,[2,1])],
        [helper.make_tensor_value_info("y",dtype,[2,3])],[divisor]),
        opset_imports=[helper.make_opsetid("",18)],ir_version=10)
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,Path(__file__).resolve().parent/(name+".onnx"))
