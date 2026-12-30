"""Generate a tiny synthetic ONNX model for CI. No project weights involved."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
import onnx
from onnx import helper as h, TensorProto, numpy_helper
from quantize import convert

with TemporaryDirectory() as tmp:
    base = Path(tmp)
    inp = h.make_tensor_value_info("image", TensorProto.FLOAT, [1,1,8,8])
    out = h.make_tensor_value_info("result", TensorProto.FLOAT, [1,1,6,6])
    kernel = numpy_helper.from_array(np.ones((1,1,3,3),dtype=np.float32), "kernel")
    op = h.make_node("Conv",["image","kernel"],["result"])
    graph = h.make_graph([op],"synthetic",[inp],[out],[kernel])
    fp = base/"example.onnx"
    quant = base/"int8.onnx"
    onnx.save(h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9),fp)
    np.save(base/"one.npy", np.random.default_rng(9).random((1,1,8,8)).astype(np.float32))
    convert(fp,base,quant)
    for path in (fp,quant):
        subprocess.run([sys.executable,"device.py",str(path),"--runs","3"],check=True)
