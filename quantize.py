"""Static INT8 calibration for a single fixed-shape float32 ONNX input."""
from pathlib import Path
import argparse
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


class Samples(CalibrationDataReader):
    def __init__(self, model, folder):
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input, = session.get_inputs()
        if self.input.type != "tensor(float)" or not all(
                isinstance(d, int) and d > 0 for d in self.input.shape):
            raise ValueError("expected a single fixed-shape float32 input")
        self.files = sorted(folder.glob("*.npy"))
        if not self.files:
            raise ValueError("provide at least one preprocessed NPY tensor")
        self.rewind()

    def rewind(self):
        self.items = iter(self.files)

    def get_next(self):
        path = next(self.items, None)
        if path is None:
            return None
        array = np.load(path, allow_pickle=False)
        if (list(array.shape) != self.input.shape or array.dtype != np.float32
                or not np.isfinite(array).all()):
            raise ValueError("invalid shape, dtype or value in " + path.name)
        return {self.input.name: array}


def convert(source, samples, dest):
    if dest.exists() or source.resolve() == dest.resolve():
        raise ValueError("choose a new output path")
    quantize_static(str(source),str(dest),Samples(source, samples),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    model = onnx.load(str(dest))
    onnx.checker.check_model(model)
    if not any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        raise ValueError("no target operation was quantized")
    ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "calibration_directory", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    convert(args.source, args.calibration_directory, args.output)
