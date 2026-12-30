"""Offline queue example and standalone ONNX CPU throughput measurement."""
import argparse
import json
import math
import platform
import statistics
from time import perf_counter


def next_audio(connected, local_warning=None, description=None):
    if local_warning:
        return local_warning
    if not connected:
        return "offline_notice.wav"
    return description


def summarize(times):
    if not times or min(times) <= 0:
        raise ValueError("expected positive timings")
    return dict(runs=len(times), p50_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(.95 * len(times)) - 1],
                calls_per_second=1000 / statistics.mean(times))


if __name__ == "__main__":
    import numpy as np
    import onnxruntime as ort
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    model = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp, = model.get_inputs()
    if not all(isinstance(d, int) and d > 0 for d in inp.shape):
        parser.error("export a fixed input shape")
    dtype = {"tensor(float)":np.float32, "tensor(float16)":np.float16}[inp.type]
    x = {inp.name: np.random.default_rng(17).random(inp.shape).astype(dtype)}
    for _ in range(10):
        model.run(None, x)
    times = []
    for _ in range(args.runs):
        start = perf_counter()
        model.run(None, x)
        times.append(1000 * (perf_counter() - start))
    print(json.dumps(dict(machine=platform.machine(), runtime=ort.__version__,
                          shape=inp.shape, **summarize(times)), indent=2))
