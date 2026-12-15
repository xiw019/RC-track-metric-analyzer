"""ONNX RF-DETR recovery using the fixed 512 px graph with the Mini-Z head.

The CPU provider runs everywhere. On a Mac the same graph can run on the Apple
GPU through Core ML, but only after verify_coreml() has shown that it matches
the CPU result and is faster on this machine.
"""
from functools import lru_cache
from importlib.util import find_spec
import os
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

from .gating import MIN_DISCOVERY_SCORE, SIDE, predictions, window

MODEL = Path(__file__).resolve().parents[3] / "models" / "rf-detr-small" / "mini-z.onnx"
_MEAN = np.array([.485, .456, .406], dtype=np.float32)
_STD = np.array([.229, .224, .225], dtype=np.float32)
# Core ML's own CPU path returned different detections for this graph, so the
# CPU and Neural Engine modes are never used. The GPU result matches the CPU
# provider. Operators the GPU cannot run fall back to the ONNX CPU provider.
COREML_UNITS = "CPUAndGPU"


def available() -> bool:
    return MODEL.is_file() and find_spec("onnxruntime") is not None


def coreml_supported() -> bool:
    """Core ML is present in this runtime. This does not mean that it is correct."""
    if sys.platform != "darwin" or not available():
        return False
    import onnxruntime as ort
    return "CoreMLExecutionProvider" in ort.get_available_providers()


def coreml_cache() -> Path:
    """Compiled models are large and can be rebuilt, so they belong in Caches."""
    folder = os.environ.get("RC_COREML_CACHE")
    path = Path(folder) if folder else Path.home() / "Library/Caches/RC Track Studio/CoreML"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pixels(patch):
    # Resize in floating point, as in the RF-DETR image processor. Rounding
    # back to uint8 here can change the ranking of otherwise similar queries.
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32)
    image = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    image = (image / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


def _session(coreml=False, units=COREML_UNITS):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if coreml:
        providers.insert(0, ("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": units,
            "RequireStaticInputShapes": "1", "ModelCacheDirectory": str(coreml_cache())}))
    return ort.InferenceSession(str(MODEL), options, providers=providers)


@lru_cache(maxsize=2)
def load_detector(coreml=False):
    if not available():
        raise RuntimeError("The local ONNX model or its runtime is missing.")
    if coreml and not coreml_supported():
        raise RuntimeError("Core ML is unavailable in this ONNX Runtime.")
    session = _session(coreml)

    def predict(frame, prior, gray, backgrounds, *, multiple=False, threshold=MIN_DISCOVERY_SCORE):
        patch, (x0, y0, width, height) = window(frame, prior, min(SIDE, *frame.shape[:2]))
        boxes, scores = session.run(["boxes", "scores"], {"pixel_values": _pixels(patch)})
        boxes = boxes * np.array([width, height, width, height], dtype=np.float32)
        boxes[:, :2] += (x0, y0)
        return predictions(boxes, scores, prior, gray, backgrounds, multiple, threshold)

    predict.device = "cuda" if coreml else "cpu"
    return predict


def _test_patches():
    """Fixed track-like crops: a tiled floor, kerbs and small car-sized blocks."""
    rng = np.random.default_rng(423)
    patches = []
    for n in range(3):
        floor = np.full((SIDE, SIDE, 3), 58 + 8 * n, np.uint8)
        for k in range(0, SIDE, 48):
            cv2.line(floor, (k, 0), (k, SIDE), (85, 85, 85), 1)
            cv2.line(floor, (0, k), (SIDE, k), (85, 85, 85), 1)
        cv2.ellipse(floor, (96, 210), (150, 90), 0, 180, 360, (90, 70, 230), 9)
        for _ in range(3):
            x, y = (int(v) for v in rng.integers(30, 150, 2))
            color = tuple(int(v) for v in rng.integers(40, 255, 3))
            cv2.rectangle(floor, (x, y), (x + 16, y + 9), color, -1)
            cv2.rectangle(floor, (x + 3, y + 2), (x + 8, y + 7), (230, 230, 230), -1)
        patches.append(_pixels(cv2.GaussianBlur(floor, (3, 3), 0)))
    return patches


def _agree(cpu, gpu, tolerance=.01):
    """Scores must match. The highest-ranked boxes must match regardless of order."""
    (cb, cs), (gb, gs) = cpu, gpu
    if np.abs(np.sort(cs) - np.sort(gs)).max() > tolerance:
        return False
    for q in np.argsort(-cs)[:10]:
        if np.abs(gb - cb[q]).max(axis=1).min() > tolerance:
            return False
    return True


def verify_coreml(units=COREML_UNITS, runs=5) -> dict:
    """Compare Core ML with the CPU provider on fixed inputs and time both."""
    inputs = _test_patches()
    sessions = {"cpu": _session(), "coreml": _session(True, units)}
    outputs, timing = {}, {}
    for name, session in sessions.items():
        run = lambda x: session.run(["boxes", "scores"], {"pixel_values": x})
        outputs[name] = [run(x) for x in inputs]  # Also warms up the session.
        samples = []
        for _ in range(runs):
            start = time.perf_counter()
            run(inputs[0])
            samples.append(time.perf_counter() - start)
        timing[name] = statistics.median(samples) * 1000
    matches = all(_agree(c, g) for c, g in zip(outputs["cpu"], outputs["coreml"]))
    return dict(matches=bool(matches), cpu_ms=round(timing["cpu"], 1), coreml_ms=round(timing["coreml"], 1))
