"""CPU RF-DETR recovery using the fixed 512 px graph with the Mini-Z head."""
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from .gating import SIDE, select, window

MODEL = Path(__file__).resolve().parents[3] / "models" / "rf-detr-small" / "mini-z.onnx"
_MEAN = np.array([.485, .456, .406], dtype=np.float32)
_STD = np.array([.229, .224, .225], dtype=np.float32)


def available() -> bool:
    return MODEL.is_file() and find_spec("onnxruntime") is not None


def _pixels(patch):
    # Resize in floating point, as in the RF-DETR image processor. Rounding
    # back to uint8 here can change the ranking of otherwise similar queries.
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32)
    image = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    image = (image / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


@lru_cache(maxsize=1)
def load_detector():
    if not available():
        raise RuntimeError("The local ONNX model or its CPU runtime is missing.")
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])

    def predict(frame, prior, gray, backgrounds):
        patch, (x0, y0, width, height) = window(frame, prior, min(SIDE, *frame.shape[:2]))
        boxes, scores = session.run(["boxes", "scores"], {"pixel_values": _pixels(patch)})
        boxes = boxes * np.array([width, height, width, height], dtype=np.float32)
        boxes[:, :2] += (x0, y0)
        idx = select(boxes, scores, prior, gray, backgrounds)
        if idx is None:
            return None
        cx, cy, w, h = map(float, boxes[idx])
        return dict(x=cx, y=cy, bbox=[cx-w/2, cy-h/2, w, h], score=float(scores[idx]))

    return predict
