"""Offline RF-DETR Small inference with the Mini-Z query classifier."""
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from .gating import MIN_DISCOVERY_SCORE, SIDE, predictions, window

MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "rf-detr-small"
HEAD = Path(__file__).with_name("rc_car.npz")
PACK_MODEL = MODEL_DIR.parents[2] / "ai" / "models" / "rf-detr-small"
if not MODEL_DIR.is_dir() or not (MODEL_DIR / "model.safetensors").is_file():
    MODEL_DIR = PACK_MODEL


def available() -> bool:
    return torch_available() or onnx_available()


def onnx_available() -> bool:
    from . import ort_detector
    return ort_detector.available()


def coreml_supported() -> bool:
    """The ONNX model can be compiled for the Apple GPU. Correctness is checked later."""
    from . import ort_detector
    return ort_detector.coreml_supported()


def torch_available() -> bool:
    """Check local assets and optional packages without loading a GPU model."""
    return (HEAD.is_file()
            and all((MODEL_DIR / name).is_file() for name in (
                "config.json", "preprocessor_config.json", "model.safetensors"))
            and all(find_spec(name) is not None for name in (
                "torch", "torchvision", "transformers", "safetensors")))


@lru_cache(maxsize=1)
def load_detector(device="auto"):
    """One model per Studio worker, initialized on the first eligible gap."""
    if device != "cuda" and (device == "cpu" or not torch_available()):
        if onnx_available():
            from . import ort_detector
            return ort_detector.load_detector()
    if device == "cuda" and not torch_available() and onnx_available():
        # Without the PyTorch pack the tested GPU is the Apple GPU through Core ML.
        from . import ort_detector
        return ort_detector.load_detector(coreml=True)
    if not torch_available():
        raise RuntimeError("RF-DETR Small is missing local weights or dependencies.")
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    torch.set_num_threads(4)

    with np.load(HEAD, allow_pickle=False) as f:
        weight, bias = f["weight"], f["bias"]
    if (weight.shape != (1, 256) or bias.shape != (1,) or
            not np.isfinite(weight).all() or not np.isfinite(bias).all()):
        raise ValueError("Invalid Mini-Z classifier weights.")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Unknown inference device.")
    options = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), **options)
    model = AutoModelForObjectDetection.from_pretrained(
        str(MODEL_DIR), use_safetensors=True, **options
    ).eval().to(device)
    if model.config.model_type != "rf_detr" or model.config.d_model != 256:
        raise ValueError("Expected the Roboflow/rf-detr-small checkpoint.")

    @torch.no_grad()
    def predict(frame, prior, gray, backgrounds, *, multiple=False, threshold=MIN_DISCOVERY_SCORE):
        patch, (x0, y0, width, height) = window(frame, prior, min(SIDE, *frame.shape[:2]))
        rgb = torch.from_numpy(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        inputs = processor(images=[rgb.to(device)], return_tensors="pt", device=device)
        output = model(**inputs)
        boxes = output.pred_boxes[0].cpu().numpy() * np.array(
            [width, height, width, height], dtype=np.float32)
        boxes[:, :2] += (x0, y0)
        features = output.last_hidden_state[0].cpu().numpy()
        logits = features @ weight[0] + float(bias[0])
        scores = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        return predictions(boxes, scores, prior, gray, backgrounds, multiple, threshold)

    predict.device = device
    return predict
