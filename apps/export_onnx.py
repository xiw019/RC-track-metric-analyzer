"""Export RF-DETR Small and the Mini-Z classifier as one fixed-size ONNX model.

Run with the rc-tracker Python 3.11 interpreter and the local HF packages in
runtime/. The model is validated on CPU before replacing any previous export.
"""
import argparse
from contextlib import nullcontext
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/rf-detr-small"
HEAD = ROOT / "src/core/rf_recovery/rc_car.npz"


def export(output, ort_parent=None):
    sys.path.insert(0, str(ROOT / "runtime"))
    if ort_parent:
        sys.path.insert(0, str(ort_parent))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import torch
    from transformers import AutoModelForObjectDetection
    # The development environment may use the base Conda CPU runtime. Avoid
    # adding its unrelated packages during the Transformers imports.
    if find_spec("onnxruntime") is None and Path(sys.prefix).parent.name == "envs":
        sys.path.append(str(Path(sys.prefix).parents[1] / "Lib/site-packages"))
        try:
            import onnxruntime as ort
        finally:
            sys.path.pop()
    else:
        import onnxruntime as ort

    torch.set_num_threads(4)
    torch.manual_seed(423)
    detector = AutoModelForObjectDetection.from_pretrained(
        str(WEIGHTS), local_files_only=True, trust_remote_code=False,
        attn_implementation="eager").eval()
    if detector.config.model_type != "rf_detr" or detector.config.d_model != 256:
        raise ValueError("Expected the RF-DETR Small checkpoint.")
    with np.load(HEAD, allow_pickle=False) as data:
        weight, bias = data["weight"], data["bias"]
        if weight.shape != (1, 256) or bias.shape != (1,):
            raise ValueError("Unexpected Mini-Z classifier dimensions.")

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = detector
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
            self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32))

        def forward(self, x):
            prediction = self.detector(pixel_values=x)
            logits = torch.nn.functional.linear(prediction.last_hidden_state[0], self.weight, self.bias)
            return prediction.pred_boxes[0], torch.sigmoid(logits)[:, 0]

    wrapped = Wrapped().eval()
    sample = torch.rand(1, 3, 512, 512)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.no_grad():
        graph = Path(tmp) / "mini-z.onnx"
        reference = wrapped(sample)
        embeddings = detector.model.backbone.backbone.embeddings
        if embeddings.position_embeddings.shape[1] != 1025:
            raise ValueError("Expected a 32 x 32 patch grid plus the class token.")
        # At exactly 512 x 512, native inference uses the stored embeddings.
        # Tracing would otherwise force an unsupported antialiased resize.
        embeddings.interpolate_pos_encoding = lambda *a, **kw: embeddings.position_embeddings
        extra = nullcontext()
        if find_spec("onnx") is None:
            # Torch 2.11 serializes the full graph natively. No custom ops or
            # ONNX Script functions are referenced. Skip its optional protobuf
            # post-pass only in a build environment without the onnx package.
            from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
            extra = patch.object(onnx_proto_utils, "_add_onnxscript_fn",
                                 lambda proto, custom_opsets: proto)
        with extra:
            torch.onnx.export(wrapped, (sample,), str(graph), opset_version=17,
                              dynamo=False, input_names=["pixel_values"], output_names=["boxes", "scores"])
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        result = session.run(["boxes", "scores"], {"pixel_values": sample.numpy()})
        for actual, expected in zip(result, reference):
            np.testing.assert_allclose(actual, expected.numpy(), atol=.001, rtol=.0001)
        del session
        os.replace(graph, output)
        print("Validated CPU graph", output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WEIGHTS / "mini-z.onnx")
    parser.add_argument("--ort-parent", type=Path, help="Folder containing onnxruntime")
    args = parser.parse_args()
    export(args.out, args.ort_parent)
