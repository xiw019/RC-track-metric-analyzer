"""Stage the private Windows CPU inference runtime and exported RF-DETR model."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "local_data/win-build"
CONDA = Path(sys.prefix)
if CONDA.parent.name == "envs":
    CONDA = CONDA.parents[1]
RUNTIME = CONDA / "Lib/site-packages/onnxruntime"
MODEL = ROOT / "models/rf-detr-small/mini-z.onnx"


def stage(runtime=RUNTIME, model=MODEL, build=BUILD):
    runtime, model, build = map(Path, (runtime, model, build))
    if not model.is_file():
        raise FileNotFoundError(f"Run windows/export_onnx.py first. Missing {model}")
    if not (runtime / "LICENSE").is_file():
        raise FileNotFoundError(f"Supply the installed x64 Python 3.11 onnxruntime folder with --runtime. Missing {runtime}")
    out = build / "ort/onnxruntime"
    out.mkdir(parents=True, exist_ok=True)
    for file in ("__init__.py", "LICENSE", "ThirdPartyNotices.txt", "Privacy.md"):
        shutil.copyfile(runtime / file, out / file)
    # Keep the runtime, omit development utilities, benchmarks and datasets.
    (out / "capi").mkdir(exist_ok=True)
    for file in (runtime / "capi").iterdir():
        if file.is_file() and file.suffix in (".py", ".dll", ".pyd"):
            shutil.copyfile(file, out / "capi" / file.name)
    weights = build / "app/models/rf-detr-small"
    weights.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, weights / "mini-z.onnx")
    # Include a copy of the license text from the installed Transformers package.
    apache = next((ROOT / "runtime").glob("transformers-*.dist-info/licenses/LICENSE"))
    shutil.copyfile(apache, weights / "Apache-2.0.txt")
    (weights / "NOTICE.txt").write_text(
        "RF-DETR Small by Roboflow, https://huggingface.co/Roboflow/rf-detr-small\n"
        "Source implementation from Hugging Face Transformers, https://github.com/huggingface/transformers\n"
        "Modified for RC Track Studio. Fixed-resolution ONNX export with a local Mini-Z classifier.\n"
        "ONNX Runtime by Microsoft. See ort/onnxruntime/LICENSE and ThirdPartyNotices.txt.\n",
        encoding="utf8")
    subprocess.run([str(build / "python/python.exe"), "-I", "-B", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, str(Path('ort').resolve()))
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession('app/models/rf-detr-small/mini-z.onnx', options, providers=['CPUExecutionProvider'])
boxes, scores = session.run(['boxes', 'scores'], {'pixel_values':np.zeros((1, 3, 512, 512), np.float32)})
assert boxes.shape == (300, 4) and scores.shape == (300,)
assert np.isfinite(boxes).all() and np.isfinite(scores).all()
print('ONNX Runtime', ort.__version__, 'CPU inference passed')
"""], check=True, cwd=build, timeout=60)
    return [p for folder in (out, weights) for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--build", type=Path, default=BUILD)
    args = parser.parse_args()
    stage(args.runtime, args.model, args.build)
