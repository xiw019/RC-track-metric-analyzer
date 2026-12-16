"""Track the selected cars with SAM 2.1 / SAM 3 video (Hugging Face transformers), streaming.

Each selection box is a prompt on the first frame. The output has the same
tracks.json format as lab.run, so lab.diagnose and lab.render work on it.

    python -m lab.sam_track VIDEO --start 6000 --frames 1200 --boxes runs/b.json --out runs/sam2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

from src.core.frame_reader import tracking_frames

from .session import metadata


def run(video: Path, start: int, frames: int, boxes, model_id="facebook/sam2.1-hiera-tiny",
        device="cpu", stride=1, memory="sam2") -> dict:
    meta = metadata(video)
    end = min(meta["frames"] - 1, start + frames - 1)
    model = Sam2VideoModel.from_pretrained(model_id).to(device, dtype=torch.float32).eval()
    state = {}
    if memory != "sam2":
        from .sam_memory import LOOKBACK, install
        state = install(model, memory)
    processor = Sam2VideoProcessor.from_pretrained(model_id)
    session = processor.init_video_session(inference_device=device, dtype=torch.float32)
    ids = list(range(1, len(boxes) + 1))
    cars = [[] for _ in boxes]
    timing = []
    with tracking_frames(video, start, end, threading.Event(), prefetch=True) as it, torch.inference_mode():
        for index, image in it:
            if (index - start) % stride:
                continue
            rgb = np.ascontiguousarray(image[..., ::-1])
            t0 = time.perf_counter()
            inputs = processor(images=rgb, device=device, return_tensors="pt")
            if index == start:
                processor.add_inputs_to_inference_session(
                    session, frame_idx=0, obj_ids=ids,
                    input_boxes=[[[x, y, x + w, y + h] for x, y, w, h in boxes]],
                    original_size=inputs.original_sizes[0])
            out = model(inference_session=session, frame=inputs.pixel_values[0])
            masks = processor.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes,
                                                 binarize=False)[0]
            logits = masks[:, 0].float().cpu().numpy()
            timing.append((time.perf_counter() - t0) * 1000)
            # Keep only the most recent frames in the session to bound memory.
            _trim(session, keep=16 if memory == "sam2" else LOOKBACK)
            for k, car in enumerate(cars):
                m = logits[k] > 0
                score = float(logits[k].max())
                if m.any():
                    ys, xs = np.nonzero(m)
                    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                    car.append(dict(frame=index, x=float(xs.mean()), y=float(ys.mean()),
                                    bbox=[float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)],
                                    state="tracked", observed=True, score=score))
                else:
                    last = car[-1] if car else dict(x=boxes[k][0], y=boxes[k][1], bbox=list(boxes[k]))
                    car.append(dict(frame=index, x=last["x"], y=last["y"], bbox=last["bbox"],
                                    state="lost", observed=False, score=score))
            if (index - start) % 300 == 0:
                print(f"  frame {index}  {np.median(timing[-50:]):.0f} ms/frame", flush=True)
    ms = np.array(timing[1:])
    return dict(video=str(video), start=start, end=end, fps=meta["fps"], stride=stride, engine=model_id.split("/")[-1] + ("" if memory == "sam2" else "+" + memory),
                drm_updates=[sorted(o.drm) for o in state.values()],
                requested="sam", boxes=[list(map(float, b)) for b in boxes],
                timing=dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                            max_ms=float(ms.max())),
                cars=[dict(id=i, samples=s) for i, s in enumerate(cars)])


def _trim(session, keep):
    """Drop per-frame state older than `keep` frames, except the prompt frame."""
    for name in ("output_dict_per_obj", "frames_tracked_per_obj"):
        store = getattr(session, name, None)
        if not isinstance(store, dict):
            continue
        for obj in store.values():
            for key in ("non_cond_frame_outputs",) if isinstance(obj, dict) and "non_cond_frame_outputs" in obj else ():
                frames = obj[key]
                for f in sorted(frames)[:-keep]:
                    del frames[f]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, default=1200)
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
    p.add_argument("--device", default="cpu", help="cpu was faster than mps for sam2.1-hiera-tiny")
    p.add_argument("--stride", type=int, default=1, help="Track every Nth frame")
    p.add_argument("--memory", default="sam2", choices=["sam2", "samurai", "dam", "samurai-drm"])
    p.add_argument("--threads", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    result = run(a.video, a.start, a.frames, json.loads(a.boxes.read_text()), a.model, a.device, a.stride, a.memory)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tracks.json").write_text(json.dumps(result))
    t = result["timing"]
    print(f"{result['engine']}: {t['median_ms']:.0f} ms median -> {a.out / 'tracks.json'}")


if __name__ == "__main__":
    main()
