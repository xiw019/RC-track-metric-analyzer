"""Published memory and mask selection rules for SAM 2, on Hugging Face Sam2VideoModel.

samurai       SAMURAI (arXiv 2411.11922). A Kalman filter over the mask box helps choose among
              the three mask proposals; only frames with good mask, object and motion scores
              enter memory. Numbers are those of the released sam2.1_hiera_t config.
dam           DAM4SAM (CVPR 2025). Recent memory is taken every 5th visible frame. A second,
              long-lived memory keeps frames where a rejected proposal pointed at something
              else, which means a distractor was near. Rules follow the released tracker.
samurai-drm   SAMURAI admission for the recent memory plus the distractor memory, the hybrid
              described in arXiv 2512.22624.

These are re-implementations from the papers and the public code, not the authors' code.
"""
from __future__ import annotations

import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F

KF_WEIGHT, STABLE_FRAMES, STABLE_IOU, MEMORY_IOU = .25, 15, .3, .5
RAM_STRIDE, DRM_SLOTS, DRM_GAP, DRM_IOU, DRM_AREA, DRM_DISAGREE = 5, 3, 5, .8, .2, .7
LOOKBACK = 120


def _box(mask):
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return None if not len(ys) else np.array([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1], float)


def _iou(a, b):
    if a is None or b is None:
        return 0.
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / max((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter, 1e-9)


class Kalman:
    """Constant velocity over (cx, cy, aspect, height), with the noise model of ByteTrack and SAMURAI."""
    F = np.eye(8) + np.eye(8, k=4)

    def __init__(self, box):
        z = self.measure(box)
        h = z[3]
        self.x = np.r_[z, np.zeros(4)]
        self.P = np.diag(np.square([h/10, h/10, 1e-2, h/10, h/16, h/16, 1e-5, h/16]))

    @staticmethod
    def measure(b):
        return np.array([(b[0]+b[2])/2, (b[1]+b[3])/2, (b[2]-b[0])/max(b[3]-b[1], 1), b[3]-b[1]])

    def predict(self):
        h = self.x[3]
        Q = np.diag(np.square([h/20, h/20, 1e-2, h/20, h/160, h/160, 1e-5, h/160]))
        self.x, self.P = self.F @ self.x, self.F @ self.P @ self.F.T + Q

    def update(self, box):
        h = self.x[3]
        S = self.P[:4, :4] + np.diag(np.square([h/20, h/20, 1e-1, h/20]))
        K = np.linalg.solve(S, self.P[:4]).T
        self.x = self.x + K @ (self.measure(box) - self.x[:4])
        self.P = self.P - K @ S @ K.T

    def box(self):
        cx, cy, a, h = self.x[:4]
        return np.array([cx - a*h/2, cy - h/2, cx + a*h/2, cy + h/2])


class _Object:
    def __init__(self):
        self.kf, self.stable = None, 0
        self.scores = {}               # frame -> (mask iou, object score, kf iou or None, visible)
        self.sizes, self.last_drm, self.drm = [], -1, {}


def install(model, kind):
    """Patch one model instance. Returns the per-object state for inspection."""
    motion, distractor = kind.startswith("samurai"), kind in ("dam", "samurai-drm")
    state, now = {}, {}
    run, decode = model._run_single_frame_inference, model.mask_decoder.forward

    def run_frame(self, *args, **kw):
        now.update(obj=kw["obj_idx"], frame=kw["frame_idx"], init=kw["is_init_cond_frame"], drm=False)
        o = state.setdefault(kw["obj_idx"], _Object())
        out = run(*args, **kw)
        if now["drm"]:
            o.drm[kw["frame_idx"]] = None  # the session stores the memory features after this call
            o.drm = dict(sorted(o.drm.items())[-DRM_SLOTS:])
        for f in [f for f in o.scores if f < kw["frame_idx"] - LOOKBACK]:
            del o.scores[f]
        return out

    def decoder(*args, **kw):
        masks, ious, tokens, score = decode(*args, **kw)
        o = state[now["obj"]]
        if ious.shape[-1] < 2:
            return masks, ious, tokens, score
        up = F.interpolate(masks[0].float(), size=(model.image_size,) * 2, mode="bilinear", align_corners=False)[0]
        binary = (up > 0).cpu().numpy()
        boxes = [_box(m) for m in binary]
        base = ious[0, 0].float().cpu().numpy()
        kf, pick = None, int(base.argmax())
        if motion:
            if o.kf is None or o.stable == 0:
                if boxes[pick] is not None:
                    o.kf, o.stable = Kalman(boxes[pick]), 1
            else:
                o.kf.predict()
                if o.stable >= STABLE_FRAMES:
                    ks = np.array([_iou(o.kf.box(), b) for b in boxes])
                    mixed = KF_WEIGHT * ks + (1 - KF_WEIGHT) * base
                    pick, kf = int(mixed.argmax()), ks
                    ious = torch.as_tensor(mixed, dtype=ious.dtype, device=ious.device).view_as(ious)
                if base[pick] > STABLE_IOU and boxes[pick] is not None:
                    o.kf.update(boxes[pick])
                    o.stable += 1
                else:
                    o.stable = 0
        present = float(score.flatten()[0]) > 0 and boxes[pick] is not None
        o.scores[now["frame"]] = (base[pick], float(score.flatten()[0]), None if kf is None else kf[pick], present)
        if distractor and not now["init"]:
            n = int(binary[pick].sum()) if present else 0
            typical = np.median([s for s in o.sizes[-300:] if s][-10:]) if any(o.sizes) else 0
            o.sizes.append(n)
            if (n and typical and base[pick] > DRM_IOU and abs(n / typical - 1) <= DRM_AREA
                    and (o.last_drm < 0 or now["frame"] - o.last_drm > DRM_GAP)):
                for k, m in enumerate(binary):
                    rest = (m & ~binary[pick]).astype(np.uint8)
                    if k == pick or not rest.any():
                        continue
                    _, labels, stats, _ = cv2.connectedComponentsWithStats(rest)
                    union = (labels == 1 + stats[1:, 4].argmax()) | binary[pick]
                    if _iou(boxes[pick], _box(union)) <= DRM_DISAGREE:
                        now["drm"], o.last_drm = True, now["frame"]
                        break
        return masks, ious, tokens, score

    def gather(self, session, obj_idx, frame_idx, reverse=False):
        o, store = state[obj_idx], session.output_dict_per_obj[obj_idx]
        first = store["cond_frame_outputs"][min(store["cond_frame_outputs"])]
        for f, out in o.drm.items():
            if out is None:
                o.drm[f] = store["non_cond_frame_outputs"][f]
        long = [(0, first)] + ([(0, out) for f, out in o.drm.items() if f < frame_idx - 1] if distractor else [])
        slots = self.num_maskmem - len(long)
        past, chosen = store["non_cond_frame_outputs"], []

        def good(f):
            s = o.scores.get(f)
            if s is None or f not in past or (f in o.drm and f < frame_idx - 1):
                return False
            if motion:
                return s[0] > MEMORY_IOU and s[1] > 0 and (s[2] is None or s[2] > 0)
            return s[3]
        if motion:
            for f in range(frame_idx - 1, max(0, frame_idx - LOOKBACK), -1):
                if len(chosen) == slots:
                    break
                # The released code always keeps the previous frame.
                if good(f) or (f == frame_idx - 1 and f in past):
                    chosen.append(f)
        else:
            f = frame_idx - 1
            while f > 0 and len(chosen) < slots and f > frame_idx - LOOKBACK:
                if good(f):
                    chosen.append(f)
                    f = ((f - 1) // RAM_STRIDE) * RAM_STRIDE
                else:
                    f -= RAM_STRIDE if chosen else 1
        return long + [(k + 1, past[f]) for k, f in reversed(list(enumerate(chosen)))]

    def pointers(self, session, obj_idx, frame_idx, num_total_frames, device, reverse=False, streaming=False):
        """DAM4SAM: pointers of the distractor frames too, and none from frames without the target."""
        o, store = state[obj_idx], session.output_dict_per_obj[obj_idx]
        offsets, tokens = [], []
        for f, out in [*store["cond_frame_outputs"].items(), *o.drm.items()]:
            if out is not None and f < frame_idx - 1 or f == 0:
                offsets.append(frame_idx - f)
                tokens.append(out["object_pointer"].to(device))
        most = self.config.max_object_pointers_in_encoder
        for f in range(frame_idx - 1, max(0, frame_idx - most), -1):
            out = store["non_cond_frame_outputs"].get(f)
            if out is not None and o.scores[f][3] and (f not in o.drm or f == frame_idx - 1):
                offsets.append(frame_idx - f)
                tokens.append(out["object_pointer"].to(device))
        return offsets, tokens, most

    if distractor:
        model._get_object_pointers = types.MethodType(pointers, model)
    model._run_single_frame_inference = types.MethodType(run_frame, model)
    model.mask_decoder.forward = decoder
    model._gather_memory_frame_outputs = types.MethodType(gather, model)
    return state
