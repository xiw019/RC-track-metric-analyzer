"""Offline analysis pipeline, independent of the web entry point."""
from __future__ import annotations

import logging
from functools import partial
from .acceleration import resolve_device
from .bidirectional import refine
from .rf_recovery import recover


def find_cars(frame, backgrounds, device, allowed=None):
    """Run a manual discovery request without starting or changing a track."""
    from .rf_recovery.detector import load_detector
    from .rf_recovery.search import search

    selected = resolve_device(device)
    fallback = device == "cuda" and selected != "cuda"

    def discover(accelerator):
        predict = partial(load_detector(accelerator), multiple=True)
        return search(frame, backgrounds, predict, allowed=allowed)

    try:
        boxes = discover(selected)
    except (RuntimeError, ImportError, OSError, ValueError) as exc:
        if selected != "cuda":
            raise
        logging.warning("CUDA search failed. Retrying on CPU. %s", exc)
        fallback = True
        selected = "cpu"
        boxes = discover(selected)
    return dict(candidates=boxes, device=selected, fallback=fallback)


def review_gaps(path, result, cancel, progress, *, device, rf_detr, bidirectional,
                allowed=None, start_at=0):
    """Preserve manual edits before start_at and publish no partial attempt."""
    stage = .73 if bidirectional else 1.
    if rf_detr:
        selected = resolve_device(device)
        fallback = device == "cuda" and selected != "cuda"

        def scan(accelerator):
            name = "GPU" if accelerator == "cuda" else "CPU"
            def report(fraction, message):
                progress(stage*fraction, f"{message} · {name}")
            return recover(path, result, cancel, report, device=accelerator,
                           confirm=True, allowed=allowed, start_at=start_at)

        try:
            scan(selected)
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            if selected != "cuda" or cancel.is_set():
                raise
            logging.warning("CUDA recovery failed. Retrying on CPU. %s", exc)
            fallback = True
            progress(0., "GPU unavailable · Retrying on CPU")
            scan("cpu")
        if cancel.is_set():
            return
        result["recovery"].update(requested=device, fallback=fallback)
    if bidirectional and not cancel.is_set():
        offset = stage if rf_detr else 0.
        def report(fraction, message):
            progress(offset+(1.-offset)*fraction, message)
        report(0., "Checking gaps in both directions")
        subset = dict(result, cars=[dict(car, samples=[s for s in car["samples"]
                                                       if s["frame"] >= start_at])
                                    for car in result["cars"]])
        refine(path, subset, cancel, report, allowed=allowed)
        if not cancel.is_set():
            result["bidirectional"] = subset["bidirectional"]
