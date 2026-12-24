from __future__ import annotations

import secrets
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic

import numpy as np
from fastapi import HTTPException

from ...core.bird import ProjectionInputs, TrackPlane
from ...core.drivable import drive_guard
from ...core.frame_reader import median_background, read_frames, tracking_frames
from ...core.refinement import review_gaps
from ...core.rf_recovery import available
from ...core.tracker_factory import create_tracker
from ..measurements import matrix_for
from ..schemas import AnalysisOptions, Calibration, TrackRequest
from . import job_receipts, media
from .recording_store import Recording, RecordingStore, SetupChanged
from .track_publication import publish_tracks
from .tracking_samples import restore_prefix

_HISTORY_LIMIT = 32
_HISTORY_SECONDS = 15 * 60


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Only inputs that affect whether a camera point can be driven on."""

    calibration: Calibration | None = None
    inputs: ProjectionInputs | None = None

    @classmethod
    def read(cls, recording: Recording):
        try:
            cal = recording.calibration()
            if not cal or not cal.drive_mask or not cal.drive_mask.outer:
                return cls()
            # A finish outside the tracking interval can add a motion registration.
            # Keep that extra frame out of the driving test as well as the comparison.
            cal = cal.model_copy(update={'finish': [], 'finish_reference': 0, 'limits_checked': False})
            return cls(cal, ProjectionInputs.read(recording.path, recording.folder, cal.use_grid))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise SetupChanged() from exc

    def verify(self, recording: Recording):
        if self != self.read(recording):
            raise SetupChanged()


@dataclass(slots=True)
class _Job:
    recording: Recording
    tracks_version: str
    boundary: _Boundary
    id: str = field(default_factory=lambda: secrets.token_hex(12))
    cancel: threading.Event = field(default_factory=threading.Event)
    status: str = 'queued'
    progress: float = 0
    message: str = 'Queued'
    conflict: str | None = None
    output_version: str | None = None

    def snapshot(self) -> dict:
        return {
            'id': self.id,
            'video_id': self.recording.video_id,
            'status': self.status,
            'progress': self.progress,
            'message': self.message,
            **({'conflict': self.conflict} if self.conflict else {}),
            **({'tracks_version': self.output_version} if self.status == 'done' and self.output_version else {}),
        }


class TrackingJobs:
    """Own the queue and its lifetime for one application instance."""

    def __init__(self, store: RecordingStore):
        self.store = store
        self._job: _Job | None = None
        self._finished: dict[str, deque[tuple[float, dict]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-track')
        self._closed = False
        self._capturing = False
        self._scans = 0

    def shutdown(self):
        with self.store.lock:
            self._closed = True
            if self._job:
                self._job.cancel.set()
        # Publication needs the recording lock, so join only after releasing it.
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self.store.lock:
            # A job behind an active scan may never have entered its worker.
            if self._job:
                self._finish_locked(self._job, 'cancelled', 'Tracking cancelled')

    def _check_admission_locked(self, detail: str):
        if self._closed:
            raise RuntimeError('Tracking queue is closed.')
        if self._capturing:
            raise HTTPException(409, 'End the live run before tracking a recording.')
        if self._job:
            raise HTTPException(409, detail)

    def reserve_capture(self):
        """Serialize admission only. Device startup and decoding run outside the lock."""
        with self.store.lock:
            self._check_admission_locked('Finish the current tracking run first.')
            if self._scans:
                raise HTTPException(409, 'Finish the current tracking run first.')
            self._capturing = True

    def release_capture(self):
        with self.store.lock:
            self._capturing = False

    def _finish_locked(self, job: _Job, status: str, message: str):
        """Release admission and retain only public fields for delayed polls."""
        job.status = status
        job.message = message
        job_receipts.finish(job.recording, job.snapshot())
        self._job = None
        if job.output_version and status == 'done':
            # Read the durable receipt for linked results, including after replacement or Trash.
            return
        now = monotonic()
        for owner, history in list(self._finished.items()):
            while history and history[0][0] <= now:
                history.popleft()
            if not history:
                del self._finished[owner]
        history = self._finished.setdefault(job.recording.owner, deque(maxlen=_HISTORY_LIMIT))
        history.append((now + _HISTORY_SECONDS, job.snapshot()))

    def _snapshot_locked(self, owner: str, job_id: str, *, cancel: bool = False) -> dict:
        job = self._job
        if job and job.id == job_id and job.recording.owner == owner:
            if cancel:
                job.cancel.set()
                # An acknowledged cancellation under this lock permanently prevents publication.
                job_receipts.finish(job.recording, dict(job.snapshot(), status='cancelled',
                                                        message='Tracking cancelled'))
            return job.snapshot()
        now = monotonic()
        for expires, snapshot in reversed(self._finished.get(owner, ())):
            if expires <= now:
                break
            if snapshot['id'] == job_id:
                return snapshot.copy()
        receipt = job_receipts.read(self.store, owner, job_id=job_id)
        if receipt:
            return receipt
        raise HTTPException(404, 'Job not found.')

    def last(self, recording: Recording) -> dict | None:
        with self.store.lock:
            recording.verify_current()
            if self._job and self._job.recording == recording:
                return self._job.snapshot()
            return job_receipts.read(self.store, recording.owner, recording=recording)

    def status(self, owner: str, job_id: str) -> dict:
        with self.store.lock:
            return self._snapshot_locked(owner, job_id)

    def cancel(self, owner: str, job_id: str) -> dict:
        with self.store.lock:
            return self._snapshot_locked(owner, job_id, cancel=True)

    def active(self, owner: str) -> list[dict]:
        with self.store.lock:
            job = self._job
            return [job.snapshot()] if job and job.recording.owner == owner else []

    @contextmanager
    def idle_recording(self, owner: str, video_id: str, detail: str) -> Iterator[None]:
        """Keep admission and a short recording operation mutually exclusive."""
        with self.idle_recordings(owner, {video_id}, detail):
            yield

    @contextmanager
    def idle_recordings(self, owner: str, video_ids: set[str], detail: str) -> Iterator[None]:
        with self.store.lock:
            job = self._job
            if job and job.recording.owner == owner and job.recording.video_id in video_ids:
                raise HTTPException(409, detail)
            yield

    def detect(self, locate: Callable[[], dict], *, verify_locked: Callable[[], None] | None = None) -> dict:
        with self.store.lock:
            self._check_admission_locked('Finish the current tracking run first.')
            if verify_locked:
                verify_locked()
            future = self._executor.submit(locate)
            self._scans += 1
        try:
            result = future.result()
            if verify_locked:
                with self.store.lock:
                    verify_locked()
            return result
        finally:
            with self.store.lock:
                self._scans -= 1

    def detect_frame(self, recording: Recording, frame: int, setup: str | None, locate: Callable) -> dict:
        def verify_locked():
            recording.verify_current()
            recording.verify_setup(setup)

        def scan():
            # Another scan can occupy the worker while this request waits.
            with self.store.lock:
                verify_locked()
                boundary = _Boundary.read(recording)
            allowed = self.tracking_guard(recording, (frame, frame), boundary=boundary)
            return locate((lambda point: allowed(point, frame)) if allowed else None)

        return self.detect(scan, verify_locked=verify_locked)

    def _finish(self, job: _Job, status: str, message: str):
        with self.store.lock:
            self._finish_locked(job, status, message)

    def _fail(self, job: _Job, exc: Exception):
        # Keep API messages identical when the worker detects a conflict after admission.
        with self.store.lock:
            if isinstance(exc, HTTPException):
                job.conflict = (exc.headers or {}).get('X-RC-Conflict')
                self._finish_locked(job, 'error', exc.detail)
            else:
                self._finish_locked(job, 'error', str(exc))

    def _progress(self, job: _Job, message: str, progress: float):
        with self.store.lock:
            job.status = 'running'
            job.message = message
            job.progress = progress

    def tracking_guard(self, recording: Recording, frame_range, *, boundary: _Boundary):
        cal = boundary.calibration
        if cal is None:
            return None
        with self.store.projection_lock:
            recording.verify_current()
            plane = TrackPlane(
                recording.path,
                recording.folder,
                cal,
                matrix_for(cal),
                frame_range=frame_range,
                inputs=boundary.inputs,
            )
        return drive_guard(plane, cal.drive_mask)

    def _publish(self, job: _Job, result, options, offset, allowed, start_at=0):
        def prepare(candidate):
            job.output_version = job_receipts.prepare(job.recording, job.id, candidate)

        def progress(fraction, message):
            self._progress(job, message, offset + (1 - offset) * fraction)

        review_gaps(
            job.recording.path,
            result,
            job.cancel,
            progress,
            device=options.device,
            rf_detr=options.rf_detr,
            bidirectional=options.bidirectional,
            allowed=allowed,
            start_at=start_at,
        )
        with self.store.lock:
            if job.cancel.is_set():
                self._finish_locked(job, 'cancelled', 'Tracking cancelled')
                return
            # Do not retarget a completed analysis if the link changed hands during processing.
            job.recording.verify_current()
            job.recording.verify_tracks(job.tracks_version)
            job.boundary.verify(job.recording)
            job.recording.folder.mkdir(parents=True, exist_ok=True)
            publish_tracks(job.recording.tracks_path, result, prepare=prepare if job.recording.source else None)
            job.progress = 1
            self._finish_locked(job, 'done', 'Tracking complete')

    def _execute(self, job: _Job, body: AnalysisOptions):
        try:
            # A frame scan can hold the worker after this job has been admitted.
            recording = job.recording
            recording.verify_current()
            with self.store.lock:
                job.boundary.verify(recording)
                if isinstance(body, TrackRequest):
                    recording.verify_tracks(job.tracks_version)
            if isinstance(body, TrackRequest):
                self._run_job(job, body)
                return
            result = recording.read_tracks(guard=self.store.lock, expected=job.tracks_version)
            allowed = self.tracking_guard(recording, media.tracked_range(result), boundary=job.boundary)
            self._publish(job, result, body, 0, allowed)
        except Exception as exc:  # noqa: BLE001  Every worker failure must reach the polling client.
            self._fail(job, exc)

    def _run_job(self, job: _Job, request: TrackRequest):
        recording = job.recording
        path = recording.path
        meta = media.video_metadata(path, cancel=job.cancel)
        first_index, last = request.frame, request.end_frame
        count = last - first_index + 1
        self._progress(job, 'Learning the background of the selected range', 0.01)
        indices = np.linspace(first_index, last, min(9, count), dtype=int)
        images = read_frames(path, indices, job.cancel)
        if job.cancel.is_set():
            self._finish(job, 'cancelled', 'Tracking cancelled')
            return
        with self.store.lock:
            job.progress = 0.1
        background = median_background(images)
        first = images[0]
        del images
        allowed = self.tracking_guard(recording, (first_index, last), boundary=job.boundary)
        boxes = [car.bbox for car in request.cars]
        if allowed and any(not allowed((x + w / 2, y + h / 2), request.frame) for x, y, w, h in boxes):
            raise ValueError(
                'A selected car is outside the track limits. Edit the limits or the selection.'
            )
        tracker = create_tracker(
            first, boxes, background, meta['fps'],
            (lambda p: allowed(p, first_index)) if allowed else None,
            learn_appearance=request.learn_appearance, frame_count=count,
        )
        cars = tracker.initial_cars([car.model_dump() for car in request.cars], first_index)
        for car, box in zip(cars, boxes):
            car['bbox'] = list(box)
        result = {
            'video': dict(id=recording.video_id, **meta),
            'start_frame': first_index,
            'end_frame': last,
            'engine': tracker.engine,
            'limits_applied': allowed is not None,
            'cars': cars,
        }
        if request.keep_prefix:
            old = recording.read_tracks(guard=self.store.lock, expected=job.tracks_version)
            restore_prefix(old, result, request.frame, path=path)
        offset = 0.66 if request.rf_detr else 0.85 if request.bidirectional else 1.0
        # Only engines with independent preparation can borrow prefetched frames.
        with tracking_frames(
            path,
            first_index + 1,
            last,
            job.cancel,
            prefetch=tracker.prepare is not None,
            prepare=tracker.prepare,
        ) as frames:
            for index, image, *prepared in frames:
                kwargs = {'allowed': lambda p, i=index: allowed(p, i)} if allowed else {}
                if prepared:
                    kwargs['prepared'] = prepared[0]
                elapsed = index - request.frame
                tracker.advance(result, index, first_index, image, **kwargs)
                self._progress(
                    job, f'Tracking {elapsed + 1} / {count} frames · F{index}',
                    0.1 + (offset - 0.1) * elapsed / (count - 1),
                )
        if job.cancel.is_set():
            self._finish(job, 'cancelled', 'Tracking cancelled')
            return
        association = tracker.association()
        if association is not None:
            result['association'] = association
        self._publish(job, result, request, offset, allowed, request.frame)

    def enqueue(self, recording: Recording, body: AnalysisOptions, *,
                expected: str | None = None, setup: str | None = None) -> dict:
        detector_ready = not body.rf_detr or available()
        with self.store.lock:
            self._check_admission_locked('Another tracking job is running. Wait or cancel it first.')
            # A source may have moved to Trash during request validation.
            recording.verify_current()
            if expected is None:
                expected = recording.tracks_version()
            else:
                recording.verify_tracks(expected)
            setup = recording.verify_setup(setup)
            if not detector_ready:
                raise HTTPException(422, 'RF-DETR Small weights or dependencies are unavailable.')
            job = _Job(recording, expected, _Boundary.read(recording))
            job_receipts.admit(recording, job.snapshot(), setup, expected, _HISTORY_LIMIT)
            self._executor.submit(self._execute, job, body)
            self._job = job
            return job.snapshot()
