from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from fastapi import HTTPException

from ...core.bird import TrackPlane
from ...core.drivable import drive_guard
from ...core.frame_reader import median_background, read_frames, tracking_frames
from ...core.hybrid_tracker import HybridSingleObjectTracker
from ...core.joint_tracker import JointTracker
from ...core.motion_lock import MotionLock
from ...core.refinement import review_gaps
from ...core.rf_recovery import available
from ...core.traffic import TrafficTracker
from ..measurements import matrix_for
from ..schemas import AnalysisOptions, TrackRequest
from . import media
from .recording_store import RecordingStore
from .tracking_samples import append_samples, record_association, restore_prefix, sample


@dataclass(slots=True)
class _Job:
    owner: str
    video_id: str
    id: str = field(default_factory=lambda: secrets.token_hex(12))
    cancel: threading.Event = field(default_factory=threading.Event)
    status: str = 'queued'
    progress: float = 0
    message: str = 'Queued'

    @property
    def active(self) -> bool:
        return self.status in ('queued', 'running')

    def snapshot(self) -> dict:
        return {
            'id': self.id,
            'video_id': self.video_id,
            'status': self.status,
            'progress': self.progress,
            'message': self.message,
        }


class TrackingJobs:
    """Own the queue and its lifetime for one application instance."""

    def __init__(self, store: RecordingStore):
        self.store = store
        # The last job remains visible until the next tracking request is accepted.
        self._job: _Job | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-track')
        self._closed = False

    def shutdown(self):
        with self.store.lock:
            self._closed = True
            if self._job:
                self._job.cancel.set()
        # Publication needs the recording lock, so join only after releasing it.
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self.store.lock:
            # A job behind an active scan may never have entered its worker.
            if self._job and self._job.active:
                self._job.status = 'cancelled'
                self._job.message = 'Tracking cancelled'

    def _check_admission_locked(self, detail: str):
        if self._closed:
            raise RuntimeError('Tracking queue is closed.')
        if self._job and self._job.active:
            raise HTTPException(409, detail)

    def _owned_job_locked(self, owner: str, job_id: str) -> _Job:
        job = self._job
        if job is None or job.id != job_id or job.owner != owner:
            raise HTTPException(404, 'Job not found.')
        return job

    def status(self, owner: str, job_id: str) -> dict:
        with self.store.lock:
            return self._owned_job_locked(owner, job_id).snapshot()

    def cancel(self, owner: str, job_id: str) -> dict:
        with self.store.lock:
            job = self._owned_job_locked(owner, job_id)
            job.cancel.set()
            return job.snapshot()

    def active(self, owner: str) -> list[dict]:
        with self.store.lock:
            job = self._job
            return [job.snapshot()] if job and job.active and job.owner == owner else []

    @contextmanager
    def idle_recording(self, owner: str, video_id: str, detail: str) -> Iterator[None]:
        """Keep admission and a short recording operation mutually exclusive."""
        with self.store.lock:
            job = self._job
            if job and job.active and job.owner == owner and job.video_id == video_id:
                raise HTTPException(409, detail)
            yield

    def detect(self, locate: Callable[[], dict]) -> dict:
        with self.store.lock:
            self._check_admission_locked('Finish the current tracking run first.')
            future = self._executor.submit(locate)
        return future.result()

    def _report(self, job: _Job, status: str, message: str, progress: float | None = None):
        with self.store.lock:
            job.status = status
            job.message = message
            if progress is not None:
                job.progress = progress

    def tracking_guard(self, username, video_id, path, frame_range):
        cal = self.store.calibration(username, video_id)
        if not cal or not cal.drive_mask:
            return None
        with self.store.projection_lock:
            plane = TrackPlane(
                path,
                self.store.artifact(username, video_id, 'calibration.json').parent,
                cal,
                matrix_for(cal),
                frame_range=frame_range,
            )
        return drive_guard(plane, cal.drive_mask)

    def _publish(self, job: _Job, path, result, options, offset, allowed, start_at=0):
        def progress(fraction, message):
            self._report(job, 'running', message, offset + (1 - offset) * fraction)

        review_gaps(
            path,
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
                job.status = 'cancelled'
                job.message = 'Tracking cancelled'
                return
            target = self.store.artifact(job.owner, job.video_id, 'tracks.json')
            if target.exists():
                self.store.atomic_json(
                    target.with_name('previous.json'), json.loads(target.read_text(encoding='utf-8'))
                )
            self.store.atomic_json(target, result)
            job.status = 'done'
            job.progress = 1
            job.message = 'Tracking complete'

    def _recover_only(self, job: _Job, options: AnalysisOptions):
        try:
            path = self.store.video(job.owner, job.video_id)
            result = json.loads(
                self.store.artifact(job.owner, job.video_id, 'tracks.json').read_text(encoding='utf-8')
            )
            self._publish(
                job,
                path,
                result,
                options,
                0,
                self.tracking_guard(job.owner, job.video_id, path, media.tracked_range(result)),
            )
        except Exception as exc:  # noqa: BLE001  Every worker failure must reach the polling client.
            self._report(job, 'error', str(exc))

    def _run_job(self, job: _Job, request: TrackRequest):
        try:
            username, video_id = job.owner, job.video_id
            path = self.store.video(username, video_id)
            meta = media.video_metadata(path)
            first_index, last = request.frame, request.end_frame
            count = last - first_index + 1
            self._report(job, 'running', 'Learning the background of the selected range', 0.01)
            indices = np.linspace(first_index, last, min(9, count), dtype=int)
            images = read_frames(path, indices, job.cancel)
            if job.cancel.is_set():
                self._report(job, 'cancelled', 'Tracking cancelled')
                return
            with self.store.lock:
                job.progress = 0.1
            background = median_background(images)
            first = images[0]
            del images
            allowed = self.tracking_guard(username, video_id, path, (first_index, last))
            boxes = [car.bbox for car in request.cars]
            if allowed and any(not allowed((x + w / 2, y + h / 2), request.frame) for x, y, w, h in boxes):
                raise ValueError(
                    'A selected car is outside the track limits. Edit the limits or the selection.'
                )
            joint = TrafficTracker.try_create(
                first,
                boxes,
                background,
                meta['fps'],
                (lambda p: allowed(p, first_index)) if allowed else None,
                request.learn_appearance,
                frame_count=count,
            )
            if joint is None and len(boxes) > 1:
                joint = JointTracker(first, boxes, background, meta['fps'])
            motion = None if joint else MotionLock.try_create(first, boxes[0], background, meta['fps'])
            tracker = None if joint else (motion or HybridSingleObjectTracker(first, boxes[0], background))
            result = {
                'video': dict(id=video_id, **meta),
                'start_frame': first_index,
                'end_frame': last,
                'engine': 'traffic'
                if isinstance(joint, TrafficTracker)
                else 'joint'
                if joint
                else 'motion-lock'
                if motion
                else 'hybrid',
                'limits_applied': allowed is not None,
                'cars': [],
            }

            seeds = joint.initial_samples if joint else [tracker.initial_sample]
            for car, seed in zip(request.cars, seeds):
                result['cars'].append(
                    {
                        'id': car.id,
                        'name': car.name,
                        'bbox': list(car.bbox),
                        'samples': [sample(seed, request.frame)],
                    }
                )
            if request.keep_prefix:
                old = json.loads(
                    self.store.artifact(username, video_id, 'tracks.json').read_text(encoding='utf-8')
                )
                restore_prefix(old, result, request.frame)
            offset = 0.66 if request.rf_detr else 0.85 if request.bidirectional else 1.0
            # TrafficTracker keeps measurements, so the decoder can reuse its images.
            # Its foreground step needs no tracker state: prepare the next frame
            # in the decode threads while the tracker works.
            traffic = isinstance(joint, TrafficTracker)
            with tracking_frames(
                path,
                first_index + 1,
                last,
                job.cancel,
                prefetch=traffic,
                prepare=joint.foreground.prepare if traffic else None,
            ) as frames:
                for index, image, *prepared in frames:
                    kwargs = {'allowed': lambda p, i=index: allowed(p, i)} if allowed else {}
                    if prepared:
                        kwargs['prepared'] = prepared[0]
                    elapsed = index - request.frame
                    rows = (
                        joint.update(image, elapsed, **kwargs)
                        if joint
                        else [tracker.update(image, elapsed, **kwargs)]
                    )
                    append_samples(result, rows, index, request.frame, joint, motion)
                    self._report(
                        job, 'running', f'Tracking {elapsed + 1} / {count} frames · F{index}',
                        0.1 + (offset - 0.1) * elapsed / (count - 1),
                    )
            if job.cancel.is_set():
                self._report(job, 'cancelled', 'Tracking cancelled')
                return
            if joint:
                record_association(result, joint, len(boxes), request.learn_appearance)
            self._publish(job, path, result, request, offset, allowed, request.frame)
        except Exception as exc:  # noqa: BLE001  Every worker failure must reach the polling client.
            self._report(job, 'error', str(exc))

    def enqueue(self, username: str, video_id: str, body: AnalysisOptions) -> dict:
        if body.rf_detr and not available():
            raise HTTPException(422, 'RF-DETR Small weights or dependencies are unavailable.')
        with self.store.lock:
            self._check_admission_locked('Another tracking job is running. Wait or cancel it first.')
            job = _Job(username, video_id)
            if isinstance(body, TrackRequest):
                self._executor.submit(self._run_job, job, body)
            else:
                self._executor.submit(self._recover_only, job, body)
            self._job = job
            return job.snapshot()
