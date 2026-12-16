from __future__ import annotations

import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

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
from ..schemas import TrackRequest
from . import media
from .recording_store import RecordingStore
from .tracking_samples import append_samples, record_association, restore_prefix, sample


def public_job(job):
    return {k: v for k, v in job.items() if not k.startswith('_')}


class TrackingJobs:
    """Own the queue and its lifetime for one application instance."""

    def __init__(self, store: RecordingStore):
        self.store = store
        self.jobs: dict[str, dict] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-track')

    def shutdown(self):
        for job in self.jobs.values():
            job['_cancel'].set()
        self.executor.shutdown(wait=True, cancel_futures=True)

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

    def publish(self, job, username, video_id, path, result, options, offset, allowed, start_at=0):
        def progress(fraction, message):
            job.update(status='running', progress=offset + (1 - offset) * fraction, message=message)

        review_gaps(
            path,
            result,
            job['_cancel'],
            progress,
            device=options.device,
            rf_detr=options.rf_detr,
            bidirectional=options.bidirectional,
            allowed=allowed,
            start_at=start_at,
        )
        with self.store.lock:
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled')
                return
            target = self.store.artifact(username, video_id, 'tracks.json')
            if target.exists():
                self.store.atomic_json(
                    target.with_name('previous.json'), json.loads(target.read_text(encoding='utf-8'))
                )
            self.store.atomic_json(target, result)
            job.update(status='done', progress=1, message='Tracking complete')

    def recover_only(self, job, username, video_id, options):
        try:
            path = self.store.video(username, video_id)
            result = json.loads(
                self.store.artifact(username, video_id, 'tracks.json').read_text(encoding='utf-8')
            )
            self.publish(
                job,
                username,
                video_id,
                path,
                result,
                options,
                0,
                self.tracking_guard(username, video_id, path, media.tracked_range(result)),
            )
        except Exception as exc:  # noqa: BLE001  Every worker failure must reach the polling client.
            job.update(status='error', message=str(exc))

    def run_job(self, job, username, video_id, request):
        try:
            path = self.store.video(username, video_id)
            meta = media.video_metadata(path)
            first_index, last = request.frame, request.end_frame
            count = last - first_index + 1
            job.update(
                status='running', message='Learning the background of the selected range', progress=0.01
            )
            indices = np.linspace(first_index, last, min(9, count), dtype=int)
            images = read_frames(path, indices, job['_cancel'])
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled')
                return
            job['progress'] = 0.1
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
                job['_cancel'],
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
                    job.update(
                        progress=0.1 + (offset - 0.1) * elapsed / (count - 1),
                        message=f'Tracking {elapsed + 1} / {count} frames · F{index}',
                    )
            if job['_cancel'].is_set():
                job.update(status='cancelled', message='Tracking cancelled')
                return
            if joint:
                record_association(result, joint, len(boxes), request.learn_appearance)
            self.publish(job, username, video_id, path, result, request, offset, allowed, request.frame)
        except Exception as exc:  # noqa: BLE001  Every worker failure must reach the polling client.
            job.update(status='error', message=str(exc))

    def enqueue(self, username, video_id, body):
        if body.rf_detr and not available():
            raise HTTPException(422, 'RF-DETR Small weights or dependencies are unavailable.')
        with self.store.lock:
            if any(j['status'] in ('queued', 'running') for j in self.jobs.values()):
                raise HTTPException(409, 'Another tracking job is running. Wait or cancel it first.')
            self.jobs.clear()
            jid = secrets.token_hex(12)
            job = {
                'id': jid,
                'video_id': video_id,
                'status': 'queued',
                'progress': 0,
                'message': 'Queued',
                '_user': username,
                '_cancel': threading.Event(),
            }
            self.jobs[jid] = job
            if not isinstance(body, TrackRequest):
                self.executor.submit(self.recover_only, job, username, video_id, body)
            else:
                self.executor.submit(self.run_job, job, username, video_id, body)
        return public_job(job)

    def find_job(self, jid, username):
        job = self.jobs.get(jid)
        if not job or job['_user'] != username:
            raise HTTPException(404, 'Job not found.')
        return job
