"""Bounded, in-memory QA observations for a single live capture and its ordered writer."""

from collections import deque
from math import isfinite
from threading import Lock
from time import perf_counter
from weakref import ref

from src.web.services.practice_writer import PracticeWriter


class _QueuedWrite:
    """Time the producer's actual Future.result waits, including a full queue."""

    def __init__(self, future, trace):
        self.done = future.done
        self._future = future
        self._trace = trace

    def result(self):
        if self.done():
            return self._future.result()
        start = perf_counter()
        try:
            return self._future.result()
        finally:
            self._trace.waited(start)


class _Pending(deque):
    def append(self, future):
        super().append(_QueuedWrite(future, self.trace))
        with self.trace.lock:
            totals = self.trace.totals
            totals['pending_peak'] = max(totals['pending_peak'], self.depth())

    def depth(self):
        return sum(not task.done() for task in tuple(self))


class _Writer(PracticeWriter):
    def __init__(self, trace, path, **kwargs):
        super().__init__(path, **kwargs)
        self._pending = _Pending()
        self._pending.trace = trace

    def _write(self, batch):
        trace = self._pending.trace
        with trace.lock:
            trace.started = perf_counter()
        success = False
        try:
            super()._write(batch)
            success = True
        finally:
            trace.finished(batch, success)


class PressureTrace:
    """Patch practice_store.PracticeWriter with trace.writer and call frame at callback entry."""

    def __init__(self, fps):
        if not isfinite(fps) or fps <= 0:
            raise ValueError('Expected a positive frame rate.')
        self.threshold = 1.6 / fps
        self.lock = Lock()
        self.started = self.previous = self.queue = None
        self.gaps = []
        self.interval = self._interval()
        self.totals = dict(frames=0, pts_gaps=0, arrival_gaps=0, max_pts_gap_ms=0., max_arrival_gap_ms=0.,
                           pending_peak=0, last_committed_at=None, producer_waits=0, max_producer_wait_ms=0.,
                           **self.interval)

    @staticmethod
    def _interval():
        return dict(writes=0, failed_writes=0, max_write_ms=0., producer_wait_ms=0.)

    def writer(self, path, **kwargs):
        writer = _Writer(self, path, **kwargs)
        self.queue = ref(writer._pending)
        return writer

    def waited(self, start):
        with self.lock:
            ms = (perf_counter() - start) * 1000
            self.totals['producer_waits'] += 1
            self.totals['producer_wait_ms'] += ms
            self.totals['max_producer_wait_ms'] = max(self.totals['max_producer_wait_ms'], ms)
            self.interval['producer_wait_ms'] += ms

    def finished(self, batch, success):
        with self.lock:
            ms = (perf_counter() - self.started) * 1000
            self.started = None
            for stats in (self.totals, self.interval):
                stats['writes' if success else 'failed_writes'] += 1
                stats['max_write_ms'] = max(stats['max_write_ms'], ms)
            if success and batch.samples:
                self.totals['last_committed_at'] = float(max(row[1] for row in batch.samples))

    def frame(self, at):
        with self.lock:
            now = perf_counter()
            at = float(at)
            self.totals['frames'] += 1
            if self.previous is not None:
                pts, arrival = at - self.previous[0], now - self.previous[1]
                for name, seconds in (('pts', pts), ('arrival', arrival)):
                    self.totals[name + '_gaps'] += int(seconds > self.threshold)
                    key = f'max_{name}_gap_ms'
                    self.totals[key] = max(self.totals[key], seconds * 1000)
                if max(pts, arrival) > self.threshold:
                    self._gap(at, pts, arrival, now)
            self.previous = at, now
            self.interval = self._interval()

    def _gap(self, at, pts, arrival, now):
        queue = self.queue() if self.queue else None
        gap = dict(at=at, pts_ms=pts * 1000, arrival_ms=arrival * 1000,
                   pending=queue.depth() if queue else 0, writing=self.started is not None, **self.interval)
        if self.started is not None:
            gap['max_write_ms'] = max(gap['max_write_ms'], (now - self.started) * 1000)
        self.gaps.append(gap)
        self.gaps.sort(key=lambda item: max(item['pts_ms'], item['arrival_ms']), reverse=True)
        del self.gaps[8:]

    def summary(self):
        with self.lock:
            return dict(self.totals, gaps=[gap.copy() for gap in self.gaps])
