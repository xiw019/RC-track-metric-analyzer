"""Exercise corrected Session totals and playback without touching the desktop library."""
from datetime import date

from browser_fixture import main
from mixed_run_fixture import seed_mixed
from practice_clips import rotated_clips
from src.domain.activity import ActivitySession
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


def seed_dashboard(root):
    workspace = ActivityWorkspace(RecordingStore(root), 'local')
    key = 'a' * 24
    workspace.catalogue.save(ActivitySession(key, 'Club practice', date.today()))
    store = PracticeStore(workspace, key)
    store.prepare()

    def stint(at, laps, vehicle=None, review=False, reason='absent'):
        run, stint_id, car = timed_run.admit(store, None, at, vehicle=vehicle, review=review)
        store.sample(stint_id, at, (0, 0, 8, 4))
        for number, duration in enumerate(laps, 1):
            at += duration
            store.sample(stint_id, at, (15, 0, 8, 4))
            store.flush(lap=(stint_id, number, at, duration))
        timed_run.finish(store, run, reason, leaving=[stint_id])
        return run, car

    first, car = stint(10.5, [3, 2])
    rotated_clips(store, first, 10, 2)
    stint(1, [7], vehicle=car, reason='interrupted')
    stint(4, [1], review=True)
    stint(6, [])


if __name__ == '__main__':
    main('frontend/tests/runDashboard.mjs', setup=seed_dashboard)
    main('frontend/tests/mixedRun.browser.mjs', setup=seed_mixed)
    main('frontend/tests/recordingDirectory.browser.mjs')
