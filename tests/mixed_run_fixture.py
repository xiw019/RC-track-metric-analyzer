"""Shared fixture for Run result API and browser checks. Call after seeding the oval."""

from datetime import date
import shutil

from browser_fixture import oval_measurement, save_oval
from src.domain.activity import ActivitySession
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


def seed_mixed(root):
    store = RecordingStore(root)
    workspace = ActivityWorkspace(store, 'local')
    session = ActivitySession('a' * 24, 'Morning', date(2026, 12, 17))
    workspace.catalogue.save(session)
    journal = PracticeStore(workspace, session.id)
    journal.prepare()
    run = None
    # Two non-overlapping Stints can be corrected to the same car.
    for start, duration in [(0, 3), (5, 4)]:
        run, stint, _ = timed_run.admit(journal, run, start, review=start == 5)
        journal.sample(stint, start, (0, 0, 10, 10))
        journal.sample(stint, start + duration, (60, 0, 10, 10))
        journal.flush(lap=(stint, 1, start + duration, duration),
                      leaving=[stint], reason='absent')
    timed_run.finish(journal, run, 'stopped')

    asset, car, video = oval_measurement(store)
    media = workspace.home / 'videos'
    shutil.copyfile(media / 'Oval.avi', media / 'Second.avi')
    _, version = workspace.catalogue.get(session.id)
    for key in (asset, store.asset_id('Second.avi')):
        session, version = workspace.attach(session.id, run, key, None, None, version)
    front, side = [link.id for link in session.runs[0].sources]
    other, other_version = workspace.import_session('Evening', session.date, asset)
    for link, name in [(front, 'Front'), (side, 'Side'), (other.runs[0].sources[0].id, 'Evening')]:
        save_oval(store, link, dict(car, name=name), video)
    return workspace, session, other, other_version
