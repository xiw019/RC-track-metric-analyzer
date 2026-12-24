"""Select one timing result per outing without joining unrelated source clocks."""

import hashlib
import json

from . import measurement_index
from .activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from .practice_store import PracticeStore
from .recording_assignments import assigned_vehicles
from .vehicle_directory import names
from .vehicle_shells import Shells


def _snapshot(workspace, db, session, run):
    live, links = workspace.catalogue.result_sources(db, session, run)
    results = []
    if live:
        # A live journal grows by committed passages. Its identity survives each append.
        results.append(dict(id='live', kind='live', revision=run, published=True))
    reports = {}
    for link in links:
        report = workspace.store.bound_report(workspace.home, link)
        indexed = measurement_index.lookup(db, report)
        tracks = report.editor_version(indexed['analysis']) if indexed else report.tracks_version()
        if tracks == 'none':
            continue
        reports[link.link.id] = report
        setup = report.setup_version()
        results.append(dict(id=link.link.id, kind='recording', name=link.view.name,
                            revision=tracks + '.' + setup, published=bool(indexed and indexed['setup'] == setup)))

    choice = db.execute('SELECT source, revision, generation FROM run_result_choices '
                        'WHERE session=? AND run=?', (session, run)).fetchone()
    return results, choice, reports


def _measurement(result):
    if result['kind'] == 'live':
        return result['revision']
    tracks, setup = result['revision'].split('.')
    return tracks.partition(':')[0] + '.' + setup


def _present(session, run, results, choice):
    if choice:
        # Never switch to a different generation behind a driver's explicit choice.
        adopted = next((r['id'] for r in results
                        if (r['id'], _measurement(r)) == (choice[0], choice[1])), None)
    elif len(results) == 1 or (results and results[0]['kind'] == 'live'):
        adopted = results[0]['id']
    else:
        adopted = None
    # Filling a missing index should not invalidate the preview that prepared it.
    candidates = [(r['id'], r['revision']) for r in results]
    token = json.dumps([session, run, candidates, list(choice) if choice else None])
    version = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=6).digest(), 'big') + 1
    selected = next((r for r in results if r['id'] == adopted), None)
    if selected:
        publication = 'ready' if selected['published'] else 'pending'
    else:
        publication = 'review' if choice or results else 'empty'
    return dict(session_id=session, run_id=run, version=version, results=results, adopted=adopted,
                publication=publication, needs_review=publication == 'review')


def _select(current, change):
    selected = next((r for r in current['results'] if r['id'] == change.adopted), None)
    if selected is None:
        raise NotFound('This result is not available for this Run.')
    if change.version != current['version']:
        raise Conflict('Run results changed. Refresh before choosing a result.')
    return selected


def _live_rows(journal, directory, shells):
    for row in journal:
        identity = row['vehicle_id']
        yield dict(id=row['id'], run=row['run'], vehicle=row['vehicle'], vehicle_id=identity,
                   name=directory.get(identity, ''), reason=row['reason'], review=row['review'],
                   previous_shell=not shells.current(row['id'], identity), laps=row['laps'])


def _recorded_rows(db, session, run, selected, cars):
    link, revision = selected['id'], selected['revision']
    tracks = revision.split('.')[0]
    assigned = assigned_vehicles(db, session, run, link, tracks)
    rows = []
    for car in cars:
        # Unassigned observations cannot group across links or analysis generations.
        key = f"{link}/{tracks.partition(':')[0]}/{car['track']}"
        vehicle = assigned.get(car['track'])
        rows.append(dict(id=key, run=run, link=link, vehicle_id=vehicle['id'] if vehicle else key,
                         vehicle=vehicle and vehicle['number'], review=not vehicle, reason=None,
                         name=vehicle['name'] if vehicle else car['name'], laps=car['laps']))
    return rows


def standings(workspace, session):
    """Read one clock per Run. The unfiltered Live journal stays independently accessible."""
    entries, pending, damaged = [], [], []
    with workspace.catalogue.transaction() as db:
        activity = workspace.catalogue.session(db, session)
        directory = names(db)
        shells = Shells(db, session)
        journal = {}
        for row in PracticeStore(workspace, session)._history(db):
            journal.setdefault(row['run'], []).append(row)
        for run in activity.runs:
            if not run.sources:
                entries.extend(_live_rows(journal.get(run.id, ()), directory, shells))
                continue
            results, choice, reports = _snapshot(workspace, db, session, run.id)
            current = _present(session, run.id, results, choice)
            chosen = current['adopted']
            if current['publication'] in ('pending', 'review'):
                pending.append(run.id)
            elif chosen == 'live':
                entries.extend(_live_rows(journal.get(run.id, ()), directory, shells))
            elif chosen:
                selected = next(r for r in results if r['id'] == chosen)
                summary = measurement_index.read(db, reports[chosen], selected['revision'])
                if summary is None:
                    pending.append(run.id)
                    continue
                if summary['damaged_names']:
                    damaged.append(run.id)
                entries.extend(_recorded_rows(db, session, run.id, selected, summary['cars']))
    return dict(session_id=session, entries=entries, pending=pending, damaged_names=damaged)


def run_results(workspace, session, run, *, change=None, service=None):
    # A cold measurement may require the original media. Never hold the writer
    # transaction or publication lock during video decoding or measurement.
    with workspace.store.lock, workspace.catalogue.transaction() as db:
        results, choice, reports = _snapshot(workspace, db, session, run)
        current = _present(session, run, results, choice)
    if change is None:
        return current
    selected = _select(current, change)
    if selected['kind'] == 'recording':
        tracks, setup = selected['revision'].split('.')
        service.read(reports[selected['id']], setup, tracks)
    with workspace.store.lock, workspace.catalogue.transaction(write=True) as db:
        results, choice, checked = _snapshot(workspace, db, session, run)
        selected = _select(_present(session, run, results, choice), change)
        if checked.get(selected['id']) != reports.get(selected['id']):
            raise Conflict('Run results changed. Refresh before choosing a result.')
        if not selected['published']:
            raise CatalogueUnavailable('Timing summary pending. Try again.')
        if selected['kind'] == 'recording':
            checked[selected['id']].verify_tracks(tracks)
        updated = (selected['id'], _measurement(selected), choice[2] + 1 if choice else 1)
        db.execute('INSERT OR REPLACE INTO run_result_choices VALUES (?,?,?,?,?)', (session, run, *updated))
        return _present(session, run, results, updated)
