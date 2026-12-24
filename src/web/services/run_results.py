"""Select one timing result per outing without joining unrelated source clocks."""

import hashlib
import json

from . import measurement_index
from .activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from .practice_identity import history
from .recording_assignments import assigned_vehicles
from .vehicle_directory import VehicleDirectory
from .vehicle_shells import Shells


def _reports(workspace, db, links):
    reports = {}
    if links:
        studio = workspace.home.resolve() / 'studio'
        for link in links:
            report = workspace.store.bound_report(workspace.home, link, studio=studio)
            reports[report.video_id] = report
    return reports, measurement_index.lookup_many(db, reports.values())


def _candidates(run, inputs, reports, index):
    results = []
    if inputs.live:
        # A live journal grows by committed passages. Its identity survives each append.
        results.append(dict(id='live', kind='live', revision=run, published=True))
    for link in inputs.cameras:
        key = link.link.id
        report = reports[key]
        indexed = index.get(key)
        tracks = report.editor_version(indexed['analysis']) if indexed else report.tracks_version()
        if tracks == 'none':
            continue
        setup = report.setup_version()
        results.append(dict(id=key, kind='recording', revision=tracks + '.' + setup,
                            published=bool(indexed and indexed['setup'] == setup)))
    return results


def _snapshot(workspace, db, session, run):
    inputs = workspace.catalogue.result_inputs(db, session, run)[run]
    reports, index = _reports(workspace, db, inputs.cameras)
    return _candidates(run, inputs, reports, index), inputs, reports


def _measurement(result):
    if result['kind'] == 'live':
        return result['revision']
    tracks, setup = result['revision'].split('.')
    return tracks.partition(':')[0] + '.' + setup


def _adopted(results, choice):
    if choice:
        # Never switch to a different generation behind a driver's explicit choice.
        return next((r for r in results if (r['id'], _measurement(r)) == choice[:2]), None)
    if len(results) == 1 or (results and results[0]['kind'] == 'live'):
        return results[0]
    return None


def _present(session, run, results, choice):
    selected = _adopted(results, choice)
    # Filling a missing index should not invalidate the preview that prepared it.
    candidates = [(r['id'], r['revision']) for r in results]
    token = json.dumps([session, run, candidates, list(choice) if choice else None])
    version = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=6).digest(), 'big') + 1
    if selected:
        publication = 'ready' if selected['published'] else 'pending'
    else:
        publication = 'review' if choice or results else 'empty'
    return dict(session_id=session, run_id=run, version=version, results=results,
                adopted=selected and selected['id'], has_choice=choice is not None,
                publication=publication)


def _select(current, change):
    selected = next((r for r in current['results'] if r['id'] == change.adopted), None)
    if selected is None:
        raise NotFound('This result is not available for this Run.')
    if change.version != current['version']:
        raise Conflict('Run results changed. Refresh before choosing a result.')
    return selected


def _live_rows(db, workspace, session, runs):
    rows = history(db, session, runs)
    journal = {}
    if not rows:
        return journal
    directory = VehicleDirectory(db, workspace, session)
    shells = Shells(db, rows)
    for row in rows:
        identity = row['vehicle_id']
        journal.setdefault(row['run'], []).append(dict(
            id=row['id'], run=row['run'], vehicle=row['vehicle'], vehicle_id=identity,
            name=directory.name(identity), reason=row['reason'], review=row['review'],
            previous_shell=not shells.current(row['id'], identity), laps=row['laps']))
    return journal


def _recorded_rows(run, link, analysis, cars, assigned):
    rows = []
    for car in cars:
        # Unassigned observations cannot group across links or analysis generations.
        key = f"{link}/{analysis}/{car['track']}"
        vehicle = assigned.get(car['track'])
        rows.append(dict(id=key, run=run, link=link, vehicle_id=vehicle['id'] if vehicle else key,
                         vehicle=vehicle and vehicle['number'], review=not vehicle, reason=None,
                         name=vehicle['name'] if vehicle else car['name'], laps=car['laps']))
    return rows


def standings(workspace, session):
    """Read one clock per Run. Never fetch alternate cameras for an explicit or Live choice."""
    entries, pending, damaged = [], [], []
    with workspace.catalogue.transaction() as db:
        inputs = workspace.catalogue.result_inputs(db, session)
        links = []
        for item in inputs.values():
            if item.choice:
                item.cameras = [link for link in item.cameras if link.link.id == item.choice[0]]
            elif item.live:
                item.cameras = []
            links.extend(item.cameras)
        reports, index = _reports(workspace, db, links)
        selected = {}
        for run, item in inputs.items():
            results = _candidates(run, item, reports, index)
            result = _adopted(results, item.choice)
            if result and result['published']:
                selected[run] = result
            elif results or item.choice:
                pending.append(run)
        scopes = [(run, result['id'], index[result['id']]['analysis'])
                  for run, result in selected.items() if result['kind'] == 'recording']
        assignments = assigned_vehicles(db, session, scopes)
        live = [run for run, result in selected.items() if result['kind'] == 'live']
        journal = _live_rows(db, workspace, session, live)
        for run, result in selected.items():
            link = result['id']
            if link == 'live':
                entries.extend(journal.get(run, ()))
                continue
            summary = measurement_index.read(index[link], reports[link], *result['revision'].split('.'))
            if summary['damaged_names']:
                damaged.append(run)
            entries.extend(_recorded_rows(run, link, index[link]['analysis'], summary['cars'], assignments.get(link, {})))
    return dict(session_id=session, entries=entries, pending=pending, damaged_names=damaged)


def run_results(workspace, session, run, *, change=None, service=None):
    # A cold measurement may require the original media. Never hold the writer
    # transaction or publication lock during video decoding or measurement.
    with workspace.store.lock, workspace.catalogue.transaction() as db:
        results, inputs, reports = _snapshot(workspace, db, session, run)
        current = _present(session, run, results, inputs.choice)
    if change is None:
        return dict(current, sources=[link.camera() for link in inputs.cameras])
    selected = _select(current, change)
    if selected['kind'] == 'recording':
        tracks, setup = selected['revision'].split('.')
        service.read(reports[selected['id']], setup, tracks)
    with workspace.store.lock, workspace.catalogue.transaction(write=True) as db:
        results, inputs, checked = _snapshot(workspace, db, session, run)
        choice = inputs.choice
        selected = _select(_present(session, run, results, choice), change)
        if checked.get(selected['id']) != reports.get(selected['id']):
            raise Conflict('Run results changed. Refresh before choosing a result.')
        if not selected['published']:
            raise CatalogueUnavailable('Timing summary pending. Try again.')
        if selected['kind'] == 'recording':
            checked[selected['id']].verify_tracks(tracks)
        updated = (selected['id'], _measurement(selected), choice[2] + 1 if choice else 1)
        db.execute('INSERT OR REPLACE INTO run_result_choices VALUES (?,?,?,?,?)', (session, run, *updated))
    return dict(_present(session, run, results, updated), sources=[link.camera() for link in inputs.cameras])
