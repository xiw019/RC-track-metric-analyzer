"""Select one timing result per outing without joining unrelated source clocks."""

import hashlib
import json

from .activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from .practice_identity import history
from .recording_assignments import assigned_vehicles
from .recording_store import Analysis
from .result_service import saved_cars
from .vehicle_directory import VehicleDirectory
from .vehicle_shells import Shells


def _published(db, links):
    """The current analysis and setup revision of each tracked link, in the caller's snapshot."""
    rows = db.execute("""SELECT a.source, COALESCE(s.revision, 0), a.id, a.fps, a.laps_setup, a.edits
        FROM analysis a LEFT JOIN setup s ON s.source=a.source
        WHERE a.source IN (SELECT value FROM json_each(?))""", (json.dumps([link.link.id for link in links]),))
    return {source: (Analysis(*row), setup) for source, setup, *row in rows}


def _candidates(run, inputs, index):
    results = []
    if inputs.live:
        # A live journal grows by committed passages. Its identity survives each append.
        results.append(dict(id='live', kind='live', revision=run, published=True))
    for link in inputs.cameras:
        key = link.link.id
        if key in index:
            analysis, setup = index[key]
            results.append(dict(id=key, kind='recording', revision=f'{analysis.version}.{setup}',
                                published=analysis.laps_setup == setup))
    return results


def _snapshot(workspace, db, session, run):
    inputs = workspace.catalogue.result_inputs(db, session, run)[run]
    return _candidates(run, inputs, _published(db, inputs.cameras)), inputs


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
    # Publishing pending laps must not invalidate the preview that prepared them.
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
    entries, pending = [], []
    with workspace.catalogue.transaction() as db:
        inputs = workspace.catalogue.result_inputs(db, session)
        links = []
        for item in inputs.values():
            if item.choice:
                item.cameras = [link for link in item.cameras if link.link.id == item.choice[0]]
            elif item.live:
                item.cameras = []
            links.extend(item.cameras)
        index = _published(db, links)
        selected = {}
        for run, item in inputs.items():
            results = _candidates(run, item, index)
            result = _adopted(results, item.choice)
            if result and result['published']:
                selected[run] = result
            elif results or item.choice:
                pending.append(run)
        scopes = [(run, result['id'], index[result['id']][0].id)
                  for run, result in selected.items() if result['kind'] == 'recording']
        assignments = assigned_vehicles(db, session, scopes)
        live = [run for run, result in selected.items() if result['kind'] == 'live']
        journal = _live_rows(db, workspace, session, live)
        cars = saved_cars(db, [analysis for _, _, analysis in scopes])
        for run, result in selected.items():
            link = result['id']
            if link == 'live':
                entries.extend(journal.get(run, ()))
                continue
            analysis = index[link][0].id
            entries.extend(_recorded_rows(run, link, analysis, cars[analysis], assignments.get(link, {})))
    return dict(session_id=session, entries=entries, pending=pending, damaged_names=[])


def run_results(workspace, session, run, *, change=None, service=None):
    with workspace.catalogue.transaction() as db:
        results, inputs = _snapshot(workspace, db, session, run)
        current = _present(session, run, results, inputs.choice)
    if change is None:
        return dict(current, sources=[link.camera() for link in inputs.cameras])
    selected = _select(current, change)
    if selected['kind'] == 'recording' and not selected['published']:
        # Pending laps need the report geometry, which may decode the original
        # media. Never hold the writer transaction during that measurement.
        link = next(link for link in inputs.cameras if link.link.id == selected['id'])
        tracks, setup = selected['revision'].split('.')
        service.read(workspace.store.bound_report(workspace.home, link), setup, tracks)
    with workspace.catalogue.transaction(write=True) as db:
        # The version covers every candidate generation, so a rebound, rerun or
        # edited source is a conflict here.
        results, inputs = _snapshot(workspace, db, session, run)
        choice = inputs.choice
        selected = _select(_present(session, run, results, choice), change)
        if not selected['published']:
            raise CatalogueUnavailable('Timing summary pending. Try again.')
        updated = (selected['id'], _measurement(selected), choice[2] + 1 if choice else 1)
        db.execute('INSERT OR REPLACE INTO run_result_choices VALUES (?,?,?,?,?)', (session, run, *updated))
    return dict(_present(session, run, results, updated), sources=[link.camera() for link in inputs.cameras])
