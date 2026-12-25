"""Select one timing result per outing without joining unrelated source clocks."""

import hashlib
from itertools import groupby
import json

from ...analysis.metrics import vehicle_summaries
from .activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from .practice_identity import history
from .recording_assignments import assigned_vehicles
from .recording_store import Analysis, SetupChanged, TracksChanged, read_setup
from .result_service import saved_cars
from .vehicle_directory import VehicleDirectory
from .vehicle_shells import Shells


def _published(db, links):
    """The current analysis and setup revision of each tracked link, in the caller's snapshot."""
    rows = db.execute("""SELECT a.source, COALESCE(s.revision, 0), a.id, a.fps, a.laps_setup, a.edits, a.length, a.finish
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


def _car(key, run, *, link, vehicle_id, vehicle, name, review, reason, on_track, previous_shell, summary, laps):
    """The one row of a car in a Run, for a Stint and for a recorded track.

    summary is the stored metrics.car_summary. A lap starts at start and ends at end,
    in seconds on the clock of its input. at repeats end for the current Live pages.
    """
    return dict(id=key, run=run, link=link, vehicle_id=vehicle_id, vehicle=vehicle, name=name,
                review=review, reason=reason, on_track=on_track, previous_shell=previous_shell,
                summary=summary,
                laps=[dict(id=f"{key}/{lap['number']}", car=key, number=lap['number'], duration=lap['duration'],
                           start=lap['start'], end=lap['end'], at=lap['end'], estimated=lap['estimated'],
                           missed=lap['missed'], sectors=lap['sectors']) for lap in laps])


def _live_cars(db, workspace, session, runs):
    rows = history(db, session, runs)
    journal = {}
    if not rows:
        return journal
    directory = VehicleDirectory(db, workspace, session)
    shells = Shells(db, rows)
    for row in rows:
        identity = row['vehicle_id']
        # The Live clock never times across a gap, so a passage is never estimated.
        laps = [dict(number=lap['number'], duration=lap['duration'], start=lap['at'] - lap['duration'],
                     end=lap['at'], estimated=False, missed=None, sectors=None) for lap in row['laps']]
        journal.setdefault(row['run'], []).append(_car(
            row['id'], row['run'], link=None, vehicle_id=identity, vehicle=row['vehicle'],
            name=directory.name(identity), review=row['review'], reason=row['reason'],
            on_track=row['reason'] is None, previous_shell=not shells.current(row['id'], identity),
            summary=row['summary'], laps=laps))
    return journal


def _recorded_cars(run, link, analysis, cars, assigned):
    rows = []
    for car in cars:
        # Unassigned observations cannot group across links or analysis generations.
        key = f"{link}/{analysis}/{car['track']}"
        vehicle = assigned.get(car['track'])
        rows.append(_car(key, run, link=link, vehicle_id=vehicle['id'] if vehicle else key,
                         vehicle=vehicle and vehicle['number'], name=vehicle['name'] if vehicle else car['name'],
                         review=not vehicle, reason=None, on_track=None, previous_shell=False,
                         summary=car['summary'], laps=car['laps']))
    return rows


def standings(workspace, session):
    """Read one clock per Run. Never fetch alternate cameras for an explicit or Live choice.

    vehicles joins every Run. run_vehicles holds the same records for each Run on its own.
    """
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
        journal = _live_cars(db, workspace, session, live)
        cars = saved_cars(db, [analysis for _, _, analysis in scopes])
        for run, result in selected.items():
            link = result['id']
            if link == 'live':
                entries.extend(journal.get(run, ()))
                continue
            analysis = index[link][0].id
            for car in cars[analysis]:
                # The standings list only laps with a time, as a Live Run does.
                car['laps'] = [lap for lap in car['laps'] if lap['duration'] is not None]
            entries.extend(_recorded_cars(run, link, analysis, cars[analysis], assignments.get(link, {})))
    by_run = {run: vehicle_summaries(list(rows)) for run, rows in groupby(entries, key=lambda row: row['run'])}
    return dict(session_id=session, entries=entries, vehicles=vehicle_summaries(entries), run_vehicles=by_run,
                pending=pending)


def _live_state(db, run):
    """Whether a Live Run is still being written, and the geometry of its latest Stint."""
    open_run = db.execute('SELECT reason IS NULL FROM practice_runs WHERE id=?', (run,)).fetchone()[0]
    row = db.execute("""SELECT g.projection FROM live_geometry g JOIN stints s ON s.id=g.stint
        WHERE s.run=? ORDER BY s.rowid DESC LIMIT 1""", (run,)).fetchone()
    geometry = json.loads(row[0]) if row else {}
    mapped = 'matrix' in geometry
    return dict(open=bool(open_run), calibrated=mapped, track_detected=mapped and bool(geometry.get('area')),
                finish=dict(placed=len(geometry.get('finish') or ()) == 2, default=bool(geometry.get('default'))),
                lap_length=None)


def _recorded_state(db, link, analysis):
    setup = read_setup(db, link)
    cal, line = setup.calibration, setup.line
    # The laps were measured at this setup revision, so a stored line means the setup has none.
    chosen = analysis.finish is not None
    return dict(open=False, calibrated=cal is not None,
                track_detected=bool(cal and cal.drive_mask and cal.drive_mask.outer),
                finish=dict(placed=chosen or bool(line and line.finish), default=chosen),
                lap_length=analysis.length)


def _read_metrics(workspace, db, session, run, source, pins=(None, None)):
    results, inputs = _snapshot(workspace, db, session, run)
    if source is None:
        result = _adopted(results, inputs.choice)
        if result is None:
            if results:
                raise Conflict('Choose a result for this Run.')
            raise NotFound('This Run has no timing result.')
    else:
        result = next((r for r in results if r['id'] == source), None)
        if result is None:
            raise NotFound('This result is not available for this Run.')
    if result['kind'] == 'live':
        return dict(_live_state(db, run), source='live',
                    cars=_live_cars(db, workspace, session, [run]).get(run, [])), result
    for pinned, current, changed in zip(pins, result['revision'].split('.'), (TracksChanged, SetupChanged)):
        if pinned is not None and pinned != current:
            raise changed()
    link = next(item for item in inputs.cameras if item.link.id == result['id'])
    if not result['published']:
        return link, result
    analysis = _published(db, [link])[link.link.id][0]
    scope = (run, link.link.id, analysis.id)
    assigned = assigned_vehicles(db, session, [scope]).get(link.link.id, {})
    cars = saved_cars(db, [analysis.id])[analysis.id]
    return dict(_recorded_state(db, link.link.id, analysis), source=link.link.id,
                cars=_recorded_cars(run, link.link.id, analysis.id, cars, assigned)), result


def run_metrics(workspace, session, run, *, source=None, pins=(None, None), service):
    """The stored metrics of one Run, in one shape for a recording and a Live capture.

    Read the adopted result, or the named one. Nothing is measured here unless a
    calibrated recording still waits for the geometry that only its report read prepares.
    pins are the track and setup versions that a caller already displays. The second
    value is the revision that was read, which the lap traces of a recording must match.
    """
    with workspace.catalogue.transaction() as db:
        state, result = _read_metrics(workspace, db, session, run, source, pins)
    if not result['published']:
        # Pending laps need the report geometry. Measure outside the read transaction.
        tracks, setup = result['revision'].split('.')
        service.read(workspace.store.bound_report(workspace.home, state), setup, tracks)
        with workspace.catalogue.transaction() as db:
            state, result = _read_metrics(workspace, db, session, run, source, (tracks, setup))
        if not result['published']:
            raise CatalogueUnavailable('Timing summary pending. Try again.')
    cars = state.pop('cars')
    return result['revision'], dict(session_id=session, run_id=run, **state,
                cars=[dict(id=car['id'], label=car['name'], review=car['review'], on_track=car['on_track'],
                           vehicle_id=car['vehicle_id'], vehicle=car['vehicle'], **car['summary']) for car in cars],
                vehicles=vehicle_summaries(cars),
                laps=[dict(id=lap['id'], car=lap['car'], number=lap['number'], duration=lap['duration'],
                           start=lap['start'], estimated=lap['estimated'], missed=lap['missed'],
                           sectors=lap['sectors']) for car in cars for lap in car['laps']])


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
