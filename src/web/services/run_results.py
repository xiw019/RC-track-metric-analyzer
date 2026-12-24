"""Select one timing result per outing without joining unrelated source clocks."""

import hashlib
import json

from .activity_catalogue import Conflict, NotFound, has_table


def _snapshot(workspace, db, session, run):
    live, links = workspace.catalogue.result_sources(db, session, run)
    results = []
    if live:
        # A live journal grows by committed passages. Its identity survives each append.
        results.append(dict(id='live', kind='live', revision=run))
    reports = {}
    for link in links:
        report = workspace.store.bound_report(workspace.home, link)
        tracks = report.tracks_version()
        if tracks == 'none':
            continue
        reports[link.link.id] = report
        results.append(dict(id=link.link.id, kind='recording', name=link.view.name,
                            revision=tracks + '.' + report.setup_version()))

    choice = None
    if has_table(db, 'run_result_choices'):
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
    # Include every candidate and the edit counter so even A -> B -> A invalidates old forms.
    token = json.dumps([session, run, results, list(choice) if choice else None])
    version = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=6).digest(), 'big') + 1
    return dict(session_id=session, run_id=run, version=version, results=results, adopted=adopted,
                needs_review=adopted is None and bool(choice or results))


def _select(current, change):
    selected = next((r for r in current['results'] if r['id'] == change.adopted), None)
    if selected is None:
        raise NotFound('This result is not available for this Run.')
    if change.version != current['version']:
        raise Conflict('Run results changed. Refresh before choosing a result.')
    return selected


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
        updated = (selected['id'], _measurement(selected), choice[2] + 1 if choice else 1)
        db.execute('INSERT OR REPLACE INTO run_result_choices VALUES (?,?,?,?,?)', (session, run, *updated))
        return _present(session, run, results, updated)
