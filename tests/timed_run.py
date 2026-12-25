"""Timed Runs written straight into the journal.

A capture reserves exactly one Run. These fixtures also need several open Runs in one Session.
"""

import secrets

from src.domain.activity import Run


def admit(store, run, at, *vehicle, **admission):
    """Admit a car into the given Run, or into a new one, and return (run, stint, vehicle)."""
    if run is None:
        with store.catalogue.transaction(write=True) as db:
            store.run = Run(secrets.token_hex(12), store.catalogue.session(db, store.session).next_run_name())
            store.catalogue.append_run(db, store.session, store.run)
            db.execute("INSERT INTO practice_runs(id,session,started,marks) VALUES(?,?,?,'{}')",
                       (store.run.id, store.session, at))
    elif not store.run or store.run.id != run:
        store.run = Run(run, 'Run')
    return (run or store.run.id, *store.admit(at, *vehicle, **admission))


def finish(store, run, reason, **measurements):
    """Commit the last measurements and close the Run with its open Stints."""
    store.run = Run(run, 'Run')
    store.flush(reason=reason, **measurements)
    store.end_run(reason)
