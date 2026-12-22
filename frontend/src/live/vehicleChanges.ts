export type Stint = {
  id: string;
  run: string;
  vehicle: number;
  vehicle_id: string;
  tracks: { id: string; method: string }[];
  corrections: { previous: number; vehicle: number }[];
  review: boolean;
  previous_shell?: boolean;
  can_learn?: boolean;
  confirmed?: boolean;
  suggestion?: string;
  reason: string | null;
  laps: { number: number; duration: number }[];
};
export type Identity = {
  shell_revision?: number;
  cross_session: boolean;
  examples?: number;
  id: string;
  name: string;
  number: number | null;
};
export type Library = {
  entries: Stint[];
  identities: Identity[];
  pairs?: { same_car: number; co_visible: number } | null;
};
export type Change = {
  stint: string;
  previous: number;
  revision: number;
  learn?: boolean;
  undo?: boolean;
  target: string | null;
};
export type Summary = { stints: number; cars: number };

function change(row: Stint, target: string | null): Change {
  return {
    stint: row.id,
    previous: row.vehicle,
    revision: row.corrections.length,
    target,
  };
}

export function assignments(
  rows: Stint[],
  target: string | null,
  confirm = false,
) {
  return rows
    .filter((row) => row.reason && (confirm || row.vehicle_id !== target))
    .map((row) => change(row, target));
}

export function feedbackChanges(rows: Stint[], learn: boolean) {
  return rows
    .filter((row) => row.can_learn && !!row.confirmed !== learn)
    .map((row) => ({ ...change(row, row.vehicle_id), learn }));
}

// Undo uses the revision after the write. The server owns the review and label snapshots.
export function undoChanges(
  before: Stint[],
  after: Stint[],
  changes: Change[],
) {
  const previous = new Map(before.map((row) => [row.id, row]));
  const moved = new Set(changes.map((c) => c.stint));
  const undo: Change[] = [];
  for (const row of after) {
    const old = previous.get(row.id);
    if (!old || !moved.has(row.id)) continue;
    if (
      old.vehicle_id === row.vehicle_id &&
      old.review === row.review &&
      !!old.confirmed === !!row.confirmed
    )
      continue;
    undo.push({ ...change(row, old.vehicle_id), undo: true });
  }
  return undo;
}

export function indexLibrary({ entries, identities }: Library) {
  const byId = new Map(identities.map((car) => [car.id, car]));
  const groups = new Map<
    string,
    { photo?: string; laps: number; best: number }
  >();
  entries.forEach((row) => {
    const stats = groups.get(row.vehicle_id) ?? { laps: 0, best: Infinity };
    if (!row.previous_shell) stats.photo ??= row.id;
    stats.laps += row.laps.length;
    for (const lap of row.laps) stats.best = Math.min(stats.best, lap.duration);
    groups.set(row.vehicle_id, stats);
  });
  return { byId, groups };
}
