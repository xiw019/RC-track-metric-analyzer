import type { Vehicle } from "../types";
import { lapStats } from "../lapStats.ts";

export type Stint = {
  id: string;
  run: string;
  started: number;
  has_photo?: boolean;
  photo_source?: {
    at: number;
    track: string;
    camera?: string;
    descriptor_version: string;
  };
  label_source?: "assignment" | "confirmation";
  training_descriptor?: string;
  photo_deleted?: boolean;
  in_training?: boolean;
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
export type Identity = Vehicle & {
  shell_revision?: number;
  cross_session: boolean;
  examples?: number;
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

// A write and its directory read can straddle another window's edit.
// Each assignment appends exactly one correction, even on undo.
export function matchesRevisions(entries: Stint[], expected: [string, number][]) {
  if (!expected.length) return true;
  const pending = new Map(expected);
  for (const row of entries)
    if (pending.get(row.id) === row.corrections.length) pending.delete(row.id);
  return pending.size === 0;
}

// Undo uses the revision after the write. The server owns the review and label snapshots.
export function undoChanges(
  before: Stint[],
  after: Stint[],
  changes: Change[],
) {
  const previous = new Map(before.map((row) => [row.id, row]));
  const moved = new Set(changes.map((c) => c.stint));
  const undo: { change: Change; photoOnly: boolean }[] = [];
  for (const row of after) {
    const old = previous.get(row.id);
    if (!old || !moved.has(row.id)) continue;
    const photoOnly =
      old.vehicle_id === row.vehicle_id && old.review === row.review;
    if (photoOnly && !!old.confirmed === !!row.confirmed) continue;
    undo.push({
      change: { ...change(row, old.vehicle_id), undo: true },
      photoOnly,
    });
  }
  return undo;
}

export function interrupted(row: Pick<Stint, "reason">) {
  return ["interrupted", "disconnected", "gap", "track_lost"].includes(
    row.reason ?? "",
  );
}

type TimedEntry = Pick<Stint, "run" | "vehicle_id" | "reason" | "review" | "laps">;
export function compareStints<T extends TimedEntry>(entries: T[], run = "", reviewOnly = false) {
  const cars = new Map<string, { row: T; ordinal: number }[]>();
  entries.forEach((row, i) => {
    if (run && row.run !== run) return;
    if (reviewOnly && !row.review && !interrupted(row)) return;
    const rows = cars.get(row.vehicle_id) ?? [];
    rows.push({ row, ordinal: i + 1 });
    cars.set(row.vehicle_id, rows);
  });
  return Array.from(cars, ([id, stints]) => ({
    id,
    stints,
    ...lapStats(stints.map(({ row }) => row)),
  }));
}

export function indexLibrary({ entries, identities }: Library) {
  const byId = new Map(identities.map((car) => [car.id, car]));
  const groups = new Map(
    compareStints(entries).map(({ id, stints, laps, best }) => {
      // Prefer a saved crop over a legacy video preview, within the current shell.
      const eligible = stints.filter(
        ({ row }) => !row.previous_shell && !row.photo_deleted,
      );
      const cover = eligible.find(({ row }) => row.has_photo) ?? eligible[0];
      const stats = cover
        ? { laps, best, photo: cover.row.id }
        : { laps, best };
      return [id, stats] as const;
    }),
  );
  return { byId, groups };
}
