import type { VehicleSummary } from "../analysis/metrics";
import type { Vehicle } from "../types";

export type Stint = {
  id: string;
  run: string;
  started: number;
  photo?: "saved" | "video" | "deleted";
  photo_source?: {
    at: number;
    segment: number;
    camera?: string;
    descriptor_version: string;
  };
  label_source?: "assignment" | "confirmation";
  training_descriptor?: string;
  in_training?: boolean;
  vehicle: number;
  vehicle_id: string;
  track_count: number;
  revision: number;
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
  vehicles: VehicleSummary[];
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
    revision: row.revision,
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
  const undo: { change: Change; photoOnly: boolean }[] = [];
  for (const row of after) {
    const old = previous.get(row.id);
    if (!old || !moved.has(row.id)) continue;
    const photoOnly =
      old.vehicle_id === row.vehicle_id && old.review === row.review;
    if (photoOnly && (row.photo === "deleted" || !!old.confirmed === !!row.confirmed)) continue;
    undo.push({
      change: { ...change(row, old.vehicle_id), undo: true },
      photoOnly,
    });
  }
  return undo;
}

// Removing a photo does not advance the assignment revision. A peer can
// delete it between writes without invalidating a genuine vehicle move.
export function remainingUndo(entries: Stint[], batch: ReturnType<typeof undoChanges>) {
  if (!batch.length) return batch;
  const current = new Map(entries.map((row) => [row.id, row]));
  if (batch.some(({ change }) => current.get(change.stint)?.revision !== change.revision)) return [];
  return batch.filter(({ change, photoOnly }) => !photoOnly || current.get(change.stint)?.photo === "saved");
}

export function interrupted(row: Pick<Stint, "reason">) {
  return ["interrupted", "disconnected", "gap", "track_lost"].includes(
    row.reason ?? "",
  );
}

type TimedEntry = Pick<Stint, "run" | "vehicle_id" | "reason" | "review">;
/** The Stints of each car that match the filters. The server supplies their joined lap values. */
export function compareStints<T extends TimedEntry>(entries: T[], run = "", reviewOnly = false) {
  const cars = new Map<string, { row: T; ordinal: number }[]>();
  entries.forEach((row, i) => {
    if (run && row.run !== run) return;
    if (reviewOnly && !row.review && !interrupted(row)) return;
    const rows = cars.get(row.vehicle_id) ?? [];
    rows.push({ row, ordinal: i + 1 });
    cars.set(row.vehicle_id, rows);
  });
  return Array.from(cars, ([id, stints]) => ({ id, stints }));
}

export function indexLibrary({ entries, identities, vehicles }: Library) {
  const byId = new Map(identities.map((car) => [car.id, car]));
  const values = new Map(vehicles.map((car) => [car.vehicle_id, car]));
  const groups = new Map(
    compareStints(entries).map(({ id, stints }) => {
      // Use the first saved crop in this shell, falling back to a video frame.
      let cover: Stint | undefined;
      for (const { row } of stints) {
        if (row.previous_shell) continue;
        if (row.photo === "saved") {
          cover = row;
          break;
        }
        if (row.photo === "video") cover ??= row;
      }
      return [id, { ...values.get(id)!, cover }] as const;
    }),
  );
  return { byId, groups };
}
