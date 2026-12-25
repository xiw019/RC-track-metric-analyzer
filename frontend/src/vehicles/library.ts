import type { VehicleSummary } from "../analysis/metrics";
import type { Vehicle } from "../types";

/** A Stint of a Live capture or a track of a recording. */
export type Car = {
  id: string;
  run: string;
  /** A recorded track has a name. A Stint is known by its place in the Session. */
  name?: string | null;
  vehicle_id: string | null;
  revision: number;
  review: boolean;
  can_undo: boolean;
  on_track: boolean;
  track_count?: number;
  laps?: { number: number; duration: number }[];
};
export type Directory<C extends Car = Car, V extends Vehicle = Vehicle> = {
  session_id: string;
  source: string;
  version: string | null;
  can_clear: boolean;
  identities: V[];
  entries: C[];
};
export type Stint = Car & {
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
export type Library = Directory<Stint, Identity> & {
  vehicles: VehicleSummary[];
  pairs?: { same_car: number; co_visible: number } | null;
};
export type Change = {
  car: string;
  revision: number;
  vehicle: string | null;
  learn?: boolean;
  undo?: boolean;
};
export type Summary = { stints: number; cars: number };

const change = ({ id, revision }: Car, vehicle: string | null): Change => ({ car: id, revision, vehicle });

/** Move cars to a vehicle, to a "new" one, or to none. */
export function moves(cars: Car[], vehicle: string | null) {
  return cars
    .filter((car) => !car.on_track && car.vehicle_id !== vehicle)
    .map((car) => change(car, vehicle));
}

/** Keep the vehicle of each car and settle its review. Eligible photos join the training set. */
export function confirmations(cars: Car[]) {
  return cars.filter((car) => car.vehicle_id).map((car) => change(car, car.vehicle_id));
}

export function feedbackChanges(rows: Stint[], learn: boolean) {
  return rows
    .filter((row) => row.can_learn && !!row.confirmed !== learn)
    .map((row) => ({ ...change(row, row.vehicle_id), learn }));
}

// The server keeps the replaced decision with its review flag and training label.
export function undos(cars: Car[]) {
  return cars.map((car) => ({ ...change(car, null), undo: true }));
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

export function indexLibrary({ entries, identities, vehicles }: Pick<Library, "entries" | "identities" | "vehicles">) {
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
