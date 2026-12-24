import type { SavedSummary } from "../../library/recording";
import type { Sample, Vehicle } from "../../types";
import type { recordingSession } from "./session";
import { lowerBound } from "../../replay/paths.ts";

export type Replay = ReturnType<typeof recordingSession>;
export type Car = {
  id: number;
  current: number | null;
  speed?: number;
  review?: boolean;
};
// Numbers are anonymous Session cars. Strings are user names or recording aliases.
type CarLabel = string | number;
type LapFields = {
  id: string;
  label: CarLabel;
  number: number;
  duration: number;
  car: number;
  estimated?: boolean;
};
export type RecordedView = Replay | SavedSummary;
type RecordedLap = LapFields & { replay: RecordedView; start: number; end: number; originalNumber: number };
export type Lap = RecordedLap | (LapFields & { path: string; stint: string });
export type Row = { id: number | string; label: CarLabel; laps: Lap[] };
export type AssignedCars = ReadonlyMap<number, Vehicle>;

// A stint can move between cars. Its lap key survives a name or number change.
export function currentLaps(rows: Row[], selected: Lap[]): Lap[] {
  return selected.map((lap) => {
    const original = rows.find((row) => row.id === lap.car)?.laps[lap.number - 1];
    if (original?.id === lap.id) return original;
    for (const row of rows) {
      const match = row.laps.find((item) => item.id === lap.id);
      if (match) return match;
    }
    return lap;
  });
}

export type Point = [
  time: number,
  speed: number | null,
  x: number,
  y: number,
  first: boolean,
];
export type Trace = {
  points: Point[];
  view?: string;
  width?: number;
  height?: number;
  area?: number[][];
  finish?: number[][];
};
export type Passage = {
  stint: string;
  number: number;
  duration: number;
  cursor: number;
};
export type Summary = {
  reason?: string | null;
  entries: { id: string; vehicle: number; name?: string }[];
  laps: Passage[];
  more: boolean;
};

// A track ID is local to one generation of one source, never a library vehicle.
export function recordedRows(replay: RecordedView, assigned?: AssignedCars): Row[] {
  const rows = new Map<Row["id"], { id: Row["id"]; label: CarLabel; laps: RecordedLap[] }>();
  for (const { id: car, name: alias, laps } of replay.cars) {
    const vehicle = assigned?.get(car);
    const id = vehicle?.id ?? car;
    const label = vehicle?.name || (vehicle?.number ?? alias);
    const row = rows.get(id) ?? { id, label, laps: [] as RecordedLap[] };
    rows.set(id, row);
    for (const lap of laps) row.laps.push({
      id: [replay.key, replay.revision, car, lap.n].join("/"),
      label: row.label,
      number: lap.n,
      originalNumber: lap.n,
      duration: lap.total,
      replay,
      start: lap.start,
      end: lap.end,
      car,
      estimated: lap.est,
    });
  }
  // Only a confirmed vehicle combines fragments. Raw lap IDs and trace lookups
  // stay with the original observation, including across an undo.
  for (const row of rows.values()) {
    if (typeof row.id !== "string") continue;
    const { laps } = row;
    laps.sort((a, b) => a.start - b.start);
    laps.forEach((lap, i) => { lap.number = i + 1; });
  }
  return [...rows.values()];
}

// Pass prior rows only for a delta from the same Run and unchanged roster.
export function timingRows(base: string, data: Summary, prior: Row[] = []): Row[] {
  const rows = new Map(prior.map((row) => [row.id, row]));
  const shared = new Set(prior);
  const stints = new Map<string, number>();
  for (const entry of data.entries) {
    const id = entry.vehicle;
    if (!rows.has(id))
      rows.set(id, { id, label: entry.name || id, laps: [] });
    stints.set(entry.id, id);
  }
  for (const lap of data.laps) {
    const vehicle = stints.get(lap.stint);
    if (vehicle == null) continue;
    let row = rows.get(vehicle)!;
    // Copy each affected car once, even when it has several stints.
    if (shared.has(row)) {
      row = { ...row, laps: row.laps.slice() };
      rows.set(vehicle, row);
    }
    const id = lap.stint + "/" + lap.number;
    row.laps.push({
      id,
      label: row.label,
      number: row.laps.length + 1,
      duration: lap.duration,
      stint: lap.stint,
      path: base + "/laps/" + id,
      car: vehicle,
    });
  }
  return [...rows.values()];
}

type Slice = Pick<Replay, "frames" | "width" | "height"> & {
  samples: Pick<Sample, "frame" | "x" | "y" | "speed">[];
};

export function recordedTrace({ replay, car, start, end }: RecordedLap, slice?: Slice): Trace {
  const view = slice ?? replay;
  if (!("frames" in view)) throw new Error("Missing lap data.");
  const rows = "samples" in view ? view.samples : view.cars.find((c) => c.id === car)?.samples.observed;
  if (!rows) return { points: [] };
  const first = Math.max(0, Math.ceil(start * replay.fps));
  const last = Math.min(view.frames - 1, Math.floor(end * replay.fps));
  const step = Math.max(1, Math.ceil((last - first) / 600));
  const points: Point[] = [];
  let previous = -2;
  for (let i = lowerBound(rows, first); i < rows.length; i++) {
    const { frame, speed, x, y } = rows[i];
    if (frame > last) break;
    const gap = frame !== previous + 1;
    previous = frame;
    if (!gap && (frame - first) % step && frame !== last) continue;
    points.push([frame / replay.fps - start, speed, x, y, gap]);
  }
  return {
    points,
    view: replay.key,
    width: view.width,
    height: view.height,
  };
}
