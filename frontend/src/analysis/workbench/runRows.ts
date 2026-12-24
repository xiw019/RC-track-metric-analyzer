import type { recordingSession } from "./session";
import { lowerBound } from "../../replay/paths.ts";

export type Replay = ReturnType<typeof recordingSession>;
export type Car = {
  id: number;
  current: number | null;
  speed?: number;
  review?: boolean;
};
type LapFields = {
  id: string;
  name: string;
  number: number;
  duration: number;
  car: number;
  estimated?: boolean;
};
type RecordedLap = LapFields & { replay: Replay; start: number; end: number };
export type Lap = RecordedLap | (LapFields & { path: string });
export type Row = { id: number; name: string; laps: Lap[] };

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
  entries: { id: string; vehicle: number; name?: string }[];
  laps: Passage[];
  more: boolean;
};

// A track ID is local to one generation of one source, never a library vehicle.
export function recordedRows(replay: Replay): Row[] {
  return replay.cars.map(({ id: car, name, laps }) => ({
    id: car,
    name,
    laps: laps.map((lap) => ({
      id: [replay.key, replay.revision, car, lap.n].join("/"),
      name,
      number: lap.n,
      duration: lap.total,
      replay,
      start: lap.start,
      end: lap.end,
      car,
      estimated: lap.est,
    })),
  }));
}

// Pass prior rows only for a delta from the same Run and unchanged roster.
export function timingRows(base: string, data: Summary, prior: Row[] = []): Row[] {
  const rows = new Map(prior.map((row) => [row.id, row]));
  const shared = new Set(prior);
  const stints = new Map<string, number>();
  for (const entry of data.entries) {
    const id = entry.vehicle;
    if (!rows.has(id))
      rows.set(id, { id, name: entry.name || "Car " + id, laps: [] });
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
      name: row.name,
      number: row.laps.length + 1,
      duration: lap.duration,
      path: base + "/laps/" + id,
      car: row.id,
    });
  }
  return [...rows.values()];
}

export function recordedTrace({ replay, car, start, end }: RecordedLap): Trace {
  const vehicle = replay.cars.find((candidate) => candidate.id === car);
  if (!vehicle) return { points: [] };
  const rows = vehicle.samples.observed;
  const first = Math.max(0, Math.ceil(start * replay.fps));
  const last = Math.min(replay.frames - 1, Math.floor(end * replay.fps));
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
    width: replay.width,
    height: replay.height,
  };
}
