import type { recordingSession } from "./session";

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

// A recorded car index is local to this analysis, including its source clock.
export function recordedRows(replay: Replay): Row[] {
  return replay.cars.map(({ name, laps }, car) => ({
    id: car,
    name,
    laps: laps.map((lap) => ({
      id: car + "/" + lap.n,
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

// A timed lap keeps its stint key even when its vehicle assignment changes.
export function timingRows(base: string, data: Summary): Row[] {
  const rows = new Map<number, Row>();
  const stints = new Map<string, Row>();
  for (const entry of data.entries) {
    const id = entry.vehicle;
    const row = rows.get(id) ?? { id, name: entry.name || "Car " + id, laps: [] };
    rows.set(id, row);
    stints.set(entry.id, row);
  }
  for (const lap of data.laps) {
    const row = stints.get(lap.stint);
    if (!row) continue;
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
  const samples = replay.cars[car].samples;
  const first = Math.max(0, Math.ceil(start * replay.fps));
  const last = Math.min(samples.length - 1, Math.floor(end * replay.fps));
  const step = Math.max(1, Math.ceil((last - first) / 600));
  const points: Point[] = [];
  let gap = true;
  for (let i = first; i <= last; i++) {
    const sample = samples[i];
    if (!sample) {
      gap = true;
      continue;
    }
    if (!gap && (i - first) % step && i !== last) continue;
    points.push([i / replay.fps - start, sample.speed, sample.x, sample.y, gap]);
    gap = false;
  }
  return {
    points,
    view: replay.key,
    width: replay.width,
    height: replay.height,
  };
}
