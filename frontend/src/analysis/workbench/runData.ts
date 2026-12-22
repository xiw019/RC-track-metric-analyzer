import { useState, useEffect, useMemo } from "react";
import { api } from "../../api";
import type { recordingSession } from "./session";

export type Replay = ReturnType<typeof recordingSession>;
export type Car = {
  id: number;
  current: number | null;
  speed?: number;
  review?: boolean;
  reverse?: boolean;
};
export type Lap = {
  id: string;
  label: string;
  duration: number;
  path: string;
  start?: number;
  end?: number;
  car: number;
  estimated?: boolean;
};
export type Row = {
  id: number;
  name: string;
  laps: Lap[];
  review?: boolean;
  interrupted?: boolean;
};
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
type Passage = {
  stint: string;
  number: number;
  duration: number;
  cursor: number;
};
type Summary = {
  reason?: string | null;
  entries: {
    id: string;
    vehicle: number;
    review?: boolean;
    reason?: string | null;
  }[];
  laps: Passage[];
  more: boolean;
};

function recordedRows(data: Replay): Row[] {
  return data.cars.map(({ name, laps }, i) => ({
    id: i,
    name,
    laps: laps.map((l) => ({
      id: i + "/" + l.n,
      label: name + " · " + l.n,
      duration: l.total,
      path: "",
      start: l.start,
      end: l.end,
      car: i,
      estimated: l.est,
    })),
  }));
}

function timingRows(base: string, data: Summary) {
  const rows = new Map<number, Row>();
  const stints = new Map<string, Row>();
  for (const entry of data.entries) {
    const id = entry.vehicle;
    const row: Row = rows.get(id) ?? { id, name: "Car " + id, laps: [] };
    if (entry.review) row.review = true;
    if (
      ["interrupted", "track_lost", "gap", "disconnected"].includes(
        entry.reason ?? "",
      )
    )
      row.interrupted = true;
    rows.set(id, row);
    stints.set(entry.id, row);
  }
  for (const lap of data.laps) {
    const row = stints.get(lap.stint);
    if (!row) continue;
    const id = lap.stint + "/" + lap.number;
    row.laps.push({
      id,
      label: row.name + " · " + (row.laps.length + 1),
      duration: lap.duration,
      path: base + "/laps/" + id,
      car: row.id,
    });
  }
  return [...rows.values()];
}

export function useRows(base: string, active: boolean, replay?: Replay) {
  const [rows, setRows] = useState<Row[]>([]);
  const [interrupted, setInterrupted] = useState(false);
  const [error, setError] = useState(false);
  const saved = useMemo(
    () => (replay ? recordedRows(replay) : undefined),
    [replay],
  );
  useEffect(() => {
    if (replay) return;
    const c = new AbortController();
    let timer: number | undefined;
    const laps: Passage[] = [];
    let cursor = 0;
    let previous = "";
    async function read() {
      let delay = 1100;
      try {
        const next = await api<Summary>(base + "?after=" + cursor, {
          signal: c.signal,
        });
        if (c.signal.aborted) return;
        setError(false);
        setInterrupted(next.reason === "interrupted");
        const signature = JSON.stringify(next.entries);
        if (next.laps.length || signature !== previous) {
          laps.push(...next.laps);
          cursor = laps.at(-1)?.cursor ?? 0;
          setRows(timingRows(base, { ...next, laps }));
          previous = signature;
        }
        if (next.more) delay = 0;
        else if (!active) return;
      } catch {
        if (c.signal.aborted) return;
        setError(true);
        delay = 3000;
      }
      timer = window.setTimeout(read, delay);
    }
    void read();
    return () => {
      c.abort();
      window.clearTimeout(timer);
    };
  }, [active, base, replay]);
  return { rows: saved ?? rows, error, interrupted: !replay && interrupted };
}

export async function loadTrace(
  lap: Lap,
  signal: AbortSignal,
  replay?: Replay,
): Promise<Trace> {
  if (!replay) return api<Trace>(lap.path, { signal });
  const samples = replay.cars[lap.car].samples;
  const start = lap.start ?? 0;
  const first = Math.max(0, Math.ceil(start * replay.fps));
  const last = Math.min(
    samples.length - 1,
    Math.floor((lap.end ?? 0) * replay.fps),
  );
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
    points.push([i / replay.fps - start, sample[4], sample[0], sample[1], gap]);
    gap = false;
  }
  return {
    points,
    view: replay.key,
    width: replay.width,
    height: replay.height,
  };
}
