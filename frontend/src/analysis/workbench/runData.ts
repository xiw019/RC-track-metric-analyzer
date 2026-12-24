import { useState, useEffect, useMemo } from "react";
import { fetchLap, type SavedSummary } from "../../library/recording.ts";
import { api } from "../../api";
import { runPath } from "../../activity/model.ts";
import type { Library } from "../../live/vehicleChanges";
import {
  recordedRows,
  recordedTrace,
  timingRows,
  type AssignedCars,
  type Lap,
  type Passage,
  type Replay,
  type Row,
  type Summary,
  type Trace,
} from "./runRows.ts";

export type { Car, Lap, Point, Replay, Row, Trace } from "./runRows.ts";

export type RunSource =
  | { kind: "timing"; sessionId: string; runId: string }
  | { kind: "report"; linkId: string; replay?: SavedSummary }
  | { kind: "recording"; replay: Replay };

export function useRows(source: RunSource, active: boolean, assigned?: AssignedCars) {
  const base =
    source.kind === "timing" ? runPath(source.sessionId, source.runId) : undefined;
  const replay = source.kind === "timing" ? undefined : source.replay;
  const [rows, setRows] = useState<Row[]>();
  const [passages, setPassages] = useState<Passage[]>();
  const [error, setError] = useState(false);
  const saved = useMemo(
    () => (replay ? recordedRows(replay, assigned) : undefined),
    [replay, assigned],
  );
  useEffect(() => {
    if (!base) return;
    const c = new AbortController();
    let timer: number | undefined;
    const laps: Passage[] = [];
    let previous = "";
    const read = async () => {
      let delay = 1100;
      try {
        const cursor = laps.at(-1)?.cursor ?? 0;
        const next = await api<Summary>(base + "?after=" + cursor, {
          signal: c.signal,
        });
        if (c.signal.aborted) return;
        setError(false);
        laps.push(...next.laps);
        if (next.more) {
          // Show the first page on open. Keep a complete live view during a stop refresh.
          if (!cursor)
            setRows((current) => (current?.length ? current : timingRows(base, next)));
          previous = "";
          delay = 0;
        } else {
          const signature = JSON.stringify(next.entries);
          if (signature !== previous) {
            setRows(timingRows(base, { ...next, laps }));
            previous = signature;
          } else if (next.laps.length) {
            setRows((current) => timingRows(base, next, current));
          }
          // Another window can still be timing this Run. Follow it until the final page.
          if (!active && next.reason !== null) {
            setPassages(next.reason ? laps : undefined);
            return;
          }
        }
      } catch {
        if (c.signal.aborted) return;
        previous = "";
        setError(true);
        delay = 3000;
      }
      timer = window.setTimeout(read, delay);
    };
    void read();
    return () => {
      c.abort();
      window.clearTimeout(timer);
    };
  }, [active, base]);
  // An identity edit replaces the roster, never the journal or its ordering.
  function regroup({ entries, identities }: Library) {
    if (source.kind !== "timing" || !base || !passages) return;
    const names = new Map(identities.map((car) => [car.id, car.name]));
    const roster = entries.filter((e) => e.run === source.runId)
      .map(({ id, vehicle, vehicle_id }) => ({ id, vehicle, name: names.get(vehicle_id) }));
    if (roster.length) setRows(timingRows(base, { entries: roster, laps: passages, more: false }));
  }
  return { rows: saved ?? rows ?? [], error, ready: !error && !!(saved ?? rows),
    regroup: !active && passages ? regroup : undefined };
}

async function loadTrace(lap: Lap, signal: AbortSignal): Promise<Trace> {
  if ("path" in lap) return api<Trace>(lap.path, { signal });
  const slice = "setup" in lap.replay
    ? await fetchLap(lap.replay, lap.car, lap.originalNumber, signal)
    : undefined;
  return recordedTrace(lap, slice);
}

type Read = { controller: AbortController; trace: Promise<Trace> };

// A comparison owns at most six reads. A removed lap releases its trace even
// when other laps are still loading, and a retry replaces only failed reads.
function traceSelection() {
  const reads = new Map<Lap, Read>();
  function read(lap: Lap) {
    const saved = reads.get(lap);
    if (saved) return saved.trace;
    const controller = new AbortController();
    const trace = loadTrace(lap, controller.signal).catch((error) => {
      if (!controller.signal.aborted) reads.delete(lap);
      throw error;
    });
    reads.set(lap, { controller, trace });
    return trace;
  }
  function retain(laps: Lap[]) {
    for (const [lap, request] of reads) {
      if (laps.includes(lap)) continue;
      request.controller.abort();
      reads.delete(lap);
    }
  }
  return { read, retain };
}

export function useTraces(laps: Lap[]) {
  const [selection] = useState(traceSelection);
  const [attempt, retry] = useState(0);
  const [result, setResult] = useState<{ laps: Lap[]; data?: Trace[]; error?: Error }>();
  useEffect(() => () => selection.retain([]), [selection]);
  useEffect(() => {
    let current = true;
    selection.retain(laps);
    Promise.all(laps.map(selection.read)).then(
      (data) => { if (current) setResult({ laps, data }); },
      (error) => { if (current) setResult({ laps, error }); },
    );
    return () => { current = false; };
  }, [laps, selection, attempt]);

  function reload() {
    setResult(undefined);
    retry((n) => n + 1);
  }
  const match = result?.laps === laps;
  return { data: match ? result.data : undefined, error: match ? result.error : undefined, reload };
}
