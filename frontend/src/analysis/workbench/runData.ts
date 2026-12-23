import { useState, useEffect, useMemo } from "react";
import { api } from "../../api";
import { runPath } from "../../activity/model.ts";
import {
  recordedRows,
  recordedTrace,
  timingRows,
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
  | { kind: "recording"; replay: Replay };

export function useRows(source: RunSource, active: boolean) {
  const base =
    source.kind === "timing" ? runPath(source.sessionId, source.runId) : undefined;
  const replay = source.kind === "recording" ? source.replay : undefined;
  const [rows, setRows] = useState<Row[]>([]);
  const [error, setError] = useState(false);
  const saved = useMemo(
    () => (replay ? recordedRows(replay) : undefined),
    [replay],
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
            setRows((current) => (current.length ? current : timingRows(base, next)));
          previous = "";
          delay = 0;
        } else {
          const signature = JSON.stringify(next.entries);
          if (next.laps.length || signature !== previous) {
            setRows(timingRows(base, { ...next, laps }));
            previous = signature;
          }
          if (!active) return;
        }
      } catch {
        if (c.signal.aborted) return;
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
  return { rows: saved ?? rows, error };
}

export async function loadTrace(lap: Lap, signal: AbortSignal): Promise<Trace> {
  return "path" in lap ? api<Trace>(lap.path, { signal }) : recordedTrace(lap);
}
