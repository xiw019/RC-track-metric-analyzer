import { useEffect, useState } from "react";
import { useResource } from "../useResource";
import { fetchLap, fetchMetrics, type LoadedMetrics, type ReportOwner } from "../library/recording.ts";
import type { Lap, Trace } from "./metrics";

// The host is keyed by the result and its revision. An open Live Run is read
// again until its final page, also when another window owns the camera.
export function useMetrics(owner: ReportOwner | undefined, revision?: string, live = false, published?: () => void) {
  const [state, setState] = useState<Partial<LoadedMetrics> & { error?: Error }>({});
  const [attempt, setAttempt] = useState(0);
  const following = owner?.linkId === "live";
  useEffect(() => {
    if (!owner) return;
    const controller = new AbortController();
    const { signal } = controller;
    let timer: number | undefined;
    let shown = "";
    async function read() {
      let again = false;
      try {
        const next = await fetchMetrics(owner!, revision, signal);
        const text = JSON.stringify(next);
        // Laps change every few seconds. An equal read must not redraw the tables.
        const equal = text === shown;
        setState((prev) => (equal && !prev.error ? prev : next));
        shown = text;
        again = live || next.data.open;
        published?.();
      } catch (error) {
        if (signal.aborted) return;
        setState((prev) => ({ ...prev, error: error as Error }));
        again = following;
      }
      if (again && !signal.aborted) timer = window.setTimeout(read, 1100);
    }
    void read();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [owner?.sessionId, owner?.runId, owner?.linkId, revision, live, attempt]);
  return {
    ...state,
    /** Keep the last values visible while a saved correction loads. */
    reload: () => setAttempt((n) => n + 1),
  };
}

type Read = { controller: AbortController; trace: Promise<Trace> };

// A comparison owns at most six reads. A removed lap releases its trace even
// when other laps are still loading, and a retry replaces only failed reads.
function traceSelection(owner: ReportOwner, revision?: string) {
  const reads = new Map<string, Read>();
  function read(lap: Lap) {
    const saved = reads.get(lap.id);
    if (saved) return saved.trace;
    const controller = new AbortController();
    const trace = fetchLap(owner, lap, revision, controller.signal).catch((error) => {
      if (!controller.signal.aborted) reads.delete(lap.id);
      throw error;
    });
    reads.set(lap.id, { controller, trace });
    return trace;
  }
  function retain(laps: Lap[]) {
    for (const [id, request] of reads) {
      if (laps.some((lap) => lap.id === id)) continue;
      request.controller.abort();
      reads.delete(id);
    }
  }
  return { read, retain };
}

export function useTraces(owner: ReportOwner, laps: Lap[], revision?: string) {
  const [selection] = useState(() => traceSelection(owner, revision));
  useEffect(() => () => selection.retain([]), [selection]);
  const { data, error, loading, retry } = useResource(() => {
    selection.retain(laps);
    return Promise.all(laps.map(selection.read));
  }, laps.map((lap) => lap.id).join(" "));
  // A different selection must never display the previous comparison.
  return { data: loading || error ? undefined : data, error: loading ? undefined : error, reload: retry };
}
