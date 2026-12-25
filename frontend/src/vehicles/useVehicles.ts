import { useState } from "react";
import { api } from "../api";
import { useRunWrite } from "../analysis/workbench/runWrite";
import { tracksChanged } from "../library/recording";
import { useResource } from "../useResource";
import type { Change, Directory } from "./library";

type Method = "PATCH" | "POST" | "DELETE";
type Options = {
  /** The analysis that the host displays. Live timing has none. */
  version?: string | null;
  /** An assignment was saved, or the driver asked for the latest ones. */
  changed?: () => void;
};
export type Vehicles<T extends Directory = Directory> = ReturnType<typeof useVehicles<T>>;

// The vehicles of a Session with the cars of one source. The last good directory
// and its drafts stay mounted until a refresh or a write succeeds.
export function useVehicles<T extends Directory>(session: string, source: string,
  { version = null, changed }: Options = {}) {
  const url = `/activities/${session}/vehicles?source=${source}`;
  const { saving, write } = useRunWrite();
  const [requested, request] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [failure, setFailure] = useState<{ message: string; method: Method }>();
  const read = useResource(requested && (async (signal) => {
    const next = await api<T>(url, { signal });
    // A late read cannot replace the cars of the analysis on screen.
    if (next.version !== version) throw new Error(tracksChanged);
    if (signal.aborted) return next;
    setFailure(undefined);
    if (attempt) changed?.();
    return next;
  }), attempt);
  const busy = read.loading || saving;

  async function send(method: Method, body?: object, path = url) {
    if (busy) return;
    let saved: T | undefined;
    try {
      await write(async () => {
        const next = await api<T>(path, { method, body });
        read.set(next);
        setFailure(undefined);
        saved = next;
      });
    } catch (e) {
      setFailure({ message: (e as Error).message, method });
    }
    return saved;
  }

  /** Save one batch of assignments. new_name names the vehicle that "new" creates. */
  async function submit(changes: Change[], new_name?: string) {
    if (!changes.length) return;
    const saved = await send("PATCH", { version, changes, new_name });
    if (saved) changed?.();
    return saved?.entries as T["entries"] | undefined;
  }

  return {
    data: read.data, busy, requested, send, submit,
    error: failure?.message ?? read.error?.message,
    load: () => request(true),
    refresh: () => setAttempt((n) => n + 1),
    clearNameError: () => { if (failure?.method === "POST") setFailure(undefined); },
  };
}
