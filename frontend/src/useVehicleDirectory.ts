import { useEffect, useEffectEvent, useState } from "react";
import { api } from "./api";
import { useRunWrite } from "./analysis/workbench/runWrite";

type Method = "PATCH" | "POST" | "DELETE";

// The host is keyed by Session or recording generation. Keep the last good
// directory and its drafts mounted until a refresh or write succeeds.
export function useVehicleDirectory<T, Summary = never>(
  path: string | undefined,
  accept: (result: T | Summary, method: "GET" | Method) => void,
  requested = true,
  version?: string,
) {
  const { saving, write } = useRunWrite();
  const [data, setData] = useState<T | Summary>();
  const [failure, setFailure] = useState<{ message: string; method?: Method }>();
  const [attempt, retry] = useState(0);
  const [reading, setReading] = useState(false);
  const url = requested || data || failure ? path : undefined;

  function publish(next: T | Summary, method: "GET" | Method) {
    accept(next, method);
    setData(next);
    setFailure(undefined);
  }

  const loaded = useEffectEvent((next: T | Summary) => publish(next, "GET"));
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    const { signal } = controller;
    setReading(true);
    api<T | Summary>(url, { signal })
      .then((next) => { if (!signal.aborted) loaded(next); })
      .catch((e) => { if (!signal.aborted) setFailure({ message: e.message }); })
      .finally(() => { if (!signal.aborted) setReading(false); });
    return () => controller.abort();
  }, [url, version, attempt]);

  async function save(method: Method, body?: object, destination = url) {
    if (!destination || reading || saving) return;
    let saved: T | undefined;
    try {
      await write(async () => {
        const next = await api<T>(destination, { method, body: JSON.stringify(body) });
        publish(next, method);
        saved = next;
      });
    } catch (e) {
      setFailure({ message: (e as Error).message, method });
    }
    return saved;
  }

  return {
    data, save, busy: (!!url && reading) || saving, error: failure?.message,
    refresh: () => retry((n) => n + 1),
    clearNameError: () => { if (failure?.method === "POST") setFailure(undefined); },
  };
}
