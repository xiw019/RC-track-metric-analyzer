import { useEffect, useEffectEvent, useState } from "react";

type Load<T> = (signal: AbortSignal) => Promise<T>;
type Result<T> = { data?: T; error?: Error; signal?: AbortSignal; key?: unknown };

// One read per mounted owner and key. A new key keeps the last good data
// visible while it loads. Unmounting, a new key and a retry abort the pending
// read. A falsy loader waits without reading.
export function useResource<T>(load: Load<T> | false | undefined, key?: unknown) {
  const read = useEffectEvent((signal: AbortSignal) => (load as Load<T>)(signal));
  const [result, setResult] = useState<Result<T>>();
  const [attempt, setAttempt] = useState(0);
  const enabled = !!load;
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const { signal } = controller;
    read(signal).then(
      (data) => { if (!signal.aborted) setResult({ data, signal, key }); },
      (error) => { if (!signal.aborted) setResult((prev) => ({ data: prev?.data, error, key })); },
    );
    return () => controller.abort();
  }, [enabled, attempt, key]);

  return {
    data: result?.data,
    error: result?.error,
    /** Lifetime of the read that produced the data. */
    signal: result?.signal,
    loading: enabled && (!result || result.key !== key),
    /** Drop the current result, including a mounted player, and read again. */
    retry() {
      setResult(undefined);
      setAttempt((n) => n + 1);
    },
    /** Publish a saved value without another read. */
    set: (data: T) => setResult({ data, key }),
    fail: (error: Error) => setResult({ error, key }),
  };
}
