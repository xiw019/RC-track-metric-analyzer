import { useEffect, useEffectEvent, useState } from "react";

// The host is keyed by the report, camera or lap. Playback updates must never
// restart the read. Retrying clears the player and releases its video first.
export function useReplayRead<T>(load: (signal: AbortSignal) => Promise<T>) {
  const read = useEffectEvent(load);
  const [result, setResult] = useState<{ data?: T; error?: Error }>({});
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    read(signal).then(
      (data) => { if (!signal.aborted) setResult({ data }); },
      (error) => { if (!signal.aborted) setResult({ error }); },
    );
    return () => controller.abort();
  }, [attempt]);

  function retry() {
    setResult({});
    setAttempt((n) => n + 1);
  }
  return { ...result, retry };
}
