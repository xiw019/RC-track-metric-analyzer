import { useEffect, useEffectEvent, useState } from "react";

// Key the host by owner. A new page or roster keeps the last successful read
// visible while refreshing. An explicit retry tears down the failed player.
export function useSnapshot<T>(load: (signal: AbortSignal) => Promise<T>, revision?: object) {
  const read = useEffectEvent(load);
  const [result, setResult] = useState<{ data?: T; error?: Error; revision?: object }>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    read(signal).then(
      (data) => { if (!signal.aborted) setResult({ data, revision }); },
      (error) => {
        if (!signal.aborted) setResult((prev) => ({ data: prev?.data, error, revision }));
      },
    );
    return () => controller.abort();
  }, [attempt, revision]);

  function retry() {
    setResult(undefined);
    setAttempt((n) => n + 1);
  }
  const loading = !result || result.revision !== revision;
  return { data: result?.data, error: result?.error, loading, retry };
}
