import { useEffect, useState, type MouseEvent } from "react";
import { api } from "../api";

// Each source is mounted with its own key. A retry replaces its review and
// aborts any decision that still belongs to the previous response.
export function useLibraryRead<T>(url: string, enabled = true) {
  const [response, setResponse] = useState<{ data: T; signal: AbortSignal } | { error: string }>();
  const [attempt, retry] = useState(0);
  const active = enabled || !!response;
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    const { signal } = controller;
    api<T>(url, { signal, cache: "no-store" }).then(
      (data) => { if (!signal.aborted) setResponse({ data, signal }); },
      (e) => { if (!signal.aborted) setResponse({ error: e.message }); },
    );
    return () => controller.abort();
  }, [url, active, attempt]);

  function reload(event: MouseEvent<HTMLButtonElement>) {
    // The host section survives both the retry button and the loading state.
    const button = event.currentTarget;
    const target = button.form?.querySelector("select") ?? button.closest("section");
    target?.focus({ preventScroll: true });
    setResponse(undefined);
    retry((n) => n + 1);
  }
  const warning = response && "error" in response && (
    <p role="alert">
      <span>{response.error}</span> <button type="button" onClick={reload}>Retry</button>
    </p>
  );
  return {
    result: response && "data" in response ? response : undefined,
    warning,
    fail: (error: string) => setResponse({ error }),
  };
}
