import type { MouseEvent } from "react";
import { api } from "../api";
import { useResource } from "../useResource";

// Each source is mounted with its own key. A retry replaces its review and
// aborts any decision that still belongs to the previous response.
export function useLibraryRead<T>(url: string, enabled = true) {
  const { data, error, signal, retry, fail } = useResource(
    enabled && ((signal) => api<T>(url, { signal, cache: "no-store" })), url);

  function reload(event: MouseEvent<HTMLButtonElement>) {
    // The host section survives both the retry button and the loading state.
    const button = event.currentTarget;
    const target = button.form?.querySelector("select") ?? button.closest("section");
    target?.focus({ preventScroll: true });
    retry();
  }
  return {
    result: !error && signal ? { data: data as T, signal } : undefined,
    warning: error && (
      <p role="alert">
        <span>{error.message}</span> <button type="button" onClick={reload}>Retry</button>
      </p>
    ),
    fail: (message: string) => fail(new Error(message)),
  };
}
