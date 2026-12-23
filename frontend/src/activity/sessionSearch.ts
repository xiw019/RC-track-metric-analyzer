// Keep the filter across editor visits. Only the Session list needs each keystroke.
export function createSessionSearch() {
  let query = "";
  const listeners = new Set<() => void>();
  return {
    read: () => query,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    set(value: string) {
      if (value === query) return;
      query = value;
      for (const listener of listeners) listener();
    },
  };
}

export type SessionSearch = ReturnType<typeof createSessionSearch>;
