import { useRef, useState } from "react";

// Scope the guard to its owner. A camera command can outlive a Studio read.
export function useExclusive() {
  const [operation, setOperation] = useState<"load" | "save">();
  // Guard same-turn submissions before React renders the busy state.
  const pending = useRef(false);
  async function exclusive(task: () => Promise<unknown>, kind: "load" | "save" = "save") {
    if (pending.current) return;
    pending.current = true;
    setOperation(kind);
    try {
      await task();
    } finally {
      pending.current = false;
      setOperation(undefined);
    }
  }
  return { busy: !!operation, operation, pending, exclusive };
}
