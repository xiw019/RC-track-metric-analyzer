import { createContext, useContext } from "react";

// Run data can open from the Session or over a mounted editor. In either case
// a pending change owns navigation until the server accepts or rejects it.
export const RunWrite = createContext<{
  saving: boolean;
  write: (task: () => Promise<void>) => Promise<void>;
} | null>(null);

export function useRunWrite() {
  const current = useContext(RunWrite);
  if (!current) throw new Error("Missing Run write owner.");
  return current;
}
