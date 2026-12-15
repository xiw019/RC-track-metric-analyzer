import { useSyncExternalStore } from "react";

export type Preferences = {
  /** Experimental features may be switched on one by one. */
  experimental: boolean;
  /** Interlocking foam mats: look only for dotted tile joints. */
  dotted: boolean;
  /** Match scores, frame numbers and grid error. */
  technical: boolean;
};

const key = "rc-track-studio.preferences.v1";
const defaults: Preferences = { experimental: false, dotted: false, technical: false };
const listeners = new Set<() => void>();

function read(): Preferences {
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? "null");
    if (saved && typeof saved === "object")
      return {
        experimental: saved.experimental === true,
        dotted: saved.dotted === true,
        technical: saved.technical === true,
      };
  } catch {
    // Use the defaults when storage is unavailable.
  }
  return defaults;
}

let current = read();

export function setPreferences(next: Partial<Preferences>) {
  current = { ...current, ...next };
  try {
    localStorage.setItem(key, JSON.stringify(current));
  } catch {
    // The session keeps the change.
  }
  listeners.forEach((l) => l());
}

/** Experimental options only apply while the group is on. */
export function effective(p: Preferences): Preferences {
  return { ...p, dotted: p.experimental && p.dotted };
}

export function usePreferences() {
  return effective(
    useSyncExternalStore(
      (l) => {
        listeners.add(l);
        return () => listeners.delete(l);
      },
      () => current,
    ),
  );
}

export function useStoredPreferences() {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}
