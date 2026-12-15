import type { Result } from "../types";

export type EngineOptions = {
  device: "auto" | "cuda" | "cpu";
  rf_detr: boolean;
  bidirectional: boolean;
  learn_appearance: boolean;
};

const engineKey = "studio.engine.3";

export function enginePreferences(): EngineOptions {
  try {
    const obj = JSON.parse(localStorage.getItem(engineKey) ?? "null");
    if (obj && ["auto", "cuda", "cpu"].includes(obj.device))
      return {
        device: obj.device,
        rf_detr: obj.rf_detr !== false,
        bidirectional: obj.bidirectional !== false,
        learn_appearance: obj.learn_appearance !== false,
      };
  } catch {
    // Storage can be unavailable in a private session.
  }
  return { device: "auto", rf_detr: true, bidirectional: true, learn_appearance: true };
}

export function saveEnginePreferences(next: EngineOptions) {
  try {
    localStorage.setItem(engineKey, JSON.stringify(next));
  } catch {
    // The current session still has the new settings.
  }
}

// A learned model also checks ambiguous assignments. It can be in use even
// when it never brings a missing car back on its own.
export function appearanceSummary(association: Result["association"]) {
  switch (association?.appearance_status) {
    case "active": {
      const n = association.appearance_returns ?? 0;
      return n ? `Active · ${n} ${n === 1 ? "return" : "returns"}` : "Active";
    }
    case "short":
      return "Clip too short";
    case "fallback":
      return "Too few reliable matches";
    case "unavailable":
      return "Scene unsupported";
    case "off":
      return "Off";
  }
}
