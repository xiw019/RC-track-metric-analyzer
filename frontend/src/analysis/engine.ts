import type { Result } from "../types";

export type DeviceInfo = {
  gpu_name: string | null;
  memory_mib: number | null;
  cuda_available: boolean;
  rf_detr: boolean;
  recommended: "cpu" | "cuda";
  reason: string;
  accelerator?: "cuda" | "coreml" | null;
};

export type EngineOptions = {
  device: "auto" | "cuda" | "cpu";
  rf_detr: boolean;
  bidirectional: boolean;
  learn_appearance: boolean;
};

// Keep preferences intact while a device is unavailable or still being probed.
export function effectiveEngine(
  options: EngineOptions,
  info: DeviceInfo | null,
): Omit<EngineOptions, "learn_appearance"> {
  const { device, bidirectional, rf_detr } = options;
  return {
    device: device === "cuda" && !info?.cuda_available ? "auto" : device,
    bidirectional,
    rf_detr: rf_detr && !!info?.rf_detr,
  };
}

export type LimitsStatus = "ready" | "checking" | "draft";
export type AnalysisControls = ReturnType<typeof analysisControls>;

// Manual selection and playback do not depend on the computer or outline check.
export function analysisControls(
  { options, info, error }: { options: EngineOptions; info: DeviceInfo | null; error: string },
  limits: LimitsStatus,
) {
  const engine = effectiveEngine(options, info);
  const ready = limits === "ready" && !!(info || error);
  return {
    engine, ready,
    // Explicit car search remains available when automatic recovery is off.
    canFind: ready && !!info?.rf_detr,
    canRecover: ready && (engine.rf_detr || engine.bidirectional),
  };
}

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
