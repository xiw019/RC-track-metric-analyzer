import type { EditorState } from "../library/recording";
import type { Cal } from "../types";

// Calibration returns to the Cars step or to the analysis it was opened from.
type ReturnStep = "select" | "analysis";
export type Mode = "select" | "scale" | "finish";
export type EditorStep = { mode: Mode; returnTo: ReturnStep };
type Navigation = EditorStep & { surface: "editor" | "analysis" };

function editorStep(mode: Mode, origin: ReturnStep): EditorStep {
  return { mode, returnTo: mode === "select" ? mode : origin };
}

export function initialNavigation({ job, fresh, draft, result, video }: EditorState): Navigation {
  const mapped = video.calibration?.points.length;
  return {
    surface: job || fresh ? "editor" : "analysis",
    ...editorStep(
      draft?.mode ?? (result || mapped ? "select" : "scale"),
      draft?.returnTo ?? (result ? "analysis" : "select"),
    ),
  };
}

// The analysis can cover a pending editor draft. Entering setup from it
// starts a new visit, while switching between calibration tools keeps its origin.
export function enterEditor(state: Navigation, mode: Mode, hasReport: boolean): Navigation {
  const reportStep = hasReport ? "analysis" : "select";
  const origin = state.surface === "analysis" ? reportStep : state.returnTo;
  return { surface: "editor", ...editorStep(mode, origin) };
}

export const showAnalysis = (state: Navigation): Navigation => ({ ...state, surface: "analysis" });

export function calibrationFrame(mode: Mode, cal: Cal, preview?: number) {
  if (mode === "scale") return preview ?? (cal.points.length ? cal.reference ?? 0 : undefined);
  if (mode === "finish" && cal.finish.length) return cal.finish_reference ?? 0;
}
