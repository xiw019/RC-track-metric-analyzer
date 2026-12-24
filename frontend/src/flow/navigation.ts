import type { EditorState } from "../library/recording";
import type { Cal } from "../types";

type ReturnStep = "select" | "review";
export type Mode = ReturnStep | "scale" | "finish";
export type EditorStep = { mode: Mode; returnTo: ReturnStep };
type Navigation = EditorStep & { surface: "editor" | "analysis" };

function editorStep(mode: Mode, origin: ReturnStep): EditorStep {
  const returnTo = mode === "select" || mode === "review" ? mode : origin;
  return { mode, returnTo };
}

export function initialNavigation({ job, fresh, draft, result, video }: EditorState): Navigation {
  const returnTo = result ? "review" : "select";
  const mapped = video.calibration?.points.length;
  return {
    surface: job || fresh ? "editor" : "analysis",
    ...editorStep(draft?.mode ?? (result || mapped ? returnTo : "scale"), draft?.returnTo ?? returnTo),
  };
}

// The report can cover a pending editor draft. Entering setup from the report
// starts a new visit, while switching between calibration tools keeps its origin.
export function enterEditor(state: Navigation, mode: Mode, hasReport: boolean): Navigation {
  const reportStep = hasReport ? "review" : "select";
  const origin = state.surface === "analysis" ? reportStep : state.returnTo;
  return { surface: "editor", ...editorStep(mode, origin) };
}

export function showAnalysis(state: Navigation, step?: "review"): Navigation {
  return step ? { surface: "analysis", mode: step, returnTo: step } : { ...state, surface: "analysis" };
}

export function calibrationFrame(mode: Mode, cal: Cal, preview?: number) {
  if (mode === "scale") return preview ?? (cal.points.length ? cal.reference ?? 0 : undefined);
  if (mode === "finish" && cal.finish.length) return cal.finish_reference ?? 0;
}
