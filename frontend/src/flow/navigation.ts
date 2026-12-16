import type { Mode } from "../replay/RacePlayer";
import type { EditorState } from "../library/recording";
type Surface = "editor" | "analysis";
type Navigation = { surface: Surface; mode: Mode };
type Action = { surface: Surface } | { mode: Mode };
export function initialNavigation({
  job,
  fresh,
  draft,
  result,
  video,
}: EditorState): Navigation {
  return {
    surface: job || fresh ? "editor" : "analysis",
    mode:
      draft?.mode ??
      (result
        ? "review"
        : video.calibration?.points.length
          ? "select"
          : "scale"),
  };
}
export function navigate(state: Navigation, action: Action): Navigation {
  return { ...state, ...action };
}
