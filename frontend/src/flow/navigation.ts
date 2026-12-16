import type { Mode } from "../replay/RacePlayer";
import type { Session } from "../library/recording";
type Surface = "editor" | "library" | "analysis";
type Navigation = { surface: Surface; mode: Mode };
type Action = { surface: Surface } | { mode: Mode };
export function initialNavigation({
  job,
  fresh,
  draft,
  result,
  video,
}: Session): Navigation {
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
