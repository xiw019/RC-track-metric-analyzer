import type { Result, Video } from "../types";
import type { Mode } from "../replay/RacePlayer";
import { recoverySummary } from "../analysis/outcome";

type Props = {
  mode: Mode;
  result: Result | null;
  video: Video;
  fitMode: string;
  searching: boolean;
  preview: boolean;
};
function detail({ mode, result, video, searching, preview }: Props) {
  if (mode === "select")
    return "Choose a duration from the playhead or use I and O to mark the first and last frames.";
  if (mode === "scale") {
    if (searching)
      return "Select Mark corners instead to stop the search and set the scale by hand.";
    return preview
      ? "Review the detected grid or choose manual corners."
      : "Use four corners of a measured rectangle on the same frame.";
  }
  if (mode === "finish")
    return video.lens
      ? "Checkerboard lens correction is active."
      : "Use a checkerboard video to correct lens distortion.";
  const reid = result?.association?.reid;
  const matches = reid ? `Vehicle ReID matches · ${reid.reidentified}` : "";
  if (!result?.bird)
    return matches || "Speed and distance use consecutive observations only.";
  return (
    [
      matches || (result.engine === "joint" ? "Multiple cars" : ""),
      ...recoverySummary(result),
      result.limits_applied && "Limits applied",
    ]
      .filter(Boolean)
      .join("   /   ") ||
    "Gray marks insufficient speed data. Gaps indicate missing positions."
  );
}
export default function TechnicalFooter(props: Props) {
  const { mode, result, video: v, fitMode } = props;
  const fit = result?.bird?.fit;
  return (
    <footer className="foot">
      <span>
        {mode === "review" && result?.bird
          ? (fit ? fitMode : result.bird.source) +
            (fit
              ? ""
              : result.bird.rectified
                ? " · Lens correction on"
                : " · Lens correction off") +
            (result.bird.fixed
              ? " · Assuming a fixed camera"
              : " · Aligned " +
                result.bird.aligned +
                " / " +
                result.bird.total +
                " frames")
          : mode === "review" && result?.engine === "motion-lock"
            ? "Single-car tracking · Auto recovery"
            : (v.camera?.lens ?? "RC Track Studio")}
        {v.camera?.equivalent_mm && !(mode === "review" && result?.bird)
          ? " · " + v.camera.equivalent_mm + " mm equivalent"
          : ""}
      </span>
      <span>{detail(props)}</span>
    </footer>
  );
}
