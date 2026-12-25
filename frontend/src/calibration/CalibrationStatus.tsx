import { FlowHead, Milestones } from "../flow/Flow";
import "./calibration-status.css";

type Props = {
  searching: boolean;
  calibrated: boolean;
  ready: boolean;
  failed: boolean;
  count?: number;
  limited: boolean;
};

export default function CalibrationStatus({
  searching,
  calibrated,
  ready,
  failed,
  count,
  limited,
}: Props) {
  const automatic = searching || !!count || !calibrated;
  function message() {
    if (searching)
      return "Calibrating your track. Looking for corners on the 50 cm floor tiles.";
    if (failed)
      return ready
        ? "No new grid found. Your previous calibration is still in use."
        : "Check the floor grid or mark four corners to set the scale.";
    if (!calibrated) return "Fitting the floor grid to 50 cm squares.";
    if (!ready)
      return "Correcting the camera perspective to build the overhead view.";
    return (
      (count ? count + " tile corners matched. " : "") +
      "Check the grid near the camera and at the far end of the track."
    );
  }
  return (
    <div role="status" aria-atomic="true">
      <FlowHead
        title={automatic ? "RCP Tile Detection" : "Track calibration"}
        sub={<>
          {message()}
          {ready && !searching && !failed && limited &&
            <span> The outline must cover every lane. Change it in Track limits.</span>}
        </>}
      >
        {!failed && (
          <Milestones
            items={[
              [
                automatic ? "Find RCP tile corners" : "Mark corners",
                searching ? "now" : "done",
              ],
              [
                "Set floor scale",
                searching ? "wait" : calibrated ? "done" : "now",
              ],
              [
                "Build overhead view",
                ready ? "done" : searching || !calibrated ? "wait" : "now",
              ],
            ]}
          />
        )}
      </FlowHead>
    </div>
  );
}

export function ManualCalibration({
  mode,
  calibrated,
  adjusting,
  back,
}: {
  mode: "scale" | "finish";
  calibrated: boolean;
  adjusting: boolean;
  back: () => void;
}) {
  if (mode === "finish")
    return (
      <FlowHead
        title="Mark the finish line"
        sub="Click both ends of a line across one lane. Every car should pass it once per lap."
      />
    );
  // The shared track notice explains an unmapped track.
  if (!calibrated && !adjusting) return null;
  return (
    <FlowHead
      title="Adjust the grid"
      sub="Fine-tune the floor grid if speeds look wrong. Most tracks never need this."
    >
      {calibrated && (
        <button type="button" className="text-btn" onClick={back}>
          Back to the map
        </button>
      )}
    </FlowHead>
  );
}
