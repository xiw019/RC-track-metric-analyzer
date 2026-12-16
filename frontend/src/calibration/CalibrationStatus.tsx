import { FlowHead, Milestones } from "../flow/Flow";
import "./calibration-status.css";

type Props = {
  searching: boolean;
  calibrated: boolean;
  ready: boolean;
  failed: boolean;
  count?: number;
};

export default function CalibrationStatus({
  searching,
  calibrated,
  ready,
  failed,
  count,
}: Props) {
  const message = searching
    ? "Calibrating your track. Looking for corners on the 50 cm floor tiles."
    : failed
      ? ready
        ? "No new grid found. Your previous calibration is still in use."
        : "Check the floor grid or mark four corners to set the scale."
      : !calibrated
        ? "Fitting the floor grid to 50 cm squares."
        : !ready
          ? "Correcting the camera perspective to build the overhead view."
          : (count ? count + " tile corners matched. " : "") +
            "Check the grid near the camera and at the far end of the track.";
  return (
    <div role="status" aria-atomic="true">
      <FlowHead
        title={
          searching || count || !calibrated
            ? "RCP Tile Detection"
            : "Track calibration"
        }
        sub={message}
      >
        {!failed && (
          <Milestones
            items={[
              [
                count || searching || !calibrated
                  ? "Find RCP tile corners"
                  : "Mark corners",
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
