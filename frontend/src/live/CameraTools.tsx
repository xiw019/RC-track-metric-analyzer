import { Flag, Radio, Spline } from "lucide-react";
import {
  cameraHint,
  type Mode,
  type Point,
  type CameraDraft,
  type Status,
} from "./cameraState";

type ToolProps = {
  status: Status;
  busy: boolean;
  draft?: CameraDraft;
  enter: (mode?: Mode) => void;
  arm: () => void;
  saveArea: (points: Point[]) => void;
};

/** Marking tools for automatic timing. A manual capture has nothing to mark. */

export default function CameraTools({
  status,
  busy,
  draft,
  enter,
  arm,
  saveArea,
}: ToolProps) {
  const mode = draft?.mode;
  const metric = status.track?.state === "ready";
  const scanning = status.track?.state === "scanning";
  const toggle = (tool: Mode) => enter(mode === tool ? undefined : tool);
  const hint = cameraHint(status, mode);
  const marksLocked = busy || scanning || status.tracking;
  const canArm =
    !status.run_id &&
    !status.tracking &&
    !mode;
  return (
    <div className="liveTools">
      <button
        disabled={marksLocked}
        className={metric && !status.area.length ? "cta" : ""}
        aria-pressed={mode === "area"}
        onClick={() => toggle("area")}
      >
        <Spline size={16} /> Track area
      </button>
      <button
        disabled={marksLocked}
        className={
          metric && status.area.length && !status.finish.length ? "cta" : ""
        }
        aria-pressed={mode === "finish"}
        onClick={() => toggle("finish")}
      >
        <Flag size={16} /> Finish line
      </button>
      {canArm && (
        <button
          className="cta"
          disabled={
            busy ||
            scanning ||
            status.area.length < 3 ||
            status.finish.length !== 2
          }
          onClick={arm}
        >
          <Radio size={16} /> Find cars
        </button>
      )}
      {draft?.mode === "area" && (
        <button
          className="cta"
          disabled={busy || draft.points.length < 3}
          onClick={() => saveArea(draft.points)}
        >
          Save area
        </button>
      )}
      {hint && <small>{hint}</small>}
    </div>
  );
}
