import { Flag, Radio, ScanSearch, Spline } from "lucide-react";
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
  startTiming: () => void;
};

export default function CameraTools({
  status,
  busy,
  draft,
  enter,
  arm,
  saveArea,
  startTiming,
}: ToolProps) {
  const mode = draft?.mode;
  const metric = status.track?.state === "ready";
  const scanning = status.track?.state === "scanning";
  const toggle = (tool: Mode) => enter(mode === tool ? undefined : tool);
  const hint = cameraHint(status, mode);
  const marksLocked =
    busy || scanning || !!(status.automatic && status.tracking);
  const canArm =
    !status.preview_id &&
    status.automatic &&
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
      {!status.preview_id && !status.automatic && (
        <button
          disabled={busy || scanning || status.finish.length !== 2}
          aria-pressed={mode === "cars"}
          onClick={() => toggle("cars")}
        >
          <ScanSearch size={16} /> Select cars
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
      {draft?.mode === "cars" && (
        <button
          className="cta"
          disabled={busy || !draft.picks.length || draft.picks.some((p) => !p.id)}
          onClick={startTiming}
        >
          Start timing
        </button>
      )}
      {hint && <small>{hint}</small>}
    </div>
  );
}
