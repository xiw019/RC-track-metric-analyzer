import { emptyBoard, policies, type Status } from "./cameraState";

export function timingNote(status: Status) {
  if (status.preview_id)
    return "Stop and save after at least two seconds of recording to create a run.";
  if (status.automatic)
    return "Practice timing is experimental. Check car identities after close passes.";
  return "Recording only. Track the saved run for lap times.";
}

export default function CameraBoard({ status }: { status: Status }) {
  // A timed Run shows its rows in the workbench around the camera.
  const message = status.run_id ? "" : emptyBoard(status);
  return (
    <>
      {status.automatic && <b>{policies[status.storage ?? "continuous"]}</b>}
      {message && <p>{message}</p>}
      <small>{timingNote(status)}</small>
    </>
  );
}
