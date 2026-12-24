import { vehicleLabel } from "../../VehicleOptions";
import { useLayoutEffect, type ReactNode } from "react";
import { useModalDialog } from "../../useModalDialog";
import { lapTime } from "../../lapStats";
import StintEditor from "../../live/StintEditor";
import { useVehicleLibrary } from "../../live/useVehicleLibrary";
import type { Library } from "../../live/vehicleChanges";
import type { Lap } from "./runRows";
import { useRunWrite } from "./runWrite";

export function LapIdentity({ lap, children, close }: {
  lap: Lap;
  children: ReactNode;
  close: () => void;
}) {
  const modal = useModalDialog();
  const { saving } = useRunWrite();
  useLayoutEffect(() => {
    if (saving) return;
    const dialog = modal.current!;
    const retry = dialog.querySelector<HTMLButtonElement>('[role="alert"] button');
    if (retry) retry.focus();
    else if (!dialog.contains(document.activeElement))
      dialog.querySelector<HTMLElement>("select:enabled, button:enabled")?.focus();
  });
  return (
    <dialog ref={modal} className="guide lapReview" aria-labelledby="reviewLap"
      onCancel={(e) => { e.preventDefault(); if (!saving) close(); }}>
      <h2 id="reviewLap">Review identity</h2>
      <strong translate="no">{vehicleLabel(lap.label)} · {lap.number} · {lapTime(lap.duration)} s</strong>
      <div className="recordedAssignments">{children}</div>
      {saving && <span role="status">Saving…</span>}
      <button onClick={close} disabled={saving}>Close</button>
    </dialog>
  );
}

export function StintReview({ sessionId, runId, stint, regroup }: {
  sessionId: string;
  runId: string;
  stint: string;
  regroup: (data: Library) => void;
}) {
  const { write } = useRunWrite();
  const library = useVehicleLibrary(sessionId, { write, regroup });
  const { entries, busy, error, refresh, ready, undo, notice } = library;
  if (error) return <div role="alert">
    <span>{error}</span> <button autoFocus disabled={busy} onClick={refresh}>Refresh library</button>
  </div>;
  if (!ready) return <span role="status">Loading vehicle library...</span>;
  const index = entries.findIndex((entry) => entry.run === runId && entry.id === stint);
  const row = entries[index];
  if (!row) return <span role="alert">Stint not found.</span>;
  return <>
    <b><span>Stint</span> {index + 1} · {row.laps.length} <span>laps</span></b>
    <p className="actHint">
      <span>All laps in this stint move together.</span>{" "}
      <span>Vehicle assignments are saved immediately.</span>
    </p>
    <StintEditor library={library} row={row} compact />
    {undo && <button disabled={busy} onClick={undo}>Undo assignment</button>}
    <div role="status">{notice}</div>
  </>;
}
