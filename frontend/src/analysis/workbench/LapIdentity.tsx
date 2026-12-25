import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useModalDialog } from "../../useModalDialog";
import { num } from "../../format";
import { vehicleLabel } from "../../vehicles/VehicleOptions";
import type { RunLap } from "../metrics";
import { useRunWrite } from "./runWrite";

export default function LapIdentity({ lap, children, close }: {
  lap: RunLap;
  children: ReactNode;
  close: () => void;
}) {
  const modal = useModalDialog();
  const { saving } = useRunWrite();
  const started = useRef(false);
  useLayoutEffect(() => {
    if (saving) return;
    const dialog = modal.current!;
    const retry = dialog.querySelector<HTMLButtonElement>('[role="alert"] button');
    // The form can still load its cars after the dialog opened on its Close button.
    const picker = dialog.querySelector<HTMLElement>("select:enabled");
    if (retry) retry.focus();
    else if (picker && !started.current) {
      started.current = true;
      picker.focus();
    } else if (!dialog.contains(document.activeElement))
      dialog.querySelector<HTMLElement>("select:enabled, button:enabled")?.focus();
  });
  return (
    <dialog ref={modal} className="guide lapReview" aria-labelledby="reviewLap"
      onCancel={(e) => { e.preventDefault(); if (!saving) close(); }}>
      <h2 id="reviewLap">Review identity</h2>
      <strong translate="no">{vehicleLabel(lap.label)} · {lap.ordinal} · {num(lap.duration)} s</strong>
      <div className="vehicleAssignments">{children}</div>
      {saving && <span role="status">Saving…</span>}
      <button onClick={close} disabled={saving}>Close</button>
    </dialog>
  );
}
