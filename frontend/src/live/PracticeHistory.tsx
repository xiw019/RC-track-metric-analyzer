import { type ReactNode, useState } from "react";
import { CarFront } from "lucide-react";
import type { Identity, Stint } from "./vehicleChanges";
import { useVehicleLibrary, type VehicleLibrary } from "./useVehicleLibrary";
import VehicleBoard from "./VehicleBoard";
import {
  VehicleControls,
  TrainingControls,
  IdentityForm,
} from "./VehicleControls";
import "./vehicleLibrary.css";

// Keep closed panels out of the DOM, including each Stint's car picker.
function Disclosure({
  className,
  title,
  children,
  onOpen,
}: {
  className?: string;
  title: ReactNode;
  children: ReactNode;
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className={className}
      onToggle={(event) => {
        if (event.target !== event.currentTarget) return;
        setOpen(event.currentTarget.open);
        if (event.currentTarget.open) onOpen?.();
      }}
    >
      <summary>{title}</summary>
      {open && children}
    </details>
  );
}

function StintEditor({
  library,
  row: e,
}: {
  library: VehicleLibrary;
  row: Stint;
}) {
  const { identities, label, assign, busy } = library;
  return (
    <div className="actBar">
      <label>
        <span>Assign car</span>{" "}
        <select
          aria-label="Assign car"
          disabled={busy || !e.reason}
          value={e.vehicle_id}
          onChange={(ev) => assign([e], ev.target.value || null)}
        >
          {identities.map((c) => (
            <option key={c.id} value={c.id} translate="no">
              {label(c.id)}
            </option>
          ))}
          <option value="">New car identity</option>
        </select>
      </label>
      {e.review && (
        <button
          disabled={busy || !e.reason}
          onClick={() => assign([e], e.vehicle_id, true)}
        >
          Confirm car
        </button>
      )}
      {e.tracks.length > 1 && (
        <small>
          <span>Joined tracks</span> · {e.tracks.length}
        </small>
      )}
      {e.laps.map((l) => (
        <span key={l.number}>
          <small>{l.number}</small> <b>{l.duration.toFixed(3)} s</b>
        </span>
      ))}
    </div>
  );
}

function StintList({
  library,
  runNames,
}: {
  library: VehicleLibrary;
  runNames: Record<string, string>;
}) {
  const { entries, label } = library;
  return entries.map((e, i) => (
    <Disclosure
      key={e.id}
      className="actAssets"
      title={
        <>
          <span translate="no">{runNames[e.run]}</span> · <span>Stint</span>{" "}
          {i + 1} · <span translate="no">{label(e.vehicle_id)}</span> ·{" "}
          {e.laps.length} <span>laps</span>
          {["interrupted", "disconnected", "gap"].includes(e.reason ?? "") && (
            <strong>Interrupted</strong>
          )}
          {e.review && <strong>Check identity</strong>}
        </>
      }
    >
      <StintEditor library={library} row={e} />
    </Disclosure>
  ));
}

export default function PracticeHistory({
  session,
  runNames,
}: {
  session: string;
  runNames: Record<string, string>;
}) {
  const library = useVehicleLibrary(session);
  const { load, counts, entries, error, busy, refresh, notice } = library;
  const [editing, setEditing] = useState<Identity | null>();
  const [name, setName] = useState("");
  function edit(car: Identity | null) {
    setEditing(car);
    setName(car?.name ?? "");
  }
  const warning = error && (
    <div className="vlBar" role="alert">
      <span className="vlError">{error}</span>
      <button disabled={busy} onClick={refresh}>
        Refresh library
      </button>
    </div>
  );
  if (!counts.stints) return warning || null;
  const loading = !entries.length && !error && (
    <span>Loading vehicle library...</span>
  );
  return (
    <section className="practiceHistory vl">
      <Disclosure
        onOpen={load}
        title={
          <>
            <CarFront size={18} />
            <b>Vehicle library</b>
            <span>
              {counts.cars} <span>cars</span> · {counts.stints}{" "}
              <span>Stints</span>
            </span>
          </>
        }
      >
        {loading}
        {!!entries.length && (
          <>
            <p className="actHint">
              Drag a stint to a car, or select several and choose Assign. All
              their laps move together. Assigned photos train local ReID.
              Suggestions need your approval.
            </p>
            <VehicleControls library={library} edit={edit} />
            <TrainingControls library={library} />
            {editing !== undefined && (
              <IdentityForm
                library={library}
                car={editing}
                name={name}
                setName={setName}
                close={() => setEditing(undefined)}
              />
            )}
          </>
        )}
        {warning}
        <div role="status" className="vlNotice">
          {notice}
        </div>
        {!!entries.length && (
          <VehicleBoard library={library} edit={edit} runNames={runNames} />
        )}
      </Disclosure>
      <Disclosure
        className="vlHistory"
        onOpen={load}
        title={
          <>
            <b>Practice history</b> · {counts.stints} <span>Stints</span>
          </>
        }
      >
        {warning}
        {loading}
        <StintList library={library} runNames={runNames} />
      </Disclosure>
    </section>
  );
}
