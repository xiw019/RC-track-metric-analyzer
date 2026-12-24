import { useMemo, useRef, useState } from "react";
import { matchesRevisions, useAssignmentSelection } from "../../vehicleSelection";
import { useVehicleDirectory } from "../../useVehicleDirectory";
import { vehicleLabel, vehicleNameInput, VehiclePicker } from "../../VehicleOptions";
import type { Vehicle } from "../../types";
import type { RecordedView } from "./runRows";

type Track = { id: number; vehicle: string | null; revision: number; can_undo: boolean };
type Directory = {
  session_id: string;
  run_id: string;
  link_id: string;
  tracks_version: string;
  tracks: Track[];
  identities: Vehicle[];
};

function indexVehicles(data?: Directory, initial?: Record<string, Vehicle>) {
  const rows = new Map<number, Vehicle>();
  if (!data) {
    for (const [track, car] of Object.entries(initial ?? {}))
      rows.set(Number(track), car);
    return rows;
  }
  const vehicles = new Map(data.identities.map((car) => [car.id, car]));
  for (const track of data.tracks) {
    const car = track.vehicle && vehicles.get(track.vehicle);
    if (car) rows.set(track.id, car);
  }
  return rows;
}

// Every view is keyed by the source and report generation. A late read or
// write from a closed view cannot replace the next recording's directory.
export function useRecordedVehicles(replay?: RecordedView, readOnly = false, track?: number) {
  const owner = replay?.owner;
  const version = replay?.tracks;
  const path = owner && version &&
    `/activities/${owner.sessionId}/runs/${owner.runId}/sources/${owner.linkId}/assignments`;
  const summary = useRef<HTMLElement>(null);
  const initial = replay && "assigned" in replay ? replay.assigned : undefined;
  const [expanded, request] = useState(!initial);
  const requested = expanded || track !== undefined;
  const { data, error: failure, refresh, save: update, busy } =
    useVehicleDirectory<Directory>(path, accept, requested, version);
  const assigned = useMemo(() => indexVehicles(data, initial), [data, initial]);

  function accept(next: Directory) {
    if (!owner || next.session_id !== owner.sessionId || next.run_id !== owner.runId ||
        next.link_id !== owner.linkId || next.tracks_version !== version)
      throw new Error("This track changed. Reopen the recording before assigning a car.");
    if (failure && track === undefined) summary.current?.focus();
  }

  const disabled = busy || readOnly || !!failure;
  async function save(selected: Track[], vehicle: string | null, name?: string, undo = false) {
    if (disabled || !selected.length) return;
    const changes = selected.map(({ id, revision }) => ({ track: id, revision, vehicle, undo }));
    const saved = await update("PATCH", { tracks_version: version, changes, new_name: name });
    return saved?.tracks;
  }

  const form = (id?: number) => data && replay && <AssignmentForm key={id} data={data} replay={replay}
    assigned={assigned} track={id} disabled={disabled} save={save} />;
  const status = failure ? <div role="alert" className="banner warn">
    <span>{failure}</span>
    <button autoFocus disabled={busy} onClick={refresh}>Reload</button>
  </div> : requested && !data && <span role="status">Loading vehicle library...</span>;
  const panel = path && (
    <>
      {track === undefined && status}
      <details className="recordedAssignments" onToggle={(e) => { if (e.currentTarget.open) request(true); }}>
        <summary ref={summary}>Vehicle assignments</summary>
        {expanded && form()}
      </details>
    </>
  );
  const editor = track !== undefined && <>{status}{form(track)}</>;
  return { assigned, panel, editor, known: !path || !!initial || !!data, failed: !!failure };
}

type Props = {
  data: Directory;
  replay: RecordedView;
  assigned: ReturnType<typeof indexVehicles>;
  track?: number;
  disabled: boolean;
  save: (tracks: Track[], vehicle: string | null, name?: string, undo?: boolean) => Promise<Track[] | undefined>;
};

function AssignmentForm({ data, replay, assigned, disabled, save, track }: Props) {
  const single = track !== undefined;
  const tracks = single ? data.tracks.filter(({ id }) => id === track) : data.tracks;
  // The panel and lap dialog can edit the same track. Each owns its original selection.
  const { selected: revisions, chosen: latest, pick, toggle } = useAssignmentSelection(tracks, single);
  const [choice, choose] = useState("");
  const [name, edit] = useState("");
  const stale = !matchesRevisions(latest, revisions);
  const selected = stale ? [] : latest;
  const aliases = new Map(replay.cars.map((car) => [car.id, car.name]));
  const create = choice === "new";
  const target = create || data.identities.some((car) => car.id === choice) ? choice : "";

  async function submit(vehicle: string | null, newName?: string, undo = false) {
    const saved = await save(selected, vehicle, newName, undo);
    if (!saved) return;
    const updated = saved.filter((t) => revisions.has(t.id));
    pick(updated);
    if (newName && updated[0]?.vehicle) {
      choose(updated[0].vehicle);
      edit("");
    }
  }
  return <fieldset disabled={disabled}>
    <legend>{single ? "All laps on this recording track move together." : "Select recording tracks"}</legend>
    <p className="actHint">Vehicle assignments are saved immediately.</p>
    {tracks.map((row) => (
      <label key={row.id}>
        {!single && <input type="checkbox" checked={revisions.has(row.id)}
          onChange={() => toggle(row)} />}
        <span translate="no">#{row.id} · {aliases.get(row.id)}</span> →
        {assigned.has(row.id) ? <b translate="no">{vehicleLabel(assigned.get(row.id))}</b> : <span>Unassigned</span>}
      </label>
    ))}
    {stale && <div role="alert" className="actBar">
      <span>Selected assignments changed. Check the cars above.</span>
      <button onClick={() => pick(latest)}>Use current assignments</button>
    </div>}
    <div className="actBar">
      <VehiclePicker mode="choose" cars={data.identities} value={target}
        select={choose} autoFocus={single} />
      {create && <input {...vehicleNameInput} value={name} onChange={(e) => edit(e.target.value)} />}
      <button disabled={!target || (create && !name.trim()) || !selected.some((t) => t.vehicle !== target)}
        onClick={() => submit(create ? null : target, create ? name.trim() : undefined)}>Assign</button>
      <button disabled={!selected.some((track) => track.vehicle)}
        onClick={() => submit(null)}>Clear assignment</button>
      <button disabled={!selected.length || !selected.every((track) => track.can_undo)}
        onClick={() => submit(null, undefined, true)}>Undo</button>
    </div>
  </fieldset>;
}
