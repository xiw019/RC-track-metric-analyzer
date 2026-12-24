import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api";
import { vehicleLabel, VehicleOptions } from "../../VehicleOptions";
import type { Vehicle } from "../../types";
import type { RecordedView } from "./runRows";
import { useRunWrite } from "./runWrite";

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
  const rows = new Map<number, { id: string; name: string }>();
  if (!data) {
    for (const [track, car] of Object.entries(initial ?? {}))
      rows.set(Number(track), { id: car.id, name: vehicleLabel(car) });
    return rows;
  }
  const vehicles = new Map(data.identities.map((car) => [car.id, car]));
  for (const track of data.tracks) {
    const car = track.vehicle && vehicles.get(track.vehicle);
    if (car) rows.set(track.id, { id: car.id, name: vehicleLabel(car) });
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
  const [data, setData] = useState<Directory>();
  const [failure, setFailure] = useState("");
  const [attempt, retry] = useState(0);
  const { saving, write } = useRunWrite();
  const summary = useRef<HTMLElement>(null);
  const initial = replay && "assigned" in replay ? replay.assigned : undefined;
  const [expanded, request] = useState(!initial);
  const requested = expanded || track !== undefined || !!data || !!failure;
  const assigned = useMemo(() => indexVehicles(data, initial), [data, initial]);

  function accept(next: Directory) {
    if (!owner || next.session_id !== owner.sessionId || next.run_id !== owner.runId ||
        next.link_id !== owner.linkId || next.tracks_version !== version)
      throw new Error("This track changed. Reopen the recording before assigning a car.");
    setData(next);
    setFailure("");
    if (failure && track === undefined) summary.current?.focus();
  }

  useEffect(() => {
    if (!path || !requested) return;
    const controller = new AbortController();
    const { signal } = controller;
    api<Directory>(path, { signal })
      .then((next) => { if (!signal.aborted) accept(next); })
      .catch((err) => { if (!signal.aborted) setFailure(err.message); });
    return () => controller.abort();
  }, [path, version, attempt, requested]);

  async function save(selected: Track[], vehicle: string | null, name?: string, undo = false) {
    if (!path || saving || readOnly || failure || !selected.length) return;
    try {
      const changes = selected.map(({ id, revision }) => ({ track: id, revision, vehicle, undo }));
      let created: string | null | undefined;
      await write(async () => {
        const next = await api<Directory>(path, { method: "PATCH",
          body: JSON.stringify({ tracks_version: version, changes, new_name: name }) });
        accept(next);
        if (name) created = next.tracks.find((row) => row.id === selected[0].id)?.vehicle;
      });
      return created;
    } catch (e) {
      setFailure((e as Error).message);
    }
  }

  const form = (id?: number) => data && replay && <AssignmentForm data={data} replay={replay}
    assigned={assigned} track={id} disabled={saving || readOnly || !!failure} save={save} />;
  const status = failure ? <div role="alert" className="banner warn">
    <span>{failure}</span>
    <button autoFocus onClick={() => retry(attempt + 1)}>Reload</button>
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
  save: (tracks: Track[], vehicle: string | null, name?: string, undo?: boolean) => Promise<string | null | undefined>;
};

function AssignmentForm({ data, replay, assigned, disabled, save, track }: Props) {
  const [picked, pick] = useState<number[]>([]);
  const [target, choose] = useState("");
  const [name, edit] = useState("");
  const single = track !== undefined;
  const tracks = single ? data.tracks.filter(({ id }) => id === track) : data.tracks;
  const selected = single ? tracks : tracks.filter(({ id }) => picked.includes(id));
  const aliases = new Map(replay.cars.map((car) => [car.id, car.name]));
  const create = target === "new";
  async function assign() {
    const created = await save(selected, create ? null : target, create ? name.trim() : undefined);
    if (created) {
      choose(created);
      edit("");
    }
  }
  return <fieldset disabled={disabled}>
    <legend>{single ? "All laps on this recording track move together." : "Select recording tracks"}</legend>
    <p className="actHint">Vehicle assignments are saved immediately.</p>
    {tracks.map(({ id }) => (
      <label key={id}>
        {!single && <input type="checkbox" checked={picked.includes(id)}
          onChange={(e) => pick(e.target.checked ? [...picked, id] : picked.filter((key) => key !== id))} />}
        <span translate="no">#{id} · {aliases.get(id)}</span> →
        {assigned.has(id) ? <b translate="no">{assigned.get(id)?.name}</b> : <span>Unassigned</span>}
      </label>
    ))}
    <div className="actBar">
      <select aria-label="Vehicle identity" autoFocus={single} value={target} onChange={(e) => choose(e.target.value)}>
        <option value="">Choose a vehicle</option>
        <VehicleOptions cars={data.identities} />
        <option value="new">New identity</option>
      </select>
      {create && <input aria-label="Car name" maxLength={60} value={name} onChange={(e) => edit(e.target.value)} />}
      <button disabled={!target || (create && !name.trim()) || !selected.some((t) => t.vehicle !== target)}
        onClick={assign}>Assign</button>
      <button disabled={!selected.some((track) => track.vehicle)}
        onClick={() => save(selected, null)}>Clear assignment</button>
      <button disabled={!selected.length || !selected.every((track) => track.can_undo)}
        onClick={() => save(selected, null, undefined, true)}>Undo</button>
    </div>
  </fieldset>;
}
