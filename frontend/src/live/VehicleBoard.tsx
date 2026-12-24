import { seconds } from "../lapStats";
import { useState, useRef, type DragEvent } from "react";
import { CarFront, Check, GripVertical, Pencil } from "lucide-react";
import { Photo } from "./VehiclePhoto";
import type { VehicleLibrary } from "./useVehicleLibrary";
import type { Stint, Identity } from "./vehicleChanges";

const dragType = "application/x-rc-stints";

type BoardProps = {
  library: VehicleLibrary;
  runNames: Record<string, string>;
};

export default function VehicleBoard({ library, runNames }: BoardProps) {
  const {
    entries,
    identities,
    busy,
    groups,
    chosen,
    selected,
    filter,
    toggle,
    assign,
    edit,
    label,
    photo,
  } = library;
  const dragging = useRef<Stint[]>([]);
  const [over, setOver] = useState("");
  const singleOwner = chosen.every((e) => e.vehicle_id === chosen[0].vehicle_id)
    ? chosen[0]?.vehicle_id
    : undefined;

  function startDrag(event: DragEvent, row: Stint) {
    dragging.current = selected.has(row.id) ? chosen : [row];
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData(dragType, row.id);
  }
  function endDrag() {
    dragging.current = [];
    setOver("");
  }
  function drop(event: DragEvent, target: string) {
    if (!event.dataTransfer.types.includes(dragType)) return;
    event.preventDefault();
    event.stopPropagation();
    const rows = dragging.current;
    endDrag();
    const source = event.dataTransfer.getData(dragType);
    if (!busy && rows.some((row) => row.id === source))
      void assign(rows, target);
  }

  function tile(e: Stint, index: number) {
    if (filter && filter !== e.vehicle_id) return null;
    const active = selected.has(e.id);
    const runName = runNames[e.run];
    const ordinal = index + 1;
    return (
      <button
        key={e.id}
        type="button"
        className="vlTile"
        aria-pressed={active}
        disabled={busy || !e.reason}
        draggable={!busy && !!e.reason}
        onClick={() => toggle(e.id)}
        onDragStart={(event) => startDrag(event, e)}
        onDragEnd={endDrag}
      >
        <Photo
          saved={e.has_photo}
          src={e.photo_deleted ? undefined : photo(e.id)}
        />
        <span className="vlGrip">
          {active ? <Check size={16} /> : <GripVertical size={15} />}
        </span>
        <strong translate="no">{label(e.vehicle_id)}</strong>
        <small translate="no">{runName}</small>
        <small>
          <span>Stint</span> {ordinal} · {e.laps.length} <span>laps</span>
        </small>
        {e.previous_shell && <small>Previous shell</small>}
        {e.confirmed && (
          <small className="vlConfirmed">
            <Check size={13} /> <span>Confirmed</span>
          </small>
        )}
        {e.suggestion && (
          <em>
            <span>Suggested car</span>{" "}
            <b translate="no">{label(e.suggestion)}</b>
          </em>
        )}
        {e.review && <em>Check identity</em>}
        {!e.reason && <em>On track</em>}
      </button>
    );
  }

  function target(c: Identity) {
    const group = groups.get(c.id);
    const best = group?.best ?? Infinity;
    return (
      <div
        key={c.id}
        className={"vlTarget" + (over === c.id ? " vlOver" : "")}
        onDragOver={(event) => {
          if (busy || !event.dataTransfer.types.includes(dragType)) return;
          event.preventDefault();
          event.stopPropagation();
          event.dataTransfer.dropEffect = "move";
          setOver(c.id);
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node))
            setOver("");
        }}
        onDrop={(event) => drop(event, c.id)}
      >
        {group?.photo ? (
          <Photo key={group.photo} src={photo(group.photo)} />
        ) : (
          <CarFront size={22} />
        )}
        <div>
          <b translate="no">{label(c.id)}</b>
          {c.name && c.number && <small>#{c.number}</small>}
          {group && (
            <small>
              <span>Live timing</span> · {group.laps} <span>laps</span>
            </small>
          )}
          {(c.shell_revision ?? 1) > 1 && (
            <small>
              <span>Body shell</span> {c.shell_revision}
            </small>
          )}
          {c.cross_session && <small>Cross-session ReID</small>}
          {!!c.examples && (
            <small>
              {c.examples} <span>training photos</span>
            </small>
          )}
          {isFinite(best) && (
            <small className="vlBest">
              <span>Best lap</span> {seconds(best)} s
            </small>
          )}
        </div>
        <button
          aria-label="Edit identity"
          title="Edit identity"
          disabled={busy}
          onClick={() => edit(c)}
        >
          <Pencil size={14} />
        </button>
        {!!chosen.length && (
          <button
            className="vlAssign"
            disabled={busy || singleOwner === c.id}
            onClick={() => assign(chosen, c.id)}
          >
            Assign
          </button>
        )}
      </div>
    );
  }

  if (!entries.length)
    return (
      <div className="vlTargets vlDirectory">{identities.map(target)}</div>
    );
  return (
    <div className="vlLayout">
      <div className="vlGrid">{entries.map(tile)}</div>
      <div className="vlTargets">{identities.map(target)}</div>
    </div>
  );
}
