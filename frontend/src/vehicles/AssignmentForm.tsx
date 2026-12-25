import { useState } from "react";
import { confirmations, moves, undos, type Car, type Directory } from "./library";
import { matchesRevisions, useAssignmentSelection } from "./selection";
import type { Vehicles } from "./useVehicles";
import { vehicleLabel, vehicleNameInput, VehiclePicker } from "./VehicleOptions";
import "./vehicleLibrary.css";

type Props = {
  vehicles: Pick<Vehicles, "submit" | "busy" | "error">;
  data: Directory;
  /** The cars to choose from. */
  cars: Car[];
  /** Edit one given car instead of a selection. */
  single?: boolean;
  readOnly?: boolean;
};

function CarName({ car, ordinal }: { car: Car; ordinal: number }) {
  if (car.name) return <span translate="no">#{car.id.split("/").at(-1)} · {car.name}</span>;
  return <span><span>Stint</span> {ordinal} · {car.laps?.length ?? 0} <span>laps</span></span>;
}

export default function AssignmentForm({ vehicles, data, cars, single = false, readOnly }: Props) {
  // The lap dialog can edit a car that is selected here. The selection keeps the revisions that the driver saw.
  const { selected: revisions, chosen, pick, toggle } = useAssignmentSelection(cars);
  const [choice, choose] = useState<string>();
  const [name, edit] = useState("");
  const { submit, busy, error } = vehicles;
  const { identities } = data;
  const stale = !matchesRevisions(chosen, revisions);
  const selected = single ? cars : stale ? [] : chosen;
  const byId = new Map(identities.map((vehicle) => [vehicle.id, vehicle]));
  // A single car starts from its own vehicle. A selection has no common one.
  const picked = choice ?? (single ? cars[0]?.vehicle_id : undefined) ?? "";
  const create = picked === "new";
  const target = create || byId.has(picked) ? picked : "";
  const joined = single ? cars[0]?.track_count ?? 1 : 1;

  async function save(changes: ReturnType<typeof moves>, newName?: string) {
    const saved = await submit(changes, newName);
    if (!saved) return;
    pick(saved.filter((car) => revisions.has(car.id)));
    if (create) edit("");
    if (single) choose(undefined);
    else if (create) choose(saved.find((car) => car.id === changes[0].car)?.vehicle_id ?? undefined);
  }

  return <fieldset className="assignmentForm" disabled={readOnly || busy || !!error || cars.every((car) => car.on_track)}>
    <legend>{single ? "All laps of this car move together." : "Select cars"}</legend>
    {single && !cars.length && <p role="alert">This car is no longer available.</p>}
    <small>Vehicle assignments are saved immediately.</small>
    {cars.map((car) => (
      <label key={car.id}>
        {!single && <input type="checkbox" checked={revisions.has(car.id)} onChange={() => toggle(car)} />}
        <CarName car={car} ordinal={data.entries.indexOf(car) + 1} /> →
        {car.vehicle_id ? <b translate="no">{vehicleLabel(byId.get(car.vehicle_id))}</b> : <span>Unassigned</span>}
      </label>
    ))}
    {joined > 1 && <small><span>Joined tracks</span> · {joined}</small>}
    {stale && <div role="alert" className="actBar">
      <span>Selected assignments changed. Check the cars above.</span>
      <button onClick={() => pick(chosen)}>Use current assignments</button>
    </div>}
    <div className="actBar">
      <VehiclePicker mode="choose" cars={identities} value={target} select={choose} />
      {create && <input {...vehicleNameInput} value={name} onChange={(e) => edit(e.target.value)} />}
      <button disabled={!target || !moves(selected, target).length}
        onClick={() => save(moves(selected, target), (create && name.trim()) || undefined)}>Assign</button>
      {selected.some((car) => car.review && car.vehicle_id) &&
        <button onClick={() => save(confirmations(selected))}>Confirm car</button>}
      {data.can_clear && <button disabled={!moves(selected, null).length}
        onClick={() => save(moves(selected, null))}>Clear assignment</button>}
      <button disabled={!selected.length || !selected.every((car) => car.can_undo)}
        onClick={() => save(undos(selected))}>Undo</button>
    </div>
  </fieldset>;
}
