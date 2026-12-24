import { seconds } from "../lapStats";
import { VehicleOptions } from "../VehicleOptions";
import type { Stint } from "./vehicleChanges";
import type { VehicleLibrary } from "./useVehicleLibrary";

export default function StintEditor({
  library,
  row: e,
  compact,
}: {
  library: VehicleLibrary;
  row: Stint;
  compact?: boolean;
}) {
  const { identities, assign, busy } = library;
  return (
    <div className="actBar">
      <label>
        <span>Assign car</span>{" "}
        <select
          autoFocus={compact}
          aria-label="Assign car"
          disabled={busy || !e.reason}
          value={e.vehicle_id}
          onChange={(ev) => assign([e], ev.target.value || null)}
        >
          <VehicleOptions cars={identities} />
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
      {!compact && e.laps.map((l) => (
        <span key={l.number}>
          <small>{l.number}</small> <b>{seconds(l.duration)} s</b>
        </span>
      ))}
    </div>
  );
}
