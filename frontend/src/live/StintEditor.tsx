import { seconds } from "../lapStats";
import { VehiclePicker } from "../VehicleOptions";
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
        <VehiclePicker mode="assign" cars={identities} value={e.vehicle_id}
          autoFocus={compact} disabled={busy || !e.reason}
          select={(id) => assign([e], id || null)} />
      </label>
      {e.review && (
        <button
          disabled={busy || !e.reason}
          onClick={() => assign([e], e.vehicle_id, true)}
        >
          Confirm car
        </button>
      )}
      {e.track_count > 1 && (
        <small>
          <span>Joined tracks</span> · {e.track_count}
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
