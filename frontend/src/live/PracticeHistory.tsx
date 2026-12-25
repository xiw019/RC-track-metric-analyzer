import Disclosure from "./Disclosure";
import SessionDashboard, { StintFlags } from "./SessionDashboard";
import { CarFront } from "lucide-react";
import { num } from "../format";
import AssignmentForm from "../vehicles/AssignmentForm";
import { useVehicleLibrary, type VehicleLibrary } from "../vehicles/useVehicleLibrary";
import PhotoArchive from "./PhotoArchive";
import { SelectedPhoto } from "../vehicles/VehiclePhoto";
import VehicleBoard from "../vehicles/VehicleBoard";
import { VehicleControls, TrainingControls } from "../vehicles/VehicleControls";
import IdentityForm from "../vehicles/IdentityForm";
import "../vehicles/vehicleLibrary.css";

function StintList({
  library,
  runNames,
}: {
  library: VehicleLibrary;
  runNames: Record<string, string>;
}) {
  const { data, entries, label } = library;
  return entries.map((e, i) => (
    <Disclosure
      key={e.id}
      className="actAssets"
      title={
        <>
          <span translate="no">{runNames[e.run]}</span> · <span>Stint</span>{" "}
          {i + 1} · <span translate="no">{label(e.vehicle_id)}</span> ·{" "}
          {e.laps.length} <span>laps</span>
          <StintFlags row={e} />
        </>
      }
    >
      <div className="actBar">
        {e.laps.map((l) => (
          <span key={l.number}>
            <small>{l.number}</small> <b>{num(l.duration)} s</b>
          </span>
        ))}
      </div>
      {data && <AssignmentForm vehicles={library} data={data} cars={[e]} single />}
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
  const { load, counts, ready, entries, error, busy, refresh, notice } =
    library;
  const warning = error && (
    <div className="vlBar" role="alert">
      <span className="vlError">{error}</span>
      <button disabled={busy} onClick={refresh}>
        Refresh library
      </button>
    </div>
  );
  const loading = !ready && !error && <span>Loading vehicle library...</span>;
  return (
    <section className="practiceHistory vl">
      <Disclosure
        onOpen={load}
        title={
          <>
            <CarFront size={18} />
            <b>Vehicle library</b>
            {counts && (
              <span>
                {counts.cars} <span>cars</span>
                {!!counts.stints && (
                  <>
                    {" "}
                    · {counts.stints} <span>Stints</span>
                  </>
                )}
              </span>
            )}
          </>
        }
      >
        {loading}
        {!!entries.length && (
          <p className="actHint">
            Drag a stint to a car, or select several and choose Assign. All
            their laps move together. Eligible photos train local ReID.
            Suggestions need your approval.
          </p>
        )}
        {ready && <VehicleControls library={library} />}
        {!!entries.length && (
          <>
            <PhotoArchive
              key={entries.filter((row) => row.photo === "saved").length}
              disabled={busy}
            />
            <TrainingControls library={library} />
            <SelectedPhoto library={library} runNames={runNames} />
          </>
        )}
        <IdentityForm library={library} />
        {ready && warning}
        <div role="status" className="vlNotice">
          {notice}
        </div>
        {!!library.identities.length && (
          <VehicleBoard library={library} runNames={runNames} />
        )}
      </Disclosure>
      {!ready && warning}
      {!!counts?.stints && (
        <Disclosure
          className="vlHistory"
          onOpen={load}
          title={
            <>
              <b>Practice history</b> · {counts.stints} <span>Stints</span>
            </>
          }
        >
          {ready && warning}
          {loading}
          <StintList library={library} runNames={runNames} />
        </Disclosure>
      )}
      {!!Object.keys(runNames).length && (
        <SessionDashboard
          session={session}
          history={entries}
          runNames={runNames}
        />
      )}
    </section>
  );
}
