import { useResource } from "../useResource";
import { useMemo, useState } from "react";
import { ChevronRight, Play } from "lucide-react";
import { num } from "../format";
import type { Summary, VehicleSummary } from "../analysis/metrics";
import { api } from "../api";
import { vehicleLabel } from "../vehicles/VehicleOptions";
import { compareStints, interrupted, type Stint } from "../vehicles/library";
import Disclosure from "./Disclosure";
import LapVideo, { lapVideoPath } from "./LapVideo";
import "./sessionDashboard.css";

type Entry = Pick<Stint, "id" | "run" | "vehicle_id" | "laps" | "reason" | "review" | "previous_shell"> & {
  name: string;
  vehicle: number | null;
  link?: string;
  summary: Summary;
};
type Board = {
  session_id: string;
  entries: Entry[];
  vehicles: VehicleSummary[];
  run_vehicles: Record<string, VehicleSummary[]>;
  pending: string[];
};

export function StintFlags({ row }: { row: Pick<Stint, "reason" | "previous_shell" | "review"> }) {
  return (
    <>
      {interrupted(row) && <strong>Interrupted</strong>}
      {row.previous_shell && <strong>Previous shell</strong>}
      {row.review && <strong>Check identity</strong>}
    </>
  );
}

function StintLaps({
  row,
  ordinal,
  run,
  session,
  name,
}: {
  row: Entry;
  ordinal: number;
  run: string;
  session: string;
  name: React.ReactNode;
}) {
  const [number, select] = useState<number>();
  const lap = row.laps.find((l) => l.number === number);
  const { best } = row.summary;
  return (
    <div className="dashStint">
      <div className="vlBar">
        <b translate="no">{run}</b>
        <span>
          <span>Stint</span> {ordinal}
        </span>
        <span>
          {row.laps.length} <span>laps</span>
        </span>
        <StintFlags row={row} />
      </div>
      <div className="vlBar">
        {row.laps.map((l) => row.link ? (
          <span key={l.number} className={l.duration === best ? "dashBest" : ""}>
            <span>Lap</span> {l.number} · <b>{num(l.duration)} s</b>
          </span>
        ) : (
          <button
            key={l.number}
            className={l.duration === best ? "dashBest" : ""}
            onClick={() => select(l.number)}
            title="Review lap"
          >
            <Play size={12} aria-hidden />
            <span>Lap</span> {l.number} · <b>{num(l.duration)} s</b>
          </button>
        ))}
      </div>
      {lap && (
        <LapVideo
          path={lapVideoPath(session, row.run, row.id, lap.number)}
          close={() => select(undefined)}
        >
          <span translate="no">
            {name} · {run}
          </span>{" "}
          · <span>Stint</span> {ordinal} · <span>Lap</span> {lap.number} ·{" "}
          {num(lap.duration)} s
        </LapVideo>
      )}
    </div>
  );
}

type Props = {
  session: string;
  history?: Stint[];
  runNames: Record<string, string>;
};

export default function SessionDashboard(props: Props) {
  return <Disclosure className="sessionDashboard" title={<b>Session dashboard</b>}>
    <Standings {...props} />
  </Disclosure>;
}

function Standings({
  session,
  history,
  runNames,
}: Props) {
  const { data: board, error, loading, retry } = useResource(async (signal) => {
    const next = await api<Board>(`/activities/${session}/standings`, { signal });
    if (next.session_id !== session) throw new Error("Session not found.");
    return next;
  }, history);
  if (!loading && error) return <p role="alert">{error.message} <button onClick={retry}>Retry</button></p>;
  if (!board || error) return <p role="status">Working…</p>;
  return <>
    {loading && <p role="status">Working…</p>}
    {board.pending.map((id) => <p key={id} className="actHint">
      <b translate="no">{runNames[id]}</b> · <span>Open this Run to review its timing source. It is excluded from totals.</span>
    </p>)}
    <Totals session={session} runNames={runNames} board={board} />
  </>;
}

/** The stored record of the shown Stints. Without one, only their lap count is known here. */
function record(vehicles: VehicleSummary[], id: string, stints: { row: Entry }[]) {
  const vehicle = vehicles.find((car) => car.vehicle_id === id);
  if (vehicle?.cars.length === stints.length) return vehicle;
  if (stints.length === 1) return stints[0].row.summary;
  return { laps: stints.reduce((total, { row }) => total + row.summary.laps, 0), best: null, average: null };
}

function Totals({ board, runNames, session }: Props & { board: Board }) {
  const { entries } = board;
  const comparison = useMemo(() => compareStints(entries), [entries]);
  const [run, setRun] = useState("");
  const [car, setCar] = useState("");
  const [review, setReview] = useState(false);
  const runs = useMemo(() => new Set(entries.map((e) => e.run)), [entries]);
  const cars = useMemo(
    () => (run || review ? compareStints(entries, run, review) : comparison),
    [comparison, entries, run, review],
  );
  const visible = car ? cars.filter((c) => c.id === car) : cars;
  function name({ name, vehicle }: Entry) {
    if (!vehicle) return name;
    return name ? "#" + vehicle + " · " + name : vehicleLabel(vehicle);
  }
  function reset() {
    setCar("");
    setRun("");
    setReview(false);
  }
  return (
    <div className="dashBody">
      <div className="vlBar">
        <select
          aria-label="Filter by run"
          value={run}
          onChange={(e) => setRun(e.target.value)}
        >
          <option value="">All runs</option>
          {[...runs].map((id) => (
            <option key={id} value={id} translate="no">
              {runNames[id]}
            </option>
          ))}
        </select>
        <select
          aria-label="Compare by car"
          value={car}
          onChange={(e) => setCar(e.target.value)}
        >
          <option value="">All cars</option>
          {car && !comparison.some((group) => group.id === car) && (
            <option disabled value={car}>
              No matching stints
            </option>
          )}
          {comparison.map(({ id, stints }) => (
            <option key={id} value={id} translate="no">
              {name(stints[0].row)}
            </option>
          ))}
        </select>
        <label className="actCheck">
          <input
            type="checkbox"
            checked={review}
            onChange={(e) => setReview(e.target.checked)}
          />
          <span>Check identity or interruption</span>
        </label>
        <button disabled={!run && !car && !review} onClick={reset}>
          Reset
        </button>
        <span role="status">
          {visible.reduce((total, c) => total + c.stints.length, 0)} /{" "}
          {entries.length} <span>Stints</span>
        </span>
      </div>
      {!visible.length && <p>No matching stints</p>}
      {visible.map(({ id, stints }) => {
        const { laps, best, average } = record(run ? board.run_vehicles[run] : board.vehicles, id, stints);
        return <Disclosure
          key={id}
          className="dashCar"
          title={
            <>
              <b>
                <ChevronRight size={16} aria-hidden />
                <span translate="no">{name(stints[0].row)}</span>
              </b>
              <span>
                <small>Stints</small>
                {stints.length}
              </span>
              <span>
                <small>Laps</small>
                {laps}
              </span>
              <span className="dashBest">
                <small>Best lap</small>
                {num(best)}
              </span>
              <span>
                <small>Average lap</small>
                {num(average)}
              </span>
            </>
          }
        >
          {stints.some(({ row }) => !row.link && row.laps.length) && (
            <p className="actHint">
              Choose a lap to review its video. Times are in seconds.
            </p>
          )}
          {stints.map(({ row, ordinal }) => (
            <StintLaps
              key={row.id}
              row={row}
              ordinal={ordinal}
              session={session}
              name={name(stints[0].row)}
              run={runNames[row.run]}
            />
          ))}
        </Disclosure>;
      })}
    </div>
  );
}
