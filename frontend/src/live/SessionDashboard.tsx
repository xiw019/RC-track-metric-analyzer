import { useEffect, useMemo, useState } from "react";
import { ChevronRight, Play } from "lucide-react";
import { lapStats, lapTime } from "../lapStats";
import { api } from "../api";
import { tr } from "../locale/Language";
import { compareStints, interrupted, type Stint } from "./vehicleChanges";
import Disclosure from "./Disclosure";
import LapVideo, { lapVideoPath } from "./LapVideo";
import "./sessionDashboard.css";

type Entry = Pick<Stint, "id" | "run" | "vehicle_id" | "laps" | "reason" | "review" | "previous_shell"> & {
  name: string;
  vehicle: number | null;
  link?: string;
};
type Board = { session_id: string; entries: Entry[]; pending: string[]; damaged_names: string[] };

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
  name: string;
}) {
  const [number, select] = useState<number>();
  const lap = row.laps.find((l) => l.number === number);
  const { best } = lapStats([row]);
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
            <span>Lap</span> {l.number} · <b>{lapTime(l.duration)} s</b>
          </span>
        ) : (
          <button
            key={l.number}
            className={l.duration === best ? "dashBest" : ""}
            onClick={() => select(l.number)}
            title="Review lap"
          >
            <Play size={12} aria-hidden />
            <span>Lap</span> {l.number} · <b>{lapTime(l.duration)} s</b>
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
          {lapTime(lap.duration)} s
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
  const [board, setBoard] = useState<Board>();
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<Board>(`/activities/${session}/standings`, { signal }).then((next) => {
      if (next.session_id !== session) throw new Error("Run not found.");
      if (!signal.aborted) {
        setBoard(next);
        setError("");
      }
    }).catch((e) => { if (!signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [session, history, attempt]);
  if (error) return <p role="alert">{error} <button onClick={() => retry(attempt + 1)}>Retry</button></p>;
  if (!board) return <p role="status">Working…</p>;
  return <>
    {board.damaged_names.map((id) => <p key={id} role="status" className="actHint">
      <b translate="no">{runNames[id]}</b> · <span>Some recording names could not be read. Lap times are unchanged.</span>
    </p>)}
    {board.pending.map((id) => <p key={id} className="actHint">
      <b translate="no">{runNames[id]}</b> · <span>Open this Run to review its timing source. It is excluded from totals.</span>
    </p>)}
    <Totals session={session} runNames={runNames} entries={board.entries} />
  </>;
}

function Totals({ entries, runNames, session }: Props & { entries: Entry[] }) {
  const comparison = useMemo(() => compareStints(entries), [entries]);
  const groups = useMemo(() => new Map(entries.map((row) => [row.vehicle_id, row])), [entries]);
  const [run, setRun] = useState("");
  const [car, setCar] = useState("");
  const [review, setReview] = useState(false);
  const runs = useMemo(() => new Set(entries.map((e) => e.run)), [entries]);
  const cars = useMemo(
    () => (run || review ? compareStints(entries, run, review) : comparison),
    [comparison, entries, run, review],
  );
  const visible = car ? cars.filter((c) => c.id === car) : cars;
  const name = (id: string) => {
    const identity = groups.get(id);
    if (!identity) return "";
    if (!identity.vehicle) return identity.name;
    return identity.name ? "#" + identity.vehicle + " · " + identity.name : tr("Car") + " " + identity.vehicle;
  };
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
          {car && !groups.has(car) && (
            <option disabled value={car}>
              No matching stints
            </option>
          )}
          {comparison.map(({ id }) => (
            <option key={id} value={id} translate="no">
              {name(id)}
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
      {visible.map(({ id, stints, laps, best, average }) => (
        <Disclosure
          key={id}
          className="dashCar"
          title={
            <>
              <b>
                <ChevronRight size={16} aria-hidden />
                <span translate="no">{name(id)}</span>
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
                {lapTime(best)}
              </span>
              <span>
                <small>Average lap</small>
                {lapTime(average)}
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
              name={name(id)}
              run={runNames[row.run]}
            />
          ))}
        </Disclosure>
      ))}
    </div>
  );
}
