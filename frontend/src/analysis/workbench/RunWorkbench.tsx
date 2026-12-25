import { memo, useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Activity } from "lucide-react";
import { ApiError } from "../../api";
import type { ReplaySource } from "../../activity/model";
import RunReplay from "./RunReplay";
import { num } from "../../format";
import type { ReportOwner } from "../../library/recording";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { displaySpeed, type SpeedUnit } from "../../replay/speedColors";
import { vehicleRows, type Now, type Point, type Row, type RunLap } from "../metrics";
import { useMetrics, useTraces } from "../useMetrics";
import TrackMetrics from "../TrackMetrics";
import { LapPicker, colors } from "./LapPicker";
import AssignmentForm from "../../vehicles/AssignmentForm";
import { useVehicles } from "../../vehicles/useVehicles";
import { vehicleLabel } from "../../vehicles/VehicleOptions";
import LapIdentity from "./LapIdentity";
import { useRunWrite } from "./runWrite";
import "../trackMetrics.css";
import "./runWorkbench.css";

function line(points: Point[], xy: (p: Point) => number[] | null) {
  let first = true;
  return points
    .map((p) => {
      const pos = xy(p);
      if (!pos) {
        first = true;
        return "";
      }
      const cmd = first || p[4] ? "M" : "L";
      first = false;
      return cmd + pos.map((n) => n.toFixed(2)).join(" ");
    })
    .join("");
}

const Comparison = memo(function Comparison({
  owner,
  revision,
  laps,
  unit,
  refresh,
}: {
  owner: ReportOwner;
  revision?: string;
  laps: RunLap[];
  unit: SpeedUnit;
  refresh?: () => void;
}) {
  // Vehicle edits change the legend, never the selected observation or Stint.
  const { data, error, reload } = useTraces(owner, laps, revision);
  if (!laps.length)
    return <p>Select laps to compare their times, paths and speed.</p>;
  if (refresh && error instanceof ApiError && error.response.status === 409)
    return <p role="alert"><span>{error.message}</span> <button onClick={refresh}>Reload</button></p>;
  if (error) return <button onClick={reload}>Retry</button>;
  const best = Math.min(...laps.map((l) => l.duration));
  const end = Math.max(...laps.map((l) => l.duration));
  const ref = data?.[0];
  const compatible =
    ref?.width &&
    data?.every(
      (t) =>
        t.points.length &&
        (data.length === 1 || (!!ref.view && t.view === ref.view)),
    );
  let peak = 0;
  for (const trace of data ?? [])
    for (const p of trace.points) peak = Math.max(peak, p[1] ?? 0);
  return (
    <div className="runCharts">
      <div className="runLegend">
        {laps.map((lap, i) => (
          <div key={lap.id}>
            <i style={{ background: colors[i] }} />
            <span translate="no">{vehicleLabel(lap.label)} · {lap.ordinal}</span>
            <b>{num(lap.duration)} s</b>
            {lap.estimated && <small>Estimated</small>}
            {lap.duration === best ? (
              <small>Best lap</small>
            ) : (
              <small>+{num(lap.duration - best)} s</small>
            )}
          </div>
        ))}
      </div>
      {!data ? (
        <p role="status">Working…</p>
      ) : (
        <>
          {compatible ? (
            <svg
              className="runPath"
              viewBox={`0 0 ${ref.width} ${ref.height}`}
              aria-label="Lap paths"
            >
              {ref.area?.length ? (
                <polygon
                  points={ref.area.join(" ")}
                  fill="none"
                  stroke="currentColor"
                  opacity=".4"
                />
              ) : null}
              {ref.finish?.length ? (
                <polyline
                  points={ref.finish.join(" ")}
                  stroke="currentColor"
                  strokeWidth={3}
                />
              ) : null}
              {data.map((t, i) => (
                <path
                  key={i}
                  d={line(t.points, (p) => [p[2], p[3]])}
                  stroke={colors[i]}
                />
              ))}
            </svg>
          ) : (
            <p>Path comparison requires samples from the same view.</p>
          )}
          {peak > 0 ? (
            <>
              <strong>Speed</strong> · {unit}
              <svg viewBox="0 0 660 192" aria-label="Speed by elapsed time">
                {[0, 0.25, 0.5, 0.75, 1].map((f) => (
                  <g key={f}>
                    <line
                      x1="48"
                      x2="638"
                      y1={160 - 146 * f}
                      y2={160 - 146 * f}
                      stroke="currentColor"
                      opacity=".2"
                    />
                    <text x="40" y={164 - 146 * f} textAnchor="end">
                      {num(displaySpeed(peak * f, unit), 1)}
                    </text>
                    <text x={48 + 590 * f} y="182" textAnchor="middle">
                      {(end * f).toFixed(1)}s
                    </text>
                  </g>
                ))}
                {data.map((t, i) => (
                  <path
                    key={i}
                    d={line(t.points, (p) =>
                      p[1] == null
                        ? null
                        : [48 + (590 * p[0]) / end, 160 - (146 * p[1]) / peak],
                    )}
                    stroke={colors[i]}
                  />
                ))}
              </svg>
            </>
          ) : (
            <p>No speed data</p>
          )}
        </>
      )}
    </div>
  );
});

type Props = {
  owner: ReportOwner;
  /** The tracks and setup that the caller already displays. */
  revision?: string;
  sources?: ReplaySource[];
  title: string;
  /** A camera times this Run now. */
  live?: boolean;
  now?: Now[];
  setup?: boolean;
  focusCapture?: boolean;
  focusBack?: boolean;
  children?: ReactNode;
  confirm?: ReactNode;
  readOnly?: boolean;
  backTo?: string;
  back?: (failed: boolean) => void;
  refresh?: () => void;
  published?: () => void;
  placeLine?: () => void;
};

export default function RunWorkbench(props: Props) {
  const { owner, revision } = props;
  return <LoadedRun key={[owner.sessionId, owner.runId, owner.linkId, revision].join("/")} {...props} />;
}

function LoadedRun(props: Props) {
  const { owner, revision, live, published } = props;
  const loaded = useMetrics(owner, revision, live, published);
  // Another generation of tracks or setup starts a new view, selection and trace set.
  return <RunView key={loaded.revision} {...props} loaded={loaded} />;
}

function RunView({
  owner,
  sources,
  title,
  live = false,
  now,
  children,
  confirm,
  readOnly,
  setup,
  focusCapture,
  focusBack = owner.linkId !== "live",
  backTo = "Back to runs",
  back,
  refresh,
  placeLine,
  loaded: { data, revision, error, reload },
}: Props & { loaded: ReturnType<typeof useMetrics> }) {
  const { unit } = useReplayDisplay();
  const { saving } = useRunWrite();
  const [detail, setDetail] = useState(false);
  const [chosen, select] = useState<string[]>([]);
  const [review, setReview] = useState(false);
  const rows = useMemo(() => (data ? vehicleRows(data) : []), [data]);
  const laps = useMemo(() => {
    const known = new Map(rows.flatMap((row) => row.runLaps).map((lap) => [lap.id, lap]));
    return chosen.flatMap((id) => known.get(id) ?? []);
  }, [rows, chosen]);
  const active = laps.at(-1);
  const timed = owner.linkId === "live";
  const open = live || !!data?.open;
  const vehicles = useVehicles(owner.sessionId, owner.linkId, { version: revision?.split(".")[0], changed: reload });
  const summary = useRef<HTMLElement>(null);
  const showData = !!data && !setup && !focusCapture;
  const canCheck = !readOnly && !open && detail && !!active;
  const selected = useMemo(() => new Map(chosen.map((id, i) => [id, colors[i]])), [chosen]);
  const toggleLap = useCallback(({ id }: RunLap) => select((prev) =>
    prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].slice(0, colors.length)), []);
  function reviewCar() {
    // Another window can have moved this car since the last read.
    if (vehicles.data) vehicles.refresh();
    else vehicles.load();
    setReview(true);
  }
  function refreshCars() {
    vehicles.refresh();
    if (!review) summary.current?.focus();
  }
  const cars = vehicles.data;
  const carStatus = vehicles.error ? <div role="alert" className="banner warn">
    <span>{vehicles.error}</span>
    <button autoFocus disabled={vehicles.busy} onClick={refreshCars}>Reload</button>
  </div> : !cars && vehicles.busy && <span role="status">Loading vehicle library...</span>;
  const openLap = useCallback(({ id }: RunLap) => {
    select([id]);
    setDetail(true);
  }, []);
  const openCar = useCallback(({ runLaps }: Row) => {
    select(runLaps.slice(-1).map((lap) => lap.id));
    setDetail(true);
  }, []);
  return (
    <section className="runWorkbench" aria-label="Run data">
      <header>
        {back && (
          <button className="backToRuns" disabled={saving} onClick={() => back(!!error)} autoFocus={focusBack}>
            <ArrowLeft size={17} />
            {backTo}
          </button>
        )}
        <Activity size={20} />
        <strong translate="no">{title}</strong>
        {saving && !review && <span role="status">Saving…</span>}
        {data && !error && !vehicles.error && confirm}
        {setup && <b>Camera setup</b>}
        {showData && (
          <>
            <button aria-pressed={!detail} onClick={() => setDetail(false)}>
              Overview
            </button>
            <button aria-pressed={detail} onClick={() => setDetail(true)}>
              Lap Analysis
            </button>
            {canCheck && <button aria-haspopup="dialog" disabled={saving} onClick={reviewCar}>
              Review identity
            </button>}
          </>
        )}
        {live && <small>Experimental</small>}
      </header>
      {children}
      {error && (timed ? data && showData && <p role="alert">Cannot read lap data. Retrying…</p> : (
        <div className="banner warn" role="alert">
          <span>{error.message || "Could not open analysis."}</span>
          {refresh && error instanceof ApiError && error.response.status === 409
            ? <button onClick={refresh}>Reload</button>
            : <button onClick={reload}>Retry</button>}
        </div>
      ))}
      {!data && !error && !timed && <p role="status">Working…</p>}
      {data && !open && <>
        {!review && carStatus}
        <details className="vehicleAssignments" onToggle={(e) => { if (e.currentTarget.open) vehicles.load(); }}>
          <summary ref={summary}>Vehicle assignments</summary>
          {cars && <AssignmentForm vehicles={vehicles} data={cars} readOnly={readOnly}
            cars={cars.entries.filter((car) => car.run === owner.runId)} />}
        </details>
      </>}
      {review && canCheck && <LapIdentity lap={active} close={() => setReview(false)}>
        {carStatus}
        {cars && <AssignmentForm key={active.car} vehicles={vehicles} data={cars} single
          cars={cars.entries.filter((car) => car.id === active.car)} />}
      </LapIdentity>}
      {!showData ? null : !detail ? (
        <TrackMetrics metrics={data} rows={rows} unit={unit} now={now} selected={selected} limit={colors.length}
          toggleLap={toggleLap} openLap={openLap} openCar={openCar} reference={chosen[0]} placeLine={placeLine} />
      ) : (
        <div className="runDetails">
          <LapPicker rows={rows} selected={selected} toggle={toggleLap} clear={() => select([])} />
          <Comparison owner={owner} revision={revision} laps={laps} unit={unit}
            refresh={saving ? undefined : refresh ?? reload} />
          {sources && active && <RunReplay owner={owner} lap={active} sources={sources} />}
        </div>
      )}
    </section>
  );
}
