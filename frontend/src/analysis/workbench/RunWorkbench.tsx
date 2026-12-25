import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Activity } from "lucide-react";
import { ApiError } from "../../api";
import type { ReplaySource } from "../../activity/model";
import RunReplay from "./RunReplay";
import type { ReportOwner } from "../../library/recording";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { vehicleRows, type Now, type Row, type RunLap } from "../metrics";
import { useMetrics } from "../useMetrics";
import TrackMetrics from "../TrackMetrics";
import LapComparison from "./LapComparison";
import { LapPicker, colors } from "./LapPicker";
import AssignmentForm from "../../vehicles/AssignmentForm";
import { useVehicles } from "../../vehicles/useVehicles";
import LapIdentity from "./LapIdentity";
import { useRunWrite } from "./runWrite";
import "../trackMetrics.css";
import "./runWorkbench.css";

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
          <LapComparison rows={rows} owner={owner} revision={revision} laps={laps} unit={unit}
            refresh={saving ? undefined : refresh ?? reload} />
          {sources && active && <RunReplay owner={owner} lap={active} sources={sources} />}
        </div>
      )}
    </section>
  );
}
