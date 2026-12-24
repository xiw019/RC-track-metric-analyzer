import { vehicleLabel } from "../../VehicleOptions";
import { memo, useMemo, useState, type ReactNode } from "react";
import { ArrowLeft, Activity } from "lucide-react";
import { ApiError } from "../../api";
import type { ReplaySource } from "../../activity/model";
import RunReplay from "./RunReplay";
import { lapStats, seconds as time } from "../../lapStats";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { displaySpeed, type SpeedUnit } from "../../replay/speedColors";
import {
  useTraces,
  useRows,
  type Car,
  type Lap,
  type RunSource,
  type Point,
} from "./runData";
import { LapPicker, colors } from "./LapPicker";
import { currentLaps } from "./runRows";
import { useRecordedVehicles } from "./RecordingAssignments";
import { LapIdentity, StintReview } from "./LapIdentity";
import { useRunWrite } from "./runWrite";
import "./runWorkbench.css";

const speed = (kmh: number | undefined, unit: SpeedUnit) =>
  displaySpeed(kmh, unit)?.toFixed(1) ?? "—";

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
  chosen,
  laps,
  unit,
  refresh,
}: {
  chosen: Lap[];
  laps: Lap[];
  unit: SpeedUnit;
  refresh?: () => void;
}) {
  // Vehicle edits change the legend, never the selected observation or Stint.
  const { data, error, reload } = useTraces(chosen);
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
            <span translate="no">{vehicleLabel(lap.label)} · {lap.number}</span>
            <b>{time(lap.duration)} s</b>
            {lap.estimated && <small>Estimated</small>}
            {lap.duration === best ? (
              <small>Best lap</small>
            ) : (
              <small>+{time(lap.duration - best)} s</small>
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
                      {speed(peak * f, unit)}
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
  source: RunSource;
  sources?: ReplaySource[];
  title: string;
  cars?: Car[];
  setup?: boolean;
  focusCapture?: boolean;
  focusBack?: boolean;
  children?: ReactNode;
  confirm?: ReactNode;
  readOnly?: boolean;
  back?: () => void;
  refresh?: () => void;
};

export default function RunWorkbench(props: Props) {
  const { source } = props;
  const key = source.kind === "timing"
    ? `timing/${source.sessionId}/${source.runId}`
    : [source.kind === "recording" ? source.replay.key : source.linkId, source.replay?.tracks].join("/");
  return <RunView key={key} {...props} />;
}

function RunView({
  source,
  sources,
  title,
  cars,
  children,
  confirm,
  readOnly,
  setup,
  focusCapture,
  focusBack = source.kind !== "timing",
  back,
  refresh,
}: Props) {
  const { unit } = useReplayDisplay();
  const { saving } = useRunWrite();
  const [detail, setDetail] = useState(false);
  const [chosen, select] = useState<Lap[]>([]);
  const [review, setReview] = useState(false);
  const active = chosen.at(-1);
  const replay = source.kind === "timing" ? undefined : source.replay;
  const track = review && active && "replay" in active ? active.car : undefined;
  const { assigned, panel, editor, known, failed } = useRecordedVehicles(replay, readOnly, track);
  const { rows, error, ready, regroup } = useRows(source, !!cars, assigned);
  const showData = known && !setup && !focusCapture && (source.kind !== "report" || !!source.replay);
  const laps = useMemo(() => currentLaps(rows, chosen), [rows, chosen]);
  const canCheck = !readOnly && detail && !!active && (source.kind === "timing" ? !!regroup : !!panel);
  const overview = showData && !detail ? rows : undefined;
  const summary = useMemo(
    () => overview?.map((row) => ({ row, ...lapStats([row]) })),
    [overview],
  );
  return (
    <section className="runWorkbench" aria-label="Run data">
      <header>
        {back && (
          <button className="backToRuns" disabled={saving} onClick={back} autoFocus={focusBack}>
            <ArrowLeft size={17} />
            {source.kind === "recording" ? "Back to replay" : "Back to runs"}
          </button>
        )}
        <Activity size={20} />
        <strong translate="no">{title}</strong>
        {saving && !review && <span role="status">Saving…</span>}
        {known && !failed && ready && confirm}
        {setup && <b>Camera setup</b>}
        {showData && (
          <>
            <button aria-pressed={!detail} onClick={() => setDetail(false)}>
              Overview
            </button>
            <button aria-pressed={detail} onClick={() => setDetail(true)}>
              Lap Analysis
            </button>
            {canCheck && <button aria-haspopup="dialog" disabled={saving} onClick={() => setReview(true)}>
              Review identity
            </button>}
          </>
        )}
        {cars && <small>Experimental</small>}
      </header>
      {children}
      {panel}
      {review && canCheck && <LapIdentity lap={laps[laps.length - 1]} close={() => setReview(false)}>
        {source.kind === "timing" && "stint" in active && regroup
          ? <StintReview {...source} stint={active.stint} regroup={regroup} />
          : editor}
      </LapIdentity>}
      {error && showData && <p role="alert">Cannot read lap data. Retrying…</p>}
      {!showData ? null : summary ? (
        <div className="runSummary">
          <table>
            <thead>
              <tr>
                <th>Car</th>
                <th>Laps</th>
                {cars && (
                  <>
                    <th>Current lap</th>
                    <th>
                      <span>Speed</span> · {unit}
                    </th>
                  </>
                )}
                <th>Last lap</th>
                <th>Best lap</th>
                <th>Average lap</th>
              </tr>
            </thead>
            <tbody>
              {summary.map(({ row, best, average }) => {
                const car = cars?.find((x) => x.id === row.id);
                const laps = row.laps;
                return (
                  <tr key={row.id}>
                    <td>
                      <button
                        onClick={() => {
                          const lap = laps.at(-1);
                          select(lap ? [lap] : []);
                          setDetail(true);
                        }}
                      >
                        <span translate="no">{vehicleLabel(row.label)}</span>
                      </button>
                      {cars && !car && <small>Off track</small>}
                      {car?.review && <small>Check identity</small>}
                    </td>
                    <td>{laps.length}</td>
                    {cars && (
                      <>
                        <td>{time(car?.current)}</td>
                        <td>{speed(car?.speed, unit)}</td>
                      </>
                    )}
                    <td>{time(laps.at(-1)?.duration)}</td>
                    <td className="runBest">{time(best)}</td>
                    <td>{time(average)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {!rows.length && !cars && <p>No timed cars</p>}
        </div>
      ) : (
        <div className="runDetails">
          <LapPicker rows={rows} chosen={chosen} select={select} />
          <Comparison chosen={chosen} laps={laps} unit={unit} refresh={saving ? undefined : refresh} />
          {sources && active && <RunReplay source={source} lap={active} sources={sources} />}
        </div>
      )}
    </section>
  );
}
