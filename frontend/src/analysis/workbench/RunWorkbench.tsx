import {
  memo, useEffect, useMemo, useState,
  type Dispatch, type ReactNode, type SetStateAction,
} from "react";
import { ArrowLeft, Activity } from "lucide-react";
import { lapStats, lapTime as time } from "../../lapStats";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { displaySpeed, type SpeedUnit } from "../../replay/speedColors";
import {
  loadTrace,
  useRows,
  type Car,
  type Lap,
  type RunSource,
  type Row,
  type Trace,
  type Point,
} from "./runData";
import { currentLaps } from "./runRows";
import "./runWorkbench.css";

const colors = [
  "#51c6ff",
  "#ffab41",
  "#54ce90",
  "#ed74ac",
  "#b39bff",
  "#e86653",
];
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
  rows,
  unit,
}: {
  chosen: Lap[];
  rows: Row[];
  unit: SpeedUnit;
}) {
  const laps = useMemo(() => currentLaps(rows, chosen), [rows, chosen]);
  // Timed traces are addressed by stint. Reassignment only changes the legend.
  const targets = chosen.length && "path" in chosen[0] ? chosen : laps;
  const [data, setData] = useState<Trace[]>();
  const [error, setError] = useState(false);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setError(false);
    setData(undefined);
    Promise.all(targets.map((lap) => loadTrace(lap, c.signal))).then(
      (traces) => {
        if (!c.signal.aborted) setData(traces);
      },
      () => {
        if (!c.signal.aborted) setError(true);
      },
    );
    return () => c.abort();
  }, [targets, attempt]);
  if (!laps.length)
    return <p>Select laps to compare their times, paths and speed.</p>;
  if (error) return <button onClick={() => retry((n) => n + 1)}>Retry</button>;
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
            <span translate="no">{lap.name} · {lap.number}</span>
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

const LapPicker = memo(function LapPicker({
  rows,
  chosen,
  select,
}: {
  rows: Row[];
  chosen: Lap[];
  select: Dispatch<SetStateAction<Lap[]>>;
}) {
  function toggle(lap: Lap) {
    select((prev) =>
      prev.some((x) => x.id === lap.id)
        ? prev.filter((x) => x.id !== lap.id)
        : [...prev, lap],
    );
  }
  return (
    <div className="runLaps">
      <div>
        <span>Compare up to six laps</span>{" "}
        <button onClick={() => select([])}>Clear</button>
      </div>
      {rows.map((row) => (
        <section key={row.id}>
          <strong translate="no">{row.name}</strong>
          {row.laps.map((lap, i) => {
            const selected = chosen.findIndex((x) => x.id === lap.id);
            return (
              <button
                key={lap.id}
                aria-pressed={selected >= 0}
                disabled={selected < 0 && chosen.length >= colors.length}
                onClick={() => toggle(lap)}
              >
                <i style={{ background: colors[selected] }} />
                <span>Lap</span> {i + 1}{" "}
                <b>
                  {lap.estimated ? "≈ " : ""}
                  {time(lap.duration)} s
                </b>
              </button>
            );
          })}
        </section>
      ))}
    </div>
  );
});

type Props = {
  source: RunSource;
  title: string;
  cars?: Car[];
  setup?: boolean;
  focusCapture?: boolean;
  children?: ReactNode;
  back?: () => void;
};

export default function RunWorkbench(props: Props) {
  const { source } = props;
  const key = source.kind === "recording"
    ? "recording/" + source.replay.key
    : `timing/${source.sessionId}/${source.runId}`;
  return <RunView key={key} {...props} />;
}

function RunView({
  source,
  title,
  cars,
  children,
  setup,
  focusCapture,
  back,
}: Props) {
  const { unit } = useReplayDisplay();
  const { rows, error } = useRows(source, !!cars);
  const [detail, setDetail] = useState(false);
  const showData = !setup && !focusCapture;
  const [chosen, select] = useState<Lap[]>([]);
  const overview = showData && !detail ? rows : undefined;
  const summary = useMemo(
    () => overview?.map((row) => ({ row, ...lapStats([row]) })),
    [overview],
  );
  return (
    <section className="runWorkbench" aria-label="Run data">
      <header>
        {back && (
          <button className="backToRuns" onClick={back}>
            <ArrowLeft size={17} />
            {source.kind === "recording" ? "Back to replay" : "Back to runs"}
          </button>
        )}
        <Activity size={20} />
        <strong translate="no">{title}</strong>
        {setup && <b>Camera setup</b>}
        {showData && (
          <>
            <button aria-pressed={!detail} onClick={() => setDetail(false)}>
              Overview
            </button>
            <button aria-pressed={detail} onClick={() => setDetail(true)}>
              Lap Analysis
            </button>
          </>
        )}
        {cars && <small>Experimental</small>}
      </header>
      {children}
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
                          if (lap) select([lap]);
                          setDetail(true);
                        }}
                      >
                        <span translate="no">{row.name}</span>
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
          <Comparison chosen={chosen} rows={rows} unit={unit} />
        </div>
      )}
    </section>
  );
}
