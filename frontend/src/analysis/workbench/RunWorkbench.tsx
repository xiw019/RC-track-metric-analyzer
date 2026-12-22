import { memo, useEffect, useState, type ReactNode } from "react";
import { ArrowLeft, Activity } from "lucide-react";
import { useReplayDisplay } from "../../replay/ReplayDisplay";
import { displaySpeed, type SpeedUnit } from "../../replay/speedColors";
import {
  loadTrace,
  useRows,
  type Car,
  type Lap,
  type Replay,
  type Trace,
  type Point,
} from "./runData";
import "./runWorkbench.css";

const colors = [
  "#51c6ff",
  "#ffab41",
  "#54ce90",
  "#ed74ac",
  "#b39bff",
  "#e86653",
];
const time = (s?: number | null) => (s == null ? "—" : s.toFixed(3));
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
  laps,
  replay,
  unit,
}: {
  laps: Lap[];
  replay?: Replay;
  unit: SpeedUnit;
}) {
  const [data, setData] = useState<Trace[]>();
  const [error, setError] = useState(false);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setError(false);
    setData(undefined);
    Promise.all(laps.map((l) => loadTrace(l, c.signal, replay))).then(
      (traces) => {
        if (!c.signal.aborted) setData(traces);
      },
      () => {
        if (!c.signal.aborted) setError(true);
      },
    );
    return () => c.abort();
  }, [laps, replay, attempt]);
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
            <span translate="no">{lap.label}</span>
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
  base: string;
  title: string;
  replay?: Replay;
  cars?: Car[];
  setup?: boolean;
  paused?: boolean;
  children?: ReactNode;
  back?: () => void;
};

export default function RunWorkbench({
  base,
  title,
  replay,
  cars,
  children,
  setup,
  paused,
  back,
}: Props) {
  const { unit } = useReplayDisplay();
  const { rows, error, interrupted } = useRows(base, !!cars, replay);
  const [detail, setDetail] = useState(false);
  const [chosen, select] = useState<Lap[]>([]);
  function toggle(lap: Lap) {
    select((prev) =>
      prev.some((x) => x.id === lap.id)
        ? prev.filter((x) => x.id !== lap.id)
        : [...prev, lap],
    );
  }
  return (
    <section className="runWorkbench" aria-label="Run data">
      <header>
        {back && (
          <button className="backToRuns" onClick={back}>
            <ArrowLeft size={17} />
            {replay ? "Back to replay" : "Back to runs"}
          </button>
        )}
        <Activity size={20} />
        <strong translate="no">{title}</strong>
        {setup ? (
          <b>Camera setup</b>
        ) : (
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
      {interrupted && (
        <p role="status">
          This Run was interrupted. Only saved measurements are shown.
        </p>
      )}
      {error && <p role="alert">Cannot read lap data. Retrying…</p>}
      {setup ? null : !detail ? (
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
              {rows.map((row) => {
                const car = cars?.find((x) => x.id === row.id);
                const laps = row.laps;
                const best = laps.reduce(
                  (a, b) => Math.min(a, b.duration),
                  Infinity,
                );
                const avg =
                  laps.reduce((a, b) => a + b.duration, 0) / laps.length;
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
                      {cars && !car && !paused && <small>Off track</small>}
                      {(car?.review || row.review) && (
                        <small>Check identity</small>
                      )}
                      {row.interrupted && <small>Timing gap</small>}
                    </td>
                    <td>{laps.length}</td>
                    {cars && (
                      <>
                        <td>
                          {car?.reverse ? (
                            <small>
                              Reverse crossing. Check driving direction.
                            </small>
                          ) : car && car.current == null && !paused ? (
                            <small>Awaiting a valid crossing</small>
                          ) : (
                            time(car?.current)
                          )}
                        </td>
                        <td>{speed(car?.speed, unit)}</td>
                      </>
                    )}
                    <td>{time(laps.at(-1)?.duration)}</td>
                    <td className="runBest">
                      {time(laps.length ? best : null)}
                    </td>
                    <td>{time(laps.length ? avg : null)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {!rows.length && (
            <p>{cars ? "Waiting for cars…" : "No timed cars"}</p>
          )}
        </div>
      ) : (
        <div className="runDetails">
          <div className="runLaps">
            <div>
              <span>Compare up to six laps</span>{" "}
              <button onClick={() => select([])}>Clear</button>
            </div>
            {rows.map((row) => (
              <section key={row.id}>
                <strong translate="no">{row.name}</strong>
                {row.review && <small>Check identity</small>}
                {row.interrupted && <small>Timing gap</small>}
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
          <Comparison laps={chosen} replay={replay} unit={unit} />
        </div>
      )}
    </section>
  );
}
