import {
  memo,
  useMemo,
  useState,
  useRef,
  type ReactNode,
  type CSSProperties,
} from "react";
import {
  ChartNoAxesCombined,
  Flag,
  PanelsTopLeft,
  ChevronsUpDown,
  Download,
} from "lucide-react";
import type { Lap, Result, ResultCar, BirdProjection } from "../types";
import { carColor, frameRange } from "./paths";
import { accelerationText, displaySpeed, speedCeiling } from "./speedColors";
import { useReplayDisplay } from "./ReplayDisplay";
import { fastest, lapTable } from "./records";
import { seconds, sectorStart, signed } from "./chrono";
import { estimateGaps, type Estimate } from "./estimatedPath";
import { metricTrace, playbackSection } from "./metricTrace";
import MetricMap from "./MetricMap";
import { generateCircuit } from "./circuitLayer";
import MetricDivider from "./MetricDivider";
import "./track-metric.css";

type Props = {
  children: ReactNode;
  result: Result;
  view: BirdProjection;
  car: ResultCar;
  frame: number;
  fps: number;
  lap?: Lap;
  selected?: Lap;
  seek: (frame: number) => void;
  onCar: (id: number) => void;
  onLap: (id: number, lap: Lap) => void;
  onInspect: (lap: Lap, elapsed: number) => void;
  onFinish: () => void;
  locked: boolean;
};

function exportLaps(cars: ResultCar[], fps: number) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([lapTable(cars, fps)], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "laps.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function Telemetry({
  car,
  frame,
  max,
  seek,
  reset,
  download,
}: {
  car: ResultCar;
  frame: number;
  max: number | null;
  seek: Props["seek"];
  reset: () => void;
  download: () => void;
}) {
  const { unit, mode, changeDisplay } = useReplayDisplay(),
    rows = car.samples;
  const row = frameRange(rows, frame, frame)[0],
    live = row?.observed ? row : null;
  const speed = (v?: number | null) => displaySpeed(v, unit)?.toFixed(1) ?? "—";
  const first = rows[0]?.frame ?? 0,
    span = Math.max(1, (rows.at(-1)?.frame ?? 0) - first);
  const graph = useMemo(() => {
    let path = "",
      join = false;
    const step = Math.max(1, Math.ceil(rows.length / 420));
    for (let i = 0; i < rows.length; i++) {
      const sample = rows[i];
      if (
        sample.state === "corrected" ||
        rows[i - 1]?.frame !== sample.frame - 1
      )
        join = false;
      if (!sample.observed || sample.speed == null || !max) {
        join = false;
        continue;
      }
      if (i % step) continue;
      path +=
        (join ? "L" : "M") +
        (((sample.frame - first) / span) * 240).toFixed(1) +
        " " +
        (39 - (sample.speed / max) * 37).toFixed(1);
      join = true;
    }
    return path;
  }, [rows, first, span, max]);
  const x = ((frame - first) / span) * 240;
  return (
    <div
      className="tm-strip"
      style={{ "--ink": carColor(car.id) } as CSSProperties}
    >
      <div>
        <small>Selected car</small>
        <strong title={car.name}>{car.name}</strong>
      </div>
      <div>
        <small>Speed</small>
        <button
          type="button"
          title="Change speed units"
          onClick={() =>
            changeDisplay({ unit: unit === "mph" ? "km/h" : "mph", mode })
          }
        >
          <strong>{speed(live?.speed)}</strong> {unit}
          <ChevronsUpDown size={13} />
        </button>
      </div>
      <svg
        viewBox="0 0 240 42"
        preserveAspectRatio="none"
        aria-label="Speed across the session"
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          seek(first + Math.round(((e.clientX - r.left) / r.width) * span));
        }}
      >
        <path d={graph} fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d={"M" + x + " 0v42"} stroke="white" />
      </svg>
      {[
        ["Top speed", speed(car.stats.top_speed), unit],
        ["Average", speed(car.stats.average_speed), unit],
        ["Acceleration", accelerationText(live?.accel), "m/s²"],
        ["G meter", live?.g_total?.toFixed(2) ?? "—", "g"],
        ["Distance", car.stats.measured_distance?.toFixed(1) ?? "—", "m"],
        ["Best lap", seconds(car.stats.best_lap_time), "s"],
      ].map(([label, value, u]) => (
        <div key={label}>
          <small>{label}</small>
          <strong>{value}</strong> {u}
        </div>
      ))}
      <button type="button" onClick={reset} title="Reset layout">
        <PanelsTopLeft size={17} />
      </button>
      <button type="button" onClick={download} title="Export laps as CSV">
        <Download size={17} />
      </button>
    </div>
  );
}

const Summary = memo(function Summary({
  result,
  car,
  active,
  onLap,
  onCar,
  onInspect,
  onFinish,
  locked,
}: Pick<
  Props,
  "result" | "car" | "onLap" | "onCar" | "onInspect" | "locked"
> & { active?: Lap; onFinish?: Props["onFinish"] }) {
  const { cars, chrono } = result;
  const { rows, best, range, groups } = useMemo(() => {
    const rows = cars.flatMap((c) => c.laps.map((l) => ({ c, l })));
    let best = Infinity,
      slow = 0;
    const groups = cars.map((c) => {
      let lo = Infinity,
        hi = 0;
      for (const l of c.laps) {
        lo = Math.min(lo, l.lap_time);
        hi = Math.max(hi, l.lap_time);
      }
      best = Math.min(best, lo);
      slow = Math.max(slow, hi);
      return { c, lo, hi };
    });
    return { rows, best, range: slow - best || 1, groups };
  }, [cars]);
  const data = chrono?.cars[car.id],
    score = data?.stats?.consistency;
  const pos = (time: number) => 5 + (90 * (time - best)) / range + "%";
  return (
    <div className="tm-summary">
      <section>
        <h3>
          <Flag size={15} />
          Laps <small>{rows.length}</small>
          <span>Select a lap to play</span>
        </h3>
        <div className="tm-table">
          {!rows.length ? (
            <button type="button" disabled={locked} onClick={onFinish}>
              Check the finish line
            </button>
          ) : (
            <table>
              <thead>
                <tr>
                  {["Car", "Lap", "S1", "S2", "S3", "Lap time", "Gap"].map(
                    (s) => (
                      <th key={s}>{s}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {rows.map(({ c, l }) => (
                  <tr
                    key={c.id + ":" + l.lap_number}
                    aria-current={active === l}
                    style={{ "--ink": carColor(c.id) } as CSSProperties}
                    onClick={() => onLap(c.id, l)}
                  >
                    <td>
                      <button
                        type="button"
                        title={c.name + ", lap " + l.lap_number}
                      >
                        <i />
                        {c.name}
                      </button>
                    </td>
                    <td>{l.lap_number}</td>
                    {[0, 1, 2].map((i) => (
                      <td key={i}>
                        {seconds(
                          chrono?.cars[c.id]?.laps[l.lap_number]?.sectors[i],
                        )}
                      </td>
                    ))}
                    <td>
                      <b>{seconds(l.lap_time)}</b>
                      {l.estimated ? " Est." : ""}
                    </td>
                    <td>
                      {l.lap_time === best ? (
                        <em>Best</em>
                      ) : (
                        signed(l.lap_time - best)
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
      <section>
        <h3>
          <ChartNoAxesCombined size={15} />
          Consistency
          <span>
            {score == null
              ? "Needs 3 clean laps"
              : score.toFixed(1) + "% score"}
          </span>
        </h3>
        <div className="tm-analysis">
          <div className="tm-totals">
            {[
              ["Best lap", seconds(fastest(car)?.lap_time)],
              ["Clean average", seconds(data?.stats?.average)],
              ["Ideal lap", seconds(data?.ideal?.time)],
            ].map(([label, value]) => (
              <div key={label}>
                {label}
                <b>{value}</b>
              </div>
            ))}
          </div>
          <div className="tm-dots">
            {groups.map(({ c, lo, hi }) => (
              <button
                type="button"
                key={c.id}
                onClick={() => onCar(c.id)}
                style={{ "--ink": carColor(c.id) } as CSSProperties}
              >
                <strong title={c.name}>
                  <i />
                  {c.name}
                </strong>
                <span>
                  {c.laps.map((l, i) => (
                    <i
                      key={l.lap_number}
                      title={
                        "Lap " +
                        l.lap_number +
                        " · " +
                        seconds(l.lap_time) +
                        " s"
                      }
                      className={
                        chrono?.cars[c.id]?.stats?.clean[i] === false
                          ? "tm-out"
                          : ""
                      }
                      style={{ left: pos(l.lap_time) }}
                    />
                  ))}
                </span>
                {c.laps.length > 1
                  ? "Spread " + seconds(hi - lo) + " s"
                  : c.laps.length
                    ? "1 lap"
                    : "No laps"}
              </button>
            ))}
          </div>
          <div className="tm-sectors">
            {data?.ideal?.sectors.map((s, i) => {
              const lap = car.laps.find((l) => l.lap_number === s.lap),
                trace = data.laps[s.lap];
              return (
                <button
                  key={i}
                  type="button"
                  disabled={!lap || !trace}
                  title={"Review sector " + (i + 1)}
                  onClick={() =>
                    lap && trace && onInspect(lap, sectorStart(trace, i))
                  }
                >
                  S{i + 1} <b>{seconds(s.time)}</b> L{s.lap}
                </button>
              );
            })}
          </div>
          <small>
            Amber rings mark excluded laps. Select a sector to review it.
          </small>
        </div>
      </section>
    </div>
  );
});

function useMapTrace(
  car: ResultCar,
  fps: number,
  gaps: Estimate[] | undefined,
  bounds?: Pick<Lap, "start_frame" | "end_frame">,
) {
  const { start_frame, end_frame } = bounds ?? {};
  return useMemo(() => {
    const range =
      start_frame !== undefined && end_frame !== undefined
        ? { start_frame, end_frame }
        : undefined;
    const points = metricTrace(car.samples, fps, range);
    const segments = range
      ? gaps?.filter(
          (g) => g.start >= range.start_frame && g.end <= range.end_frame,
        )
      : gaps;
    return { points, segments: segments ?? [] };
  }, [car.samples, fps, gaps, start_frame, end_frame]);
}

export default function TrackMetric(props: Props) {
  const {
    children,
    result,
    view,
    car,
    frame,
    fps,
    lap,
    selected,
    seek,
    onCar,
  } = props;
  const desk = useRef<HTMLDivElement>(null),
    [reset, setReset] = useState(0);
  const [photo, setPhoto] = useState<HTMLImageElement>();
  const outer = result.calibration?.drive_mask?.outer;
  const circuit = useMemo(
    () => generateCircuit(view, outer, photo),
    [view, outer, photo],
  );
  const max = useMemo(() => speedCeiling(result.cars), [result.cars]);
  const estimates = useMemo(
    () =>
      new Map(
        result.cars.map((c) => [
          c.id,
          estimateGaps(c.samples, fps, c.stats.top_speed, view.ppm),
        ]),
      ),
    [result.cars, fps, view.ppm],
  );
  const current = playbackSection(car, frame, selected);
  const gaps = estimates.get(car.id);
  const braking = useMapTrace(car, fps, gaps, current.bounds);
  const speed = useMapTrace(car, fps, gaps, lap);
  const map = {
    estimates,
    view,
    cars: result.cars,
    car,
    frame,
    fps,
    max,
    seek,
    onCar,
    reset,
  };
  return (
    <div className="tm">
      <Telemetry
        {...{ car, frame, max, seek }}
        reset={() => {
          desk.current?.removeAttribute("style");
          setReset((r) => r + 1);
        }}
        download={() => exportLaps(result.cars, fps)}
      />
      <div className="tm-desk" ref={desk}>
        {children}
        <MetricDivider kind="camera" />
        <Summary
          result={result}
          car={car}
          active={current.lap}
          onLap={props.onLap}
          onCar={onCar}
          onInspect={props.onInspect}
          locked={props.locked}
          onFinish={
            result.cars.some((c) => c.laps.length) ? undefined : props.onFinish
          }
        />
        <MetricDivider kind="maps" />
        <div className="tm-maps">
          <MetricMap
            {...map}
            {...braking}
            brake
            lap={current.lap}
            onPhoto={setPhoto}
          />
          <MetricDivider kind="split" />
          <MetricMap
            {...map}
            {...speed}
            brake={false}
            lap={lap}
            best={!selected}
            circuit={circuit}
          />
        </div>
      </div>
    </div>
  );
}
