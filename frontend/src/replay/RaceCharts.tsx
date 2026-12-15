import { useReplayDisplay } from "./ReplayDisplay";
import { displaySpeed, type SpeedUnit } from "./speedColors";
import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, MouseEvent } from "react";
import { Activity, ChevronDown, Route, Ruler } from "lucide-react";
import type { Lap, ResultCar, Sample } from "../types";
import { bySamples, frameRange } from "./paths";
import "./race-charts.css";

const hasWorld = bySamples((rows) => rows.some((s) => s.world != null));

type Props = {
  car: ResultCar;
  frame: number;
  fps: number;
  seek: (frame: number) => void;
  lap?: Lap;
  onLap?: (lap?: Lap) => void;
  onCalibrate?: () => void;
};

type Dot = {
  f: number;
  x: number;
  y: number;
  candidate?: boolean;
  corrected?: boolean;
};
const height = 218,
  left = 44,
  top = 13,
  bottom = height - 30;
const clamp = (x: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, x));

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(520);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setWidth(Math.max(160, entry.contentRect.width));
    });
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function niceStep(raw: number) {
  const base = 10 ** Math.floor(Math.log10(raw));
  return base * ([1, 2, 2.5, 5, 10].find((n) => n * base >= raw) ?? 10);
}

function ticks(lo: number, hi: number, step: number) {
  const first = Math.ceil(lo / step - 1e-8),
    last = Math.floor(hi / step + 1e-8);
  return Array.from({ length: Math.max(0, last - first + 1) }, (_, i) =>
    Number(((first + i) * step).toPrecision(8)),
  );
}

const channels = {
  speed: { name: "Speed", unit: "", direction: "", span: 1 },
  accel: {
    name: "Acceleration",
    unit: "m/s²",
    direction: "+ speeding up",
    span: 1,
  },
  g_long: {
    name: "Longitudinal G",
    unit: "g",
    direction: "+ speeding up",
    span: 0.1,
  },
  g_lat: { name: "Lateral G", unit: "g", direction: "+ right turn", span: 0.1 },
  g_total: { name: "Combined G", unit: "g", direction: "", span: 0.1 },
  turn_rate_dps: {
    name: "Turn rate",
    unit: "°/s",
    direction: "+ right turn",
    span: 10,
  },
};
type Channel = keyof typeof channels;

function formatValue(value: number, channel: Channel) {
  const digits = channel === "turn_rate_dps" ? 1 : 2;
  const magnitude = Math.abs(value).toFixed(digits);
  const sign =
    Number(magnitude) === 0
      ? ""
      : value < 0
        ? "−"
        : channels[channel].direction
          ? "+"
          : "";
  return sign + magnitude;
}

// Each missing frame starts a new segment. Detector candidates never extend
// the measured path and the area fill closes against its own baseline.
function series(dots: Dot[], baseline?: number) {
  let line = "",
    area = "",
    firstX = 0,
    chain = "";
  let prev: Dot | undefined;
  function close() {
    if (!prev) return;
    line += chain + "l.01 0";
    if (baseline != null) area += chain + "V" + baseline + "H" + firstX + "Z";
  }
  for (const point of dots) {
    const x = +point.x.toFixed(2),
      y = +point.y.toFixed(2);
    if (prev && point.f === prev.f + 1 && !point.corrected) {
      chain += "L" + x + " " + y;
    } else {
      close();
      firstX = x;
      chain = "M" + x + " " + y;
    }
    prev = point;
  }
  close();
  return { line, area };
}

function telemetryChart(
  samples: Sample[],
  fps: number,
  width: number,
  channel: Channel,
  offset: number,
  speedUnit: SpeedUnit,
) {
  const first = samples[0]?.frame ?? 0,
    last = samples.at(-1)?.frame ?? first;
  const right = width - 28,
    span = Math.max(1, last - first);
  const x = (f: number) => left + ((f - first) * (right - left)) / span;
  // Use actual frame numbers for both measured values and gaps, including
  // offline exports where missing observations may have no row at all.
  const values = new Map<number, number>();
  const signed = !!channels[channel].direction;
  let peak = channels[channel].span;
  for (const s of samples) {
    const v = channel === "speed" ? displaySpeed(s.speed, speedUnit) : s[channel];
    if (!s.observed || v == null || !Number.isFinite(v)) continue;
    values.set(s.frame, v);
    peak = Math.max(peak, Math.abs(v));
  }
  // Symmetric axes keep zero in the same place for left and right turns.
  const step = niceStep(peak / (signed ? 3 : 5));
  const max = Math.ceil(peak / step) * step;
  const min = signed ? -max : 0;
  const y = (v: number) => bottom - ((v - min) * (bottom - top)) / (max - min);
  const dots: Dot[] = [];
  for (const s of samples) {
    const v = values.get(s.frame);
    if (v != null)
      dots.push({
        f: s.frame,
        x: x(s.frame),
        y: y(v),
        corrected: s.state === "corrected",
      });
  }
  const dt = niceStep(span / fps / Math.max(2, (right - left) / 72));
  return {
    ...series(dots, y(0)),
    values,
    first,
    last,
    right,
    x,
    y,
    xs: ticks(first / fps - offset, last / fps - offset, dt).map((v) => ({
      at: x((v + offset) * fps),
      label: v + " s",
    })),
    ys: ticks(min, max, step).map((v) => ({ at: y(v), label: String(v) })),
    frameAt: (px: number) =>
      Math.round(
        first + clamp((px - left) / (right - left), 0, 1) * (last - first),
      ),
  };
}

function trackChart(samples: Sample[], metric: boolean, width: number) {
  const right = width - 20;
  const points: Dot[] = [];
  let xmin = Infinity,
    xmax = -Infinity,
    ymin = Infinity,
    ymax = -Infinity;
  for (const s of samples) {
    const p = s.observed ? s : s.recovery;
    if (!p || (metric && !p.world)) continue;
    const [x, y] = metric ? p.world! : [p.x, p.y];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    points.push({
      x,
      y,
      f: s.frame,
      candidate: !s.observed,
      corrected: s.state === "corrected",
    });
    xmin = Math.min(xmin, x);
    xmax = Math.max(xmax, x);
    ymin = Math.min(ymin, y);
    ymax = Math.max(ymax, y);
  }
  if (!points.length) return null;
  // Calibrated Y, like image Y, increases downwards. Use a single scale
  // to preserve the geometry when the workspace or sidebar changes size.
  const minSpan = metric ? 0.1 : 10;
  const scale = Math.min(
    (right - left - 24) / Math.max(minSpan, xmax - xmin),
    (bottom - top - 24) / Math.max(minSpan, ymax - ymin),
  );
  const cx = (left + right) / 2,
    cy = (top + bottom) / 2;
  const mx = (xmin + xmax) / 2,
    my = (ymin + ymax) / 2;
  const x = (v: number) => cx + (v - mx) * scale;
  const y = (v: number) => cy + (v - my) * scale;
  const step = niceStep(43 / scale);
  const byFrame = new Map<number, Dot>(),
    measured: Dot[] = [];
  let candidates = "";
  for (const d of points) {
    d.x = x(d.x);
    d.y = y(d.y);
    byFrame.set(d.f, d);
    if (d.candidate)
      candidates += "M" + d.x.toFixed(2) + " " + d.y.toFixed(2) + "l.01 0";
    else measured.push(d);
  }
  return {
    right,
    byFrame,
    candidates,
    start: measured[0],
    end: measured.at(-1),
    xs: ticks(mx + (left - cx) / scale, mx + (right - cx) / scale, step).map(
      (v) => ({ at: x(v), label: String(v) }),
    ),
    ys: ticks(my + (top - cy) / scale, my + (bottom - cy) / scale, step).map(
      (v) => ({ at: y(v), label: String(v) }),
    ),
    line: series(measured).line,
    frameAt(px: number, py: number) {
      let best = points[0],
        distance = Infinity;
      for (const d of points) {
        const dist = (d.x - px) ** 2 + (d.y - py) ** 2;
        if (dist < distance) {
          distance = dist;
          best = d;
        }
      }
      return best.f;
    },
  };
}

type Ticks = { at: number; label: string }[];
const Grid = memo(function Grid({
  xs,
  ys,
  right,
}: {
  xs: Ticks;
  ys: Ticks;
  right: number;
}) {
  return (
    <g className="race-gridlines">
      {ys.map(({ at, label }) => (
        <g key={label}>
          <line x1={left} x2={right} y1={at} y2={at} />
          <text x={left - 10} y={at + 4} textAnchor="end">
            {label}
          </text>
        </g>
      ))}
      {xs.map(({ at, label }) => (
        <g key={label}>
          <line x1={at} x2={at} y1={top} y2={bottom} />
          <text x={at} y={height - 6} textAnchor="middle">
            {label}
          </text>
        </g>
      ))}
    </g>
  );
});

function Position({ x, y, candidate }: Pick<Dot, "x" | "y" | "candidate">) {
  return (
    <g fill={candidate ? "var(--amber)" : "var(--chart-ink)"}>
      <circle cx={x} cy={y} r="11" opacity=".18" />
      <circle cx={x} cy={y} r="5" stroke="var(--panel)" strokeWidth="2" />
    </g>
  );
}

export default function RaceCharts({
  car,
  frame,
  fps,
  seek,
  lap: selectedLap,
  onLap,
  onCalibrate,
}: Props) {
  const [chartRef, sw] = useWidth(),
    [trackRef, tw] = useWidth();
  const [lapNumber, setLapNumber] = useState(0);
  const [channel, setChannel] = useState<Channel>("speed");
  const { unit: speedUnit } = useReplayDisplay();
  const { name, direction } = channels[channel];
  const unit = channel === "speed" ? speedUnit : channels[channel].unit;
  const [hover, setHover] = useState<number | null>(null);
  const gradient = useId();
  useEffect(() => {
    setLapNumber(0);
  }, [car]);
  const lap = onLap
    ? selectedLap
    : (selectedLap ?? car.laps.find((v) => v.lap_number === lapNumber));
  useEffect(() => setHover(null), [car, lap, channel]);
  const offset = lap ? (lap.start_time ?? lap.start_frame / fps) : 0;
  const samples = useMemo(
    () => lap ? frameRange(car.samples, lap.start_frame, lap.end_frame) : car.samples,
    [car.samples, lap],
  );
  const metric = car.stats.measured_distance != null || hasWorld(samples);
  const chartFor = useMemo(
    () => bySamples((rows) => telemetryChart(rows, fps, sw, channel, offset, speedUnit)),
    [fps, sw, channel, offset, speedUnit],
  );
  const mapFor = useMemo(
    () => bySamples((rows) => trackChart(rows, metric, tw)),
    [metric, tw],
  );
  const chart = chartFor(samples);
  const map = mapFor(samples);
  const lapOptions = useMemo(
    () => car.laps.map((l) => (
      <option key={l.lap_number} value={l.lap_number}>
        Lap {l.lap_number} · {l.lap_time.toFixed(3)} s
        {l.estimated ? " · Est." : l.has_gaps ? " · Gaps" : ""}
      </option>
    )),
    [car.laps],
  );
  const cursor = hover ?? frame;
  const active =
      samples.length > 0 && cursor >= chart.first && cursor <= chart.last,
    here = map?.byFrame.get(cursor);
  const value = chart.values.get(cursor);
  // Lap timing uses interpolated gate crossings, not whole frame intervals.
  const elapsed = lap
    ? cursor === lap.end_frame
      ? lap.lap_time
      : clamp(cursor / fps - offset, 0, lap.lap_time)
    : cursor / fps;
  const time = (lap ? "Lap +" : "") + elapsed.toFixed(3) + " s";
  function choose(f: number) {
    setHover(null);
    seek(f);
  }
  function bindChart(width: number, frameAt: (x: number, y: number) => number) {
    function read(e: MouseEvent<SVGSVGElement>) {
      const rect = e.currentTarget.getBoundingClientRect();
      return frameAt(
        ((e.clientX - rect.left) * width) / rect.width,
        ((e.clientY - rect.top) * height) / rect.height,
      );
    }
    return {
      viewBox: "0 0 " + width + " " + height,
      tabIndex: 0,
      role: "slider",
      "aria-valuemin": chart.first,
      "aria-valuemax": chart.last,
      "aria-valuenow": clamp(frame, chart.first, chart.last),
      onMouseMove: (e: MouseEvent<SVGSVGElement>) => setHover(read(e)),
      onMouseLeave: () => setHover(null),
      onClick: (e: MouseEvent<SVGSVGElement>) => choose(read(e)),
      onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => {
        const move: Record<string, number> = {
          ArrowLeft: frame - 1,
          ArrowRight: frame + 1,
          ArrowDown: frame - 1,
          ArrowUp: frame + 1,
          Home: chart.first,
          End: chart.last,
        };
        if (move[e.key] === undefined) return;
        e.preventDefault();
        e.stopPropagation();
        choose(clamp(move[e.key], chart.first, chart.last));
      },
    };
  }
  return (
    <section className="race-charts" aria-label="Telemetry and trajectory">
      <section className="race-chart race-telemetry" data-channel={channel}>
        <div className="race-chart-head">
          <h3>
            <Activity size={18} />
            <label className="race-filter race-channel">
              <select
                aria-label="Telemetry channel"
                value={channel}
                onChange={(e) => setChannel(e.target.value as Channel)}
              >
                {Object.entries(channels).map(([key, item]) => (
                  <option key={key} value={key}>
                    {item.name}
                  </option>
                ))}
              </select>
              <ChevronDown size={14} />
            </label>
            <small>{unit}</small>
          </h3>
          {car.laps.length ? (
            <label className="race-filter">
              <select
                aria-label="Filter telemetry and trajectory by lap"
                value={lap?.lap_number ?? 0}
                onChange={(e) => {
                  const number = Number(e.target.value);
                  const selected = car.laps.find(
                    (l) => l.lap_number === number,
                  );
                  if (onLap) {
                    onLap(selected);
                    return;
                  }
                  setLapNumber(number);
                  if (selected) choose(selected.start_frame);
                }}
              >
                <option value="0">Full session</option>
                {lapOptions}
              </select>
              <ChevronDown size={14} />
            </label>
          ) : (
            <span>
              {samples.length} {samples.length === 1 ? "frame" : "frames"}
            </span>
          )}
        </div>
        <div className="race-chart-plot" ref={chartRef}>
          {chart.line ? (
            <svg
              {...bindChart(sw, chart.frameAt)}
              aria-label={
                name +
                " over time in " +
                unit +
                ". Click or use the arrow keys to seek."
              }
            >
              <defs>
                <linearGradient
                  id={gradient}
                  gradientUnits="userSpaceOnUse"
                  x1="0"
                  y1={top}
                  x2="0"
                  y2={bottom}
                >
                  <stop
                    offset="0"
                    stopColor="var(--chart-ink)"
                    stopOpacity=".28"
                  />
                  {direction && (
                    <stop
                      offset=".5"
                      stopColor="var(--chart-ink)"
                      stopOpacity=".015"
                    />
                  )}
                  <stop
                    offset="1"
                    stopColor="var(--chart-ink)"
                    stopOpacity={direction ? ".28" : ".015"}
                  />
                </linearGradient>
              </defs>
              <Grid xs={chart.xs} ys={chart.ys} right={chart.right} />
              {!!direction && (
                <line
                  x1={left}
                  x2={chart.right}
                  y1={chart.y(0)}
                  y2={chart.y(0)}
                  stroke="var(--muted)"
                  strokeOpacity=".7"
                />
              )}
              <path d={chart.area} fill={"url(#" + gradient + ")"} />
              <path d={chart.line} className="race-chart-line" />
              {active && (
                <line
                  x1={chart.x(cursor)}
                  x2={chart.x(cursor)}
                  y1={top}
                  y2={bottom}
                  stroke="var(--chart-ink)"
                  strokeOpacity=".7"
                  strokeDasharray="3 3"
                />
              )}
              {value != null && (
                <Position x={chart.x(cursor)} y={chart.y(value)} />
              )}
            </svg>
          ) : (
            <div className="race-chart-empty">
              {!metric
                ? "Calibrate the track to see telemetry."
                : channel === "speed"
                  ? "Speed requires two consecutive frames with the car in view."
                  : channel === "accel"
                    ? "Acceleration needs a longer run of tracked frames."
                    : "This estimate needs continuous tracking while the car is moving."}
              {!metric && onCalibrate && (
                <button type="button" onClick={onCalibrate}>
                  <Ruler size={15} />
                  Calibrate track
                </button>
              )}
            </div>
          )}
          {hover != null && chart.line && (
            <div
              className="race-chart-tip"
              style={{
                left: clamp(chart.x(hover), 68, sw - 68),
                top: value != null && chart.y(value) < 75 ? bottom - 49 : top,
              }}
            >
              <span>{time}</span>
              <b>
                {value == null
                  ? "No reading"
                  : formatValue(value, channel) + " " + unit}
              </b>
            </div>
          )}
        </div>
        <div className="race-chart-foot">
          <span>
            {active
              ? "F" + cursor + "  ·  " + time
              : lap
                ? "Outside this lap"
                : "No frame data"}
          </span>
          {direction && <span className="race-direction">{direction}</span>}
          <b>
            {value == null ? "—" : formatValue(value, channel)}{" "}
            <small>{unit}</small>
          </b>
        </div>
      </section>
      <section className="race-chart race-track">
        <div className="race-chart-head">
          <h3>
            <Route size={18} />
            {metric ? "Overhead path" : "Camera path"}{" "}
            <small>{metric ? "m" : "px"}</small>
          </h3>
          <span>
            {here
              ? "F" +
                cursor +
                " · " +
                (here.candidate
                  ? "Candidate"
                  : here.corrected
                    ? "Corrected"
                    : "Observed")
              : "No position"}
          </span>
        </div>
        <div className="race-chart-plot" ref={trackRef}>
          {map ? (
            <svg
              {...bindChart(tw, map.frameAt)}
              aria-label="Car trajectory. Click to seek to the nearest point or use the arrow keys to step through frames."
            >
              <Grid xs={map.xs} ys={map.ys} right={map.right} />
              <path d={map.line} className="race-chart-line" />
              {map.candidates && (
                <path
                  d={map.candidates}
                  fill="none"
                  stroke="var(--amber)"
                  strokeWidth="5.2"
                  strokeLinecap="round"
                />
              )}
              {map.start && (
                <circle
                  cx={map.start.x}
                  cy={map.start.y}
                  r="4.5"
                  stroke="var(--cyan)"
                  strokeWidth="2"
                  fill="var(--panel)"
                />
              )}
              {map.end && (
                <rect
                  x={map.end.x - 4}
                  y={map.end.y - 4}
                  width="8"
                  height="8"
                  fill="var(--text)"
                  stroke="var(--panel)"
                />
              )}
              {here && <Position {...here} />}
            </svg>
          ) : (
            <div className="race-chart-empty">
              No position data for this interval.
            </div>
          )}
        </div>
        <div className="race-chart-foot race-key">
          <span>
            <i className="race-key-start" />
            Start
          </span>
          <span>
            <i className="race-key-end" />
            End
          </span>
          <span>
            <i className="race-key-line" />
            Observed
          </span>
          {map?.candidates && (
            <span>
              <i className="race-key-rf" />
              Candidate
            </span>
          )}
        </div>
      </section>
    </section>
  );
}
