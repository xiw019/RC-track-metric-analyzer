import { memo, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Activity, Pause, Play } from "lucide-react";
import { seconds, signed, sectorStart, valueAt } from "./chrono";
import { type Aligned, type Channel, channelData, clamp, coords } from "./lapComparison";
import { useReplayDisplay } from "./ReplayDisplay";

export function Delta({ value }: { value: number }) {
  return <span className={value > 0 ? "la-loss" : "la-gain"}>{signed(value)}</span>;
}

type Props = {
  a: Aligned;
  b: Aligned;
  length: number;
  index: number;
  sector: number;
  elapsed: number;
  gaps: number[];
  onSeek: (time: number) => void;
  onPlay: () => void;
  playing: boolean;
  allowHover: boolean;
  rate: number;
  setRate: (r: number) => void;
};
type Values = (number | null)[];
function plotData(w: number, h: number, m: Values, n: Values, gaps: number[], speed: boolean) {
  const left = w < 500 ? 38 : 54,
    right = w - 15,
    last = gaps.length - 1;
  const x = (i: number) => left + ((right - left) * i) / last;
  const values = [...m, ...n].filter((v): v is number => v != null);
  const high = Math.max(1, ...values.map(Math.abs));
  const tick = speed ? Math.max(5, Math.ceil(high / 20) * 5) : Math.ceil(high / 2);
  const max = tick * (speed ? 4 : 2),
    min = speed ? 0 : -max;
  const top = 18,
    floor = h * 0.49,
    base = h * 0.745,
    range = h - 31 - base;
  const gapMax = Math.ceil(Math.max(0.05, ...gaps.map(Math.abs)) * 20) / 20;
  const y = (v: number) => floor - ((v - min) / (max - min)) * (floor - top);
  const dy = (v: number) => base - (v / gapMax) * range;
  const gapPath = "M" + gaps.map((v, i) => coords([x(i), dy(v)])).join("L");
  function lines(series: Values) {
    let line = "",
      fill = "",
      start = 0;
    series.forEach((v, i) => {
      if (v == null) return;
      const first = series[i - 1] == null;
      if (first) start = i;
      const p = (first ? "M" : "L") + coords([x(i), y(v)]);
      line += p;
      fill += p;
      if (series[i + 1] == null) fill += "V" + floor + "H" + x(start) + "Z";
    });
    return { line, fill };
  }
  return {
    w,
    h,
    m,
    n,
    gaps,
    left,
    right,
    last,
    x,
    top,
    y,
    floor,
    base,
    dy,
    gapPath,
    gapMax,
    min,
    tick,
    one: lines(m),
    two: lines(n),
  };
}
type Plot = ReturnType<typeof plotData>;
const Grid = memo(function Grid({ data: d, length }: { data: Plot; length: number }) {
  const uid = useId(),
    { left, right, last, x, top, y, dy, base, w, h, floor, gapPath, gapMax } = d;
  const count = w < 500 ? 3 : 6;
  return (
    <>
      <defs>
        <linearGradient id={uid + "area"} x2="0" y2="1">
          <stop stopColor="var(--la-a)" stopOpacity=".16" />
          <stop offset="1" stopColor="var(--la-a)" stopOpacity="0" />
        </linearGradient>
        <clipPath id={uid + "loss"}>
          <rect width={w} height={base} />
        </clipPath>
        <clipPath id={uid + "gain"}>
          <rect y={base} width={w} height={h} />
        </clipPath>
      </defs>
      {Array.from({ length: 5 }, (_, i) => d.min + i * d.tick).map((v) => (
        <g key={v}>
          <line x1={left} y1={y(v)} x2={right} y2={y(v)} stroke="var(--line)" />
          <text x={left - 8} y={y(v) + 4} textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {Array.from({ length: count + 1 }, (_, i) => i / count).map((t) => (
        <g key={t}>
          <line
            x1={x(last * t)}
            x2={x(last * t)}
            y1={top}
            y2={h - 31}
            strokeDasharray="3 5"
            stroke="var(--line)"
          />
          <text x={x(last * t)} y={h - 7} textAnchor={t === 1 ? "end" : "middle"}>
            {Number((t * length).toFixed(1))}
            {t === 1 ? " m" : ""}
          </text>
        </g>
      ))}
      <path d={d.one.fill} fill={"url(#" + uid + "area)"} />
      <path d={d.two.line} fill="none" stroke="var(--la-b)" strokeWidth={2.2} />
      <path d={d.one.line} fill="none" stroke="var(--la-a)" strokeWidth={2.5} />
      {[-gapMax, 0, gapMax].map((v) => (
        <g key={v}>
          <line
            x1={left}
            x2={right}
            y1={dy(v)}
            y2={dy(v)}
            stroke={v ? "var(--line)" : "var(--muted)"}
            strokeDasharray={v ? undefined : "4 4"}
          />
          <text x={left - 7} y={dy(v) + 4} textAnchor="end">
            {v ? signed(v, 2) : 0}
          </text>
        </g>
      ))}
      <text x={left} y={floor + 21} fontWeight="600">
        Cumulative delta · s
      </text>
      {["gain", "loss"].map((side) => (
        <g key={side} className={"la-" + side} clipPath={"url(#" + uid + side + ")"}>
          <path d={gapPath + "V" + base + "H" + left + "Z"} fill="currentColor" opacity={0.16} />
          <path d={gapPath} stroke="currentColor" fill="none" strokeWidth={2.3} />
        </g>
      ))}
    </>
  );
});

function Pointer({ data: d, index: i }: { data: Plot; index: number }) {
  const xx = d.x(i),
    gap = d.gaps[i],
    yy = d.dy(gap),
    bx = d.left + clamp(xx - 33 - d.left, d.right - d.left - 66);
  const ty = bx < d.left + 135 && yy - 31 < d.floor + 26 ? yy + 9 : yy - 31;
  return (
    <g className={gap > 0 ? "la-loss" : "la-gain"}>
      <line x1={xx} x2={xx} y1={6} y2={d.h - 31} stroke="#afc5de" strokeDasharray="4 4" />
      {[d.n, d.m].map((s, j) =>
        s[i] == null ? null : (
          <circle
            key={j}
            cx={xx}
            cy={d.y(s[i])}
            r={5}
            fill={j ? "var(--la-a)" : "var(--la-b)"}
            stroke="var(--inset)"
            strokeWidth={2}
          />
        ),
      )}
      <circle cx={xx} cy={yy} r={4.7} fill="currentColor" stroke="var(--inset)" strokeWidth={2} />
      <rect x={bx} y={ty} width={66} height={22} rx={5} fill="currentColor" />
      <text x={bx + 33} y={ty + 15} textAnchor="middle" fill="#101922" fontWeight="700">
        {signed(gap)}
      </text>
    </g>
  );
}

export default function LapPlot({
  a,
  b,
  index,
  sector,
  elapsed,
  length,
  gaps,
  onSeek,
  onPlay,
  allowHover,
  playing,
  rate,
  setRate,
}: Props) {
  const [channel, setChannel] = useState<Channel>("Speed");
  const { unit } = useReplayDisplay();
  const suffix = channel === "Speed" ? unit : channel === "Accel" ? "m/s²" : "g";
  const chart = useRef<HTMLDivElement>(null);
  const [[w, h], setSize] = useState([690, 300]);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([e]) =>
      setSize([Math.max(160, e.contentRect.width), Math.max(220, e.contentRect.height)]),
    );
    observer.observe(chart.current!);
    return () => observer.disconnect();
  }, []);
  const data = useMemo(
    () =>
      plotData(
        w,
        h,
        channelData(a, channel, unit),
        channelData(b, channel, unit),
        gaps,
        channel === "Speed",
      ),
    [w, h, a, b, gaps, channel, unit],
  );
  const move = (clientX: number) => {
    const pos = clamp(
      (clientX - chart.current!.getBoundingClientRect().left - data.left) / (data.right - data.left),
      1,
    );
    onSeek(valueAt(a.times, pos * data.last));
  };
  const label = playing ? "Pause lap" : "Play lap";
  return (
    <section className="la-card">
      <div className="la-head">
        <h2>
          <Activity size={17} />
          Telemetry
        </h2>
        <div className="la-tabs">
          {(["Speed", "Accel", "Lateral G"] as const).map((c) => (
            <button key={c} type="button" aria-pressed={channel === c} onClick={() => setChannel(c)}>
              {c}
            </button>
          ))}
        </div>
      </div>
      <div className="la-readouts">
        {[a, b].map((r, j) => (
          <span key={j} className={j ? "la-b" : "la-a"}>
            Lap {r.lap.lap_number}
            <b>{seconds((j ? data.n : data.m)[index], channel === "Lateral G" ? 2 : 1)}</b>
            {suffix}
          </span>
        ))}
        <span>{((index / data.last) * length).toFixed(1)} m</span>
      </div>
      <div className="la-plot">
        <div className="la-bands" style={{ marginLeft: data.left }}>
          {a.profile.sectors.map((v, i) => (
            <button
              type="button"
              key={i}
              aria-pressed={i === sector}
              onClick={() => onSeek(sectorStart(a.profile, i))}
            >
              S{i + 1} <Delta value={v - b.profile.sectors[i]} />
            </button>
          ))}
        </div>
        <div
          className="la-curve"
          ref={chart}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            move(e.clientX);
          }}
          onPointerMove={(e) => {
            if (
              e.currentTarget.hasPointerCapture(e.pointerId) ||
              (allowHover && e.pointerType === "mouse" && e.buttons === 0)
            )
              move(e.clientX);
          }}
        >
          <svg
            viewBox={`0 0 ${w} ${h}`}
            aria-label={channel + " and cumulative time delta by track distance"}
            role="img"
          >
            <Grid data={data} length={length} />
            <Pointer data={data} index={index} />
          </svg>
        </div>
      </div>
      <div className="la-transport">
        <button type="button" aria-label={label} title={label} onClick={onPlay}>
          {playing ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <b>{seconds(elapsed)} s</b>
        <input
          type="range"
          aria-label="Lap progress"
          min={0}
          max={a.lap.lap_time}
          step="any"
          value={elapsed}
          onChange={(e) => onSeek(e.target.valueAsNumber)}
          style={{
            background: `linear-gradient(90deg,var(--la-b) ${(elapsed / a.lap.lap_time) * 100}%,#36465a 0)`,
          }}
        />
        <span>{seconds(a.lap.lap_time)} s</span>
        <select
          value={rate}
          aria-label="Lap playback speed"
          onChange={(e) => setRate(Number(e.target.value))}
        >
          {[0.1, 0.25, 0.5, 1, 1.5, 2].map((r) => (
            <option key={r} value={r}>
              {r}×
            </option>
          ))}
        </select>
      </div>
    </section>
  );
}
