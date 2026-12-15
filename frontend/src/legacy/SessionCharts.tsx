import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { MouseEvent } from "react";
import type { ResultCar, Sample } from "../types";
import "./sessioncharts.css";

type Props = {
  car: ResultCar;
  frame: number;
  fps: number;
  seek: (frame: number) => void;
};

type Dot = { f: number; x: number; y: number; candidate?: boolean };
const height = 214;
const left = 44,
  top = 12,
  bottom = height - 28;
const clamp = (n: number, min: number, max: number) =>
  Math.max(min, Math.min(max, n));

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(420);
  useEffect(() => {
    const el = ref.current!;
    const observer = new ResizeObserver(([entry]) => {
      setWidth(Math.max(160, entry.contentRect.width));
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function niceStep(raw: number) {
  const base = 10 ** Math.floor(Math.log10(raw));
  return base * ([1, 2, 2.5, 5, 10].find((n) => n * base >= raw) ?? 10);
}

function ticks(lo: number, hi: number, step: number) {
  const first = Math.ceil(lo / step - 1e-8);
  const last = Math.floor(hi / step + 1e-8);
  return Array.from({ length: Math.max(0, last - first + 1) }, (_, i) =>
    Number(((first + i) * step).toPrecision(8)),
  );
}

// Keep gaps open. In particular, an RF-DETR proposal must not bridge two observations.
function paths(points: Dot[]) {
  const pieces: string[] = [],
    areas: string[] = [];
  let chain = "",
    start = 0,
    previous: Dot | undefined;
  const close = () => {
    if (!previous) return;
    pieces.push(chain + " l0.01,0");
    areas.push(chain + ` L${previous.x},${bottom} H${start} Z`);
  };
  for (const p of points) {
    if (p.candidate) continue;
    if (previous && p.f === previous.f + 1) {
      chain += ` L${p.x},${p.y}`;
    } else {
      close();
      start = p.x;
      chain = `M${p.x},${p.y}`;
    }
    previous = p;
  }
  close();
  return { line: pieces.join(" "), fill: areas.join(" ") };
}

function pace(samples: Sample[], fps: number, width: number) {
  const first = samples[0]?.frame ?? 0;
  const last = samples.at(-1)?.frame ?? first;
  const right = width - 20;
  const x = (f: number) =>
    left + ((f - first) * (right - left)) / Math.max(1, last - first);
  let peak = 0;
  for (const s of samples)
    if (s.observed && s.speed != null) peak = Math.max(peak, s.speed);
  const step = niceStep(Math.max(1, peak) / 5);
  const limit = Math.ceil(Math.max(1, peak) / step) * step;
  const y = (speed: number) => bottom - (speed * (bottom - top)) / limit;
  const dots = samples.flatMap((s) =>
    s.observed && s.speed != null
      ? [{ f: s.frame, x: x(s.frame), y: y(s.speed) }]
      : [],
  );
  const dt = niceStep(
    Math.max(1, last - first) / fps / Math.max(2, (right - left) / 74),
  );
  return {
    first,
    last,
    right,
    x,
    y,
    dots,
    ...paths(dots),
    times: ticks(first / fps, last / fps, dt),
    speeds: ticks(0, limit, step),
    nearest: (px: number) =>
      Math.round(
        first + clamp((px - left) / (right - left), 0, 1) * (last - first),
      ),
  };
}

function projection(samples: Sample[], metric: boolean, width: number) {
  const right = width - 18;
  const raw: Dot[] = [];
  let xmin = Infinity,
    xmax = -Infinity,
    ymin = Infinity,
    ymax = -Infinity;
  for (const s of samples) {
    const p = s.observed ? s : s.recovery;
    if (!p || (metric && !p.world)) continue;
    const [x, y] = metric ? p.world! : [p.x, p.y];
    raw.push({ x, y, f: s.frame, candidate: !s.observed });
    xmin = Math.min(xmin, x);
    xmax = Math.max(xmax, x);
    ymin = Math.min(ymin, y);
    ymax = Math.max(ymax, y);
  }
  if (!raw.length) return null;
  // The calibrated plane uses the same downward-positive Y direction as the video.
  const minSpan = metric ? 0.1 : 10;
  const scale = Math.min(
    (right - left - 28) / Math.max(minSpan, xmax - xmin),
    (bottom - top - 28) / Math.max(minSpan, ymax - ymin),
  );
  const cx = (left + right) / 2,
    cy = (top + bottom) / 2;
  const mx = (xmin + xmax) / 2,
    my = (ymin + ymax) / 2;
  const x = (v: number) => cx + (v - mx) * scale;
  const y = (v: number) => cy + (v - my) * scale;
  const step = niceStep(42 / scale);
  const dots = raw.map((d) => ({ ...d, x: x(d.x), y: y(d.y) }));
  const measured = dots.filter((p) => !p.candidate);
  const candidates = dots.filter((p) => p.candidate);
  return {
    x,
    y,
    right,
    dots,
    candidates,
    start: measured[0],
    end: measured.at(-1),
    xs: ticks(mx + (left - cx) / scale, mx + (right - cx) / scale, step),
    ys: ticks(my + (top - cy) / scale, my + (bottom - cy) / scale, step),
    line: paths(measured).line,
    nearest(px: number, py: number) {
      let best = dots[0],
        distance = Infinity;
      for (const d of dots) {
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

function Position({ dot }: { dot?: Dot }) {
  if (!dot) return null;
  const color = dot.candidate ? "#c36a12" : "#087f75";
  return (
    <g fill={color}>
      <circle cx={dot.x} cy={dot.y} r="10" opacity=".17" />
      <circle cx={dot.x} cy={dot.y} r="5" stroke="white" strokeWidth="2" />
    </g>
  );
}

export default function SessionCharts({ car, frame, fps, seek }: Props) {
  const [speedRef, sw] = useWidth(),
    [trackRef, tw] = useWidth();
  const [lapNumber, setLapNumber] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const gradient = useId();
  useEffect(() => {
    setLapNumber(0);
    setHover(null);
  }, [car]);
  const lap = car.laps.find((v) => v.lap_number === lapNumber);
  const samples = useMemo(
    () =>
      lap
        ? car.samples.filter(
            (s) => s.frame >= lap.start_frame && s.frame <= lap.end_frame,
          )
        : car.samples,
    [car.samples, lap],
  );
  const metric =
    car.stats.measured_distance != null || samples.some((s) => s.world != null);
  const speed = useMemo(() => pace(samples, fps, sw), [samples, fps, sw]);
  const map = useMemo(
    () => projection(samples, metric, tw),
    [samples, metric, tw],
  );
  const cursor = hover ?? frame;
  const active = samples.find((s) => s.frame === cursor);
  const here = map?.dots.find((d) => d.f === cursor);
  const speedAt = (e: MouseEvent<SVGSVGElement>) =>
    speed.nearest(e.clientX - e.currentTarget.getBoundingClientRect().left);
  const trackAt = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return map!.nearest(e.clientX - rect.left, e.clientY - rect.top);
  };
  const choose = (f: number) => {
    setHover(null);
    seek(f);
  };
  return (
    <section className="sc-view" aria-label="速度与轨迹分析">
      <div className="sc-card">
        <div className="sc-head">
          <h3>
            速度曲线 <small>km/h</small>
          </h3>
          {car.laps.length ? (
            <select
              aria-label="按圈筛选速度和轨迹"
              value={lap?.lap_number ?? 0}
              onChange={(e) => {
                const number = Number(e.target.value);
                setLapNumber(number);
                const selected = car.laps.find((l) => l.lap_number === number);
                if (selected) choose(selected.start_frame);
              }}
            >
              <option value="0">全部 · {car.laps.length} 圈</option>
              {car.laps.map((l) => (
                <option key={l.lap_number} value={l.lap_number}>
                  第 {l.lap_number} 圈 · {l.lap_time.toFixed(3)} s
                </option>
              ))}
            </select>
          ) : (
            <span>暂无完整圈</span>
          )}
        </div>
        <div className="sc-plot" ref={speedRef}>
          {speed.dots.length ? (
            <svg
              viewBox={`0 0 ${sw} ${height}`}
              aria-label="速度与时间，点击跳转到对应帧"
              onMouseMove={(e) => setHover(speedAt(e))}
              onMouseLeave={() => setHover(null)}
              onClick={(e) => choose(speedAt(e))}
            >
              <defs>
                <linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor="#087f75" stopOpacity=".18" />
                  <stop offset="1" stopColor="#087f75" stopOpacity=".015" />
                </linearGradient>
              </defs>
              {speed.speeds.map((n) => (
                <g key={n}>
                  <line
                    className="sc-grid"
                    x1={left}
                    x2={speed.right}
                    y1={speed.y(n)}
                    y2={speed.y(n)}
                  />
                  <text x={left - 10} y={speed.y(n) + 4} textAnchor="end">
                    {n}
                  </text>
                </g>
              ))}
              {speed.times.map((s) => (
                <text
                  key={s}
                  textAnchor="middle"
                  x={speed.x(s * fps)}
                  y={height - 6}
                >
                  {s} s
                </text>
              ))}
              <path d={speed.fill} fill={`url(#${gradient})`} />
              <path d={speed.line} className="sc-line" />
              {active && (
                <line
                  x1={speed.x(cursor)}
                  x2={speed.x(cursor)}
                  y1={top}
                  y2={bottom}
                  stroke="#425b64"
                  strokeDasharray="3 3"
                />
              )}
              <Position dot={speed.dots.find((d) => d.f === cursor)} />
            </svg>
          ) : (
            <div className="sc-empty">
              {metric
                ? "至少需要连续两帧观测才能估算速度。"
                : "标定赛道尺寸后即可查看速度曲线。"}
            </div>
          )}
        </div>
        <div className="sc-foot">
          <span>
            {active
              ? `F${cursor} · ${(cursor / fps).toFixed(3)} s`
              : lap
                ? "当前帧在所选圈外"
                : "当前帧无数据"}
          </span>
          <b>
            {active?.observed && active.speed != null
              ? `${active.speed.toFixed(2)} km/h`
              : "速度缺失"}
          </b>
        </div>
      </div>
      <div className="sc-card">
        <div className="sc-head">
          <h3>
            {metric ? "俯视轨迹" : "画面轨迹"}{" "}
            <small>{metric ? "m" : "px"}</small>
          </h3>
          <span>
            {here
              ? `F${cursor} · ${here.candidate ? "补检候选" : "已观测"}`
              : "无定位"}
          </span>
        </div>
        <div className="sc-plot" ref={trackRef}>
          {map ? (
            <svg
              viewBox={`0 0 ${tw} ${height}`}
              aria-label="等比例轨迹，点击定位最接近的帧"
              onMouseMove={(e) => setHover(trackAt(e))}
              onMouseLeave={() => setHover(null)}
              onClick={(e) => choose(trackAt(e))}
            >
              {map.xs.map((n) => (
                <g key={n}>
                  <line
                    className="sc-grid"
                    x1={map.x(n)}
                    x2={map.x(n)}
                    y1={top}
                    y2={bottom}
                  />
                  <text x={map.x(n)} y={height - 6} textAnchor="middle">
                    {n}
                  </text>
                </g>
              ))}
              {map.ys.map((n) => (
                <g key={n}>
                  <line
                    className="sc-grid"
                    x1={left}
                    x2={map.right}
                    y1={map.y(n)}
                    y2={map.y(n)}
                  />
                  <text x={left - 8} y={map.y(n) + 4} textAnchor="end">
                    {n}
                  </text>
                </g>
              ))}
              <path d={map.line} className="sc-line" />
              {map.candidates.map((d) => (
                <circle
                  key={d.f}
                  cx={d.x}
                  cy={d.y}
                  r="3"
                  fill="#c36a12"
                  stroke="#fff"
                  strokeWidth="1"
                />
              ))}
              {map.start && (
                <circle
                  cx={map.start.x}
                  cy={map.start.y}
                  r="5"
                  stroke="#087f75"
                  strokeWidth="2"
                  fill="#fff"
                />
              )}
              {map.end && (
                <rect
                  x={map.end.x - 4}
                  y={map.end.y - 4}
                  width="8"
                  height="8"
                  fill="#162a34"
                  stroke="#fff"
                />
              )}
              <Position dot={here} />
            </svg>
          ) : (
            <div className="sc-empty">当前没有可定位的轨迹点。</div>
          )}
        </div>
        <div className="sc-foot sc-legend">
          <span>
            <i className="sc-start" />
            起点
          </span>
          <span>
            <i className="sc-end" />
            终点
          </span>
          <span>
            <i className="sc-measured" />
            观测
          </span>
          {!!map?.candidates.length && (
            <span>
              <i className="sc-rf" />
              RF-DETR 候选
            </span>
          )}
        </div>
      </div>
    </section>
  );
}
