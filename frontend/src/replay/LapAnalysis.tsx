import { memo, useMemo, useCallback, type ReactNode } from "react";
import {
  ArrowRightLeft,
  ChevronDown,
  ChartNoAxesCombined,
  TableProperties,
  MousePointer2,
} from "lucide-react";
import type { Lap, ResultCar, Video } from "../types";
import { seconds, sectorStart, traceFrame, traceSeconds, positionAt, type LapRef } from "./chrono";
import { align, clamp, type Pair, type Run } from "./lapComparison";
import { LapSelect } from "./TimingDesk";
import LapPlot, { Delta } from "./LapPlot";
import LapMap from "./LapMap";
import "./lap-analysis.css";

type Props = {
  pair: Pair;
  cars: ResultCar[];
  video: Video;
  frame: number;
  playing: boolean;
  onPlaying: (next: boolean) => void;
  rate: number;
  setRate: (r: number) => void;
  media: HTMLVideoElement | HTMLImageElement | null;
  onInspect: (lap: Lap, time: number) => void;
  onLap: (car: number, lap: Lap) => void;
  onCompare: (ref: LapRef) => void;
  children: ReactNode;
};
const identity = (r: Run) => ({ car: r.car.id, lap: r.lap.lap_number });
const same = (r: Run, id: number, n: number) => r.car.id === id && r.lap.lap_number === n;
const Pickers = memo(function Pickers({
  pair,
  cars,
  onLap,
  onCompare,
}: Pick<Props, "pair" | "cars" | "onLap" | "onCompare">) {
  const { a, b } = pair;
  const swap = () => {
    onCompare(identity(a));
    onLap(b.car.id, b.lap);
  };
  const controls = (r: Run, first: boolean) => (
    <label className={"la-pick " + (first ? "la-a" : "la-b")}>
      <span>
        {cars.length > 1 && <em>{r.car.name}</em>}Lap {r.lap.lap_number}
        <b>
          {seconds(r.lap.lap_time)} <small>s</small>
        </b>
      </span>
      <ChevronDown size={16} />
      <LapSelect
        cars={cars}
        value={r.car.id + ":" + r.lap.lap_number}
        label={first ? "Lap to show" : "Lap to compare with"}
        onChange={(id, n) => {
          if (same(first ? b : a, id, n)) {
            swap();
            return;
          }
          if (!first) {
            onCompare({ car: id, lap: n });
            return;
          }
          const lap = cars.find((c) => c.id === id)?.laps.find((l) => l.lap_number === n);
          if (lap) {
            onCompare(identity(b));
            onLap(id, lap);
          }
        }}
      />
    </label>
  );
  return (
    <div className="la-hero">
      <div>
        <h2>Lap comparison</h2>
        <div className="la-sub">
          {a.car.name} · {a.car.laps.length} laps · {pair.course.length.toFixed(2)} m circuit
        </div>
      </div>
      <div className="la-pickers">
        {controls(a, true)}
        <button aria-label="Swap laps" type="button" onClick={swap}>
          <ArrowRightLeft size={18} />
        </button>
        {controls(b, false)}
      </div>
      <div className="la-net">
        Finish · L{a.lap.lap_number} vs L{b.lap.lap_number}
        <b>
          <Delta value={a.lap.lap_time - b.lap.lap_time} /> <small>s</small>
        </b>
      </div>
    </div>
  );
});

const Pace = memo(function Pace({
  pair,
  onLap,
  onCompare,
}: Pick<Props, "pair" | "onLap" | "onCompare">) {
  const { a, b, course } = pair,
    stats = course.cars[a.car.id].stats,
    laps = a.car.laps;
  const times = laps.map((l) => l.lap_time),
    lo = Math.min(...times),
    hi = Math.max(...times);
  const y = (t: number) => (hi === lo ? 45 : 26 + (40 * (hi - t)) / (hi - lo));
  const coords = times.map((v, i) => ((i + 0.5) * 100) / times.length + "," + y(v)).join(" ");
  return (
    <section className="la-card">
      <div className="la-head">
        <h2>
          <ChartNoAxesCombined size={17} />
          Session pace
        </h2>
        <div className="la-stat">
          <span>
            Average <b>{seconds(stats?.average)} s</b>
          </span>
          Consistency <b>{stats?.consistency == null ? "—" : stats.consistency.toFixed(1) + "%"}</b>
        </div>
      </div>
      <div className="la-scroll">
        <div className="la-pace" style={{ minWidth: laps.length * 68 }}>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none">
            <polyline
              points={coords}
              stroke="#7189ab"
              fill="none"
              strokeWidth={1.7}
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          {laps.map((l, i) => (
            <button
              key={l.lap_number}
              type="button"
              title={
                l.estimated
                  ? "Estimated crossing"
                  : l.has_gaps
                    ? "Contains tracking gaps"
                    : "Review lap " + l.lap_number
              }
              className={l === a.lap ? "la-a" : l === b.lap ? "la-b" : ""}
              onClick={() => {
                onCompare(identity(l === b.lap ? a : b));
                onLap(a.car.id, l);
              }}
            >
              <b style={{ top: `calc(${y(l.lap_time)}% - 9px)` }}>{seconds(l.lap_time)}</b>
              <i style={{ top: y(l.lap_time) + "%" }} />
              Lap {l.lap_number}
              {l.estimated ? " *" : l.lap_time === lo ? <small>BEST</small> : null}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
});
function Sectors({ pair, sector, onSeek }: { pair: Pair; sector: number; onSeek: (t: number) => void }) {
  const { a, b } = pair;
  return (
    <section className="la-card">
      <div className="la-head">
        <h2>
          <TableProperties size={17} />
          Sector times
        </h2>
        <small>Seconds</small>
      </div>
      <div className="la-sectors">
        <div className="la-row">
          <span>Sector</span>
          <span className="la-a">Lap {a.lap.lap_number}</span>
          <span className="la-b">Lap {b.lap.lap_number}</span>
          <span>Delta</span>
        </div>
        {a.profile.sectors.map((v, i) => (
          <button
            type="button"
            key={i}
            className="la-row"
            aria-pressed={i === sector}
            onClick={() => onSeek(sectorStart(a.profile, i))}
          >
            <span>S{i + 1}</span>
            <span>{seconds(v)}</span>
            <span>{seconds(b.profile.sectors[i])}</span>
            <Delta value={v - b.profile.sectors[i]} />
          </button>
        ))}
        <div className="la-row">
          <span>Total</span>
          <span>{seconds(a.lap.lap_time)}</span>
          <span>{seconds(b.lap.lap_time)}</span>
          <Delta value={a.lap.lap_time - b.lap.lap_time} />
        </div>
      </div>
    </section>
  );
}
export default function LapAnalysis({
  pair,
  cars,
  frame,
  playing,
  onPlaying,
  onInspect,
  onLap,
  onCompare,
  rate,
  setRate,
  media,
  video,
  children,
}: Props) {
  const a = useMemo(() => align(pair.a), [pair.a]),
    b = useMemo(() => align(pair.b), [pair.b]);
  const gaps = useMemo(() => a.times.map((v, i) => v - b.times[i]), [a, b]);
  const current = traceSeconds(a.lap, frame);
  const elapsed = current ?? 0;
  const index = clamp(Math.round(positionAt(a.profile, elapsed)), gaps.length - 1);
  // The first frame of a sector may round to just before its split time.
  const atSector = (n: number) =>
    current != null && frame >= traceFrame(a.lap, sectorStart(a.profile, n));
  const sector = atSector(2) ? 2 : atSector(1) ? 1 : 0;
  const onSeek = useCallback((t: number) => onInspect(a.lap, t), [a, onInspect]);
  const onPlay = () => {
    if (playing && current != null) {
      onPlaying(false);
      return;
    }
    onSeek(elapsed >= a.lap.lap_time ? 0 : elapsed);
    onPlaying(true);
  };
  const incomplete = [a, b].filter(
    (r) =>
      r.lap.estimated ||
      r.lap.has_gaps ||
      r.lap.missing_frames ||
      r.rows.length !== r.lap.end_frame - r.lap.start_frame + 1,
  );
  return (
    <div className="la" aria-label="Lap analysis" role="region">
      <Pickers {...{ pair, cars, onLap, onCompare }} />
      <div className="la-deck">
        <LapPlot
          {...{ a, b, gaps, index, sector, elapsed, rate, setRate, onSeek, onPlay }}
          playing={playing && current != null}
          allowHover={!playing}
          length={pair.course.length}
        />
        <LapMap
          {...{ a, b, gaps, index, sector, onSeek, frame, video, media, playing }}
          inLap={current != null}
          course={pair.course}
        />
        <Pace {...{ pair, onLap, onCompare }} />
        <Sectors {...{ pair, sector, onSeek }} />
      </div>
      <div className="la-foot">
        <span>
          <MousePointer2 size={15} /> Select a lap or sector. Drag along the traces to review a turn.
        </span>
        {incomplete.length > 0 && (
          <span className="la-loss">
            {incomplete
              .map(
                (r) =>
                  r.car.name +
                  " L" +
                  r.lap.lap_number +
                  (r.lap.estimated ? " · Estimated crossing" : " · Tracking gaps"),
              )
              .join(" / ")}
          </span>
        )}
        {children}
      </div>
    </div>
  );
}
