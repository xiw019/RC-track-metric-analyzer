import { seconds } from "../lapStats";
import { memo, useState } from "react";
import type { CarChrono, Chrono, Lap, LapTrace, Result, ResultCar } from "../types";
import { carColor } from "./paths";
import { displaySpeed, speedLabel } from "./speedColors";
import { useReplayDisplay } from "./ReplayDisplay";
import { fastest } from "./records";
import {
  gapTrace,
  positionAt,
  sectorStart,
  traceSeconds,
  valueAt,
  signed,
  trace,
  type LapRef,
} from "./chrono";

type Props = {
  result: Result;
  focus: ResultCar;
  personalBest: Lap | undefined;
  shown?: Lap;
  compare?: LapRef;
  onInspect: (lap: Lap, elapsed: number) => void;
  onShowFrame: () => void;
  onCar: (id: number) => void;
  onLap: (car: number, lap?: Lap) => void;
};

const TABS = ["Laps", "Compare", "Braking", "Consistency"] as const;
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const sd = (xs: number[]) => {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
};

export default function RaceTabs({ frame, ...props }: Props & { frame: number }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Laps");
  return (
    <section className="race-tabs" aria-label="Race analysis">
      <div className="rt-bar" role="tablist">
        {TABS.map((name) => (
          <button
            key={name}
            role="tab"
            type="button"
            aria-selected={tab === name}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </div>
      <div className="rt-panel" role="tabpanel" aria-label={tab}>
        {tab === "Laps" && <StaticLapsTab {...props} />}
        {tab === "Compare" && <CompareTab frame={frame} {...props} />}
        {tab === "Braking" && <StaticBrakingTab {...props} />}
        {tab === "Consistency" && <StaticConsistencyTab {...props} />}
      </div>
    </section>
  );
}

// The standings, braking points and ideal lap do not change on every video frame.
const StaticLapsTab = memo(LapsTab);
const StaticBrakingTab = memo(BrakingTab);
const StaticConsistencyTab = memo(ConsistencyTab);

function stats(result: Result, car: ResultCar): CarChrono | undefined {
  return result.chrono?.cars[car.id];
}

function LapsTab({ result, focus, shown, personalBest, onCar, onLap }: Props) {
  const { unit } = useReplayDisplay();
  const rows = result.cars
    .filter((c) => c.laps.length)
    .map((car) => ({ car, c: stats(result, car) }))
    .sort((a, b) => (a.c?.stats?.best ?? Infinity) - (b.c?.stats?.best ?? Infinity));
  const lead = rows[0]?.c?.stats?.best;
  const best = (pick: (c?: CarChrono) => number | null | undefined, high = false) => {
    const values = rows.map((r) => pick(r.c)).filter((v): v is number => v != null);
    return values.length > 1 ? (high ? Math.max(...values) : Math.min(...values)) : undefined;
  };
  const tops = {
    best: best((c) => c?.stats?.best),
    average: best((c) => c?.stats?.average),
    best5: best((c) => c?.stats?.best5),
    run: best((c) => c?.stats?.best3_run),
    con: best((c) => c?.stats?.consistency, true),
    speed: best((c) => c?.top_speed, true),
    g: best((c) => c?.max_g, true),
  };
  const cell = (value: number | null | undefined, top: number | undefined, text: string) => (
    <td className={value != null && value === top ? "top" : undefined}>{value == null ? "—" : text}</td>
  );
  const sessionBest = Math.min(...rows.map(({ car }) =>
    (car === focus ? personalBest : fastest(car))?.lap_time ?? Infinity,
  ));
  const mine = focus.laps;
  const clean = stats(result, focus)?.stats?.clean ?? [];
  // Bars start below the fastest lap so small differences stay visible.
  const hi = mine.reduce((max, lap) => Math.max(max, lap.lap_time), -Infinity);
  const base = (personalBest?.lap_time ?? 0) * 0.9;
  function barKind(lap: Lap, index: number) {
    if (lap.lap_time === sessionBest) return "top";
    if (lap === personalBest) return "best";
    return clean[index] === false || lap.estimated ? "check" : "clean";
  }
  return (
    <>
      {rows.length > 0 ? (
        <div className="rt-card results-wrap">
          <table className="results">
            <thead>
              <tr>
                <th>Car</th>
                <th>Best lap</th>
                <th>Gap</th>
                <th>Average</th>
                <th>Best 5 average</th>
                <th>Best 3 in a row</th>
                <th>Consistency</th>
                <th>Top speed</th>
                <th>Max G</th>
                <th>Laps</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ car, c }, i) => {
                const s = c?.stats;
                const speed = displaySpeed(c?.top_speed, unit);
                return (
                  <tr key={car.id} aria-selected={car.id === focus.id} onClick={() => onCar(car.id)}>
                    <td>
                      <span className="who">
                        <b>{i + 1}</b>
                        <i style={{ background: carColor(car.id) }} />
                        {car.name}
                      </span>
                    </td>
                    {cell(s?.best, tops.best, seconds(s?.best))}
                    <td>{s && lead != null && s.best > lead ? signed(s.best - lead) : ""}</td>
                    {cell(s?.average, tops.average, seconds(s?.average))}
                    {cell(s?.best5, tops.best5, seconds(s?.best5))}
                    {cell(s?.best3_run, tops.run, seconds(s?.best3_run))}
                    {cell(s?.consistency, tops.con, (s?.consistency ?? 0).toFixed(1) + "%")}
                    {cell(c?.top_speed, tops.speed, speed?.toFixed(1) ?? "—")}
                    {cell(c?.max_g, tops.g, (c?.max_g ?? 0).toFixed(2))}
                    <td>{s?.laps ?? 0}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="rt-note">
            Top speed in {unit} and max G must hold for at least 0.1 s, so one bad frame cannot set a record.
            {rows.some((r) => r.c?.stats?.consistency == null) && " Consistency needs three clean laps."}
          </p>
        </div>
      ) : (
        <div className="rt-card">
          <p className="rt-note">Set a finish line to see lap times.</p>
        </div>
      )}
      {mine.length > 0 && (
        <div className="rt-card">
          <div className="rt-head">
            <h3>Every lap by {focus.name}</h3>
            <div className="rt-legend">
              <span><i style={{ background: "var(--best)" }} />Fastest of all</span>
              <span><i style={{ background: "var(--positive)" }} />Best for this car</span>
              <span><i style={{ background: "#5b6c86" }} />Clean lap</span>
              <span><i style={{ background: "var(--amber)" }} />Mistake or check</span>
            </div>
          </div>
          <div className="lap-bars">
            {mine.map((lap, i) => {
              const h = 16 + ((lap.lap_time - base) / (hi - base)) * 104;
              return (
                <button
                  key={lap.lap_number}
                  type="button"
                  data-kind={barKind(lap, i)}
                  aria-pressed={lap === shown}
                  aria-label={`Replay lap ${lap.lap_number}, ${seconds(lap.lap_time)} s`}
                  onClick={() => onLap(focus.id, lap)}
                >
                  <span>{lap.lap_time.toFixed(2)}</span>
                  <span className="bar" style={{ height: h }} />
                  <small>{lap.lap_number}</small>
                </button>
              );
            })}
          </div>
          <p className="rt-note">Pick a lap to replay it. Taller bars are slower laps.</p>
        </div>
      )}
    </>
  );
}

function NeedsScale() {
  return (
    <div className="rt-card">
      <p className="rt-note">
        Comparing along the track needs the floor scale and a finish line, and at least one full lap.
      </p>
    </div>
  );
}

function CompareTab({ result, focus, shown, compare, frame, onInspect, onShowFrame }: Props & { frame: number }) {
  const { unit } = useReplayDisplay();
  const ch = result.chrono;
  const a = shown && trace(ch, { car: focus.id, lap: shown.lap_number });
  const b = trace(ch, compare);
  const rival = result.cars.find((c) => c.id === compare?.car);
  if (!result.calibration || !shown) return <NeedsScale />;
  if (!ch?.distance || !ch.length)
    return (
      <div className="rt-card">
        <p>Studio needs a reference lap with clear crossings and a reliable path. Check the finish line and tracking coverage above.</p>
      </div>
    );
  if (!a || !b || !rival || !compare)
    return (
      <div className="rt-card">
        <p>Compare needs two laps with enough tracked positions. Choose another lap above or track a longer interval.</p>
      </div>
    );

  const elapsed = traceSeconds(shown, frame);
  const position = positionAt(a, elapsed ?? 0);
  const distance = valueAt(ch.distance, position).toFixed(2) + " m";
  const gap = signed((elapsed ?? 0) - valueAt(b.time, position)) + " s";
  const color = carColor(focus.id);
  const n = a.time.length - 1;
  return (
    <div className="rt-card">
      <div className="rt-head">
        <h3>{focus.name} lap {shown.lap_number} against {rival.name} lap {compare.lap}</h3>
        <div className="rt-legend">
          <span><i style={{ background: color }} />{focus.name} · Lap {shown.lap_number}</span>
          <span><i style={{ background: "#fff" }} />{rival.name} · Lap {compare.lap}</span>
        </div>
      </div>
      <div className="compare-readout">
        {elapsed == null ? <span>Choose a point on the chart to inspect this lap.</span> : (
          <>
            <b>{distance}</b>
            <span style={{ color }}>{focus.name} L{shown.lap_number} · {speedLabel(valueAt(a.speed, position), unit)}</span>
            <span>{rival.name} L{compare.lap} · {speedLabel(valueAt(b.speed, position), unit)}</span>
            <strong className="compare-gap">Gap {gap}</strong>
            <button type="button" className="text-btn" onClick={onShowFrame}>Show frame {frame}</button>
          </>
        )}
      </div>
      <div className="compare-plot">
        <ComparisonPlot a={a} b={b} length={ch.length} corners={ch.corners}
          color={color} name={focus.name} otherName={rival.name} />
        {elapsed != null && <i style={{ left: (position / n) * 100 + "%" }} />}
        <input type="range" min={0} max={n} value={Math.round(position)}
          aria-label="Position along the lap" aria-valuetext={distance + ", gap " + gap}
          onChange={(e) => onInspect(shown, a.time[e.currentTarget.valueAsNumber])}
          onClick={(e) => { if (e.currentTarget.valueAsNumber === 0) onInspect(shown, 0); }}
        />
      </div>
      <p className="rt-note">Drag across either curve to pause the video at that point. The top chart shows speed. A positive gap below means the selected lap is slower.</p>
    </div>
  );
}

const ComparisonPlot = memo(function ComparisonPlot({ a, b, length, corners, color, name, otherName }: {
  a: LapTrace;
  b: LapTrace;
  length: number;
  corners: Chrono["corners"];
  color: string;
  name: string;
  otherName: string;
}) {
  const { unit } = useReplayDisplay();
  const W = 900,
    top = 28,
    speedH = 150,
    gapTop = 226,
    gapH = 90,
    n = a.time.length - 1;
  const x = (i: number) => (i / n) * W;
  const vmax = Math.max(0.01, ...a.speed, ...b.speed) * 1.08;
  const vy = (v: number) => top + speedH - (v / vmax) * speedH;
  const gap = gapTrace(a, b);
  const gmax = Math.max(0.05, ...gap.map(Math.abs));
  const gy = (g: number) => gapTop + gapH / 2 - (g / gmax) * (gapH / 2);
  const line = (ys: number[]) => ys.map((y, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y.toFixed(1)).join("");
  const at = (d: number) => (d / length) * W;
  return (
      <svg className="chart" viewBox={`0 0 ${W} ${gapTop + gapH + 24}`} role="img"
        aria-label={`Speed and time gap along the lap, ${name} against ${otherName}`}>
        {corners?.map((c) => (
          <g key={c.name}>
            <path d={`M${at(c.distance)} 4V${gapTop + gapH}`} stroke="var(--line)" strokeDasharray="3 4" />
            <text x={at(c.distance) + 4} y={14}>{c.name}</text>
          </g>
        ))}
        <path d={line(b.speed.map(vy))} fill="none" stroke="#fff" strokeOpacity=".7" strokeWidth="2" />
        <path d={line(a.speed.map(vy))} fill="none" stroke={color} strokeWidth="2.5" />
        <text x={W - 4} y={top - 6} textAnchor="end">Top {(displaySpeed(vmax / 1.08, unit) ?? 0).toFixed(0)} {unit}</text>
        <path d={`M0 ${gy(0)}H${W}`} stroke="var(--line)" />
        <path d={line(gap.map(gy))} fill="none" stroke="var(--amber)" strokeWidth="2" />
        <text x={4} y={gapTop - 10}>Time lost above zero</text>
        <text x={W - 4} y={gy(gap[n]) - 6} textAnchor="end">{signed(gap[n])} s</text>
      </svg>
  );
});

function BrakingTab({ result, focus, compare }: Props) {
  const { unit } = useReplayDisplay();
  const ch = result.chrono;
  const mine = ch?.cars[focus.id];
  const rival = compare && result.cars.find((c) => c.id === compare.car);
  if (!ch?.corners?.length || !mine || !Object.keys(mine.laps).length) return <NeedsScale />;
  const cleanSet = (car: ResultCar) => {
    const c = ch.cars[car.id];
    return car.laps
      .filter((l, i) => c?.stats?.clean[i] !== false && c?.laps[l.lap_number])
      .map((l) => c!.laps[l.lap_number]);
  };
  const laps = cleanSet(focus);
  const theirs = rival && rival.id !== focus.id ? cleanSet(rival) : [];
  const all = Object.values(ch.cars).flatMap((c) => Object.values(c.laps).flatMap((l) => l.brakes.map((b) => b.before)));
  const far = Math.max(1, ...all) * 1.1;
  const X = (d: number) => 232 - (Math.min(far, d) / far) * 224;
  return (
    <div className="rt-card">
      <div className="rt-head">
        <h3>Where {focus.name} slows for each corner</h3>
        <div className="rt-legend">
          <span><i style={{ background: "var(--accent)" }} />{focus.name} average</span>
          {theirs.length > 0 && <span><i style={{ background: "#fff" }} />{rival!.name} average</span>}
        </div>
      </div>
      <p className="rt-note" style={{ marginTop: 0, marginBottom: 12 }}>
        Each dot is one lap. Tight dots mean you hit the same point every time.
      </p>
      <div className="corner-cards">
        {ch.corners.map((corner, k) => {
          const d = laps.map((l) => l.brakes[k].before);
          if (!d.length) return null;
          const spread = sd(d);
          const verdict = spread < 0.2 ? "steady" : spread < 0.4 ? "varies" : "mixed";
          const other = theirs.length ? mean(theirs.map((l) => l.brakes[k].before)) : undefined;
          return (
            <div className="corner-card" key={corner.name}>
              <header>
                <strong>{corner.name}</strong>
                <span data-verdict={verdict}>
                  {verdict === "steady" ? "Repeatable" : verdict === "varies" ? "Varies" : "Very mixed"}
                </span>
              </header>
              <svg viewBox="0 0 240 64" className="chart" aria-hidden="true">
                <path d="M0 44H240" stroke="var(--line)" strokeWidth="2" />
                {d.map((v, i) => (
                  <circle key={i} cx={X(v)} cy={30 - (i % 3) * 9} r="5" fill={carColor(focus.id)} fillOpacity=".75" />
                ))}
                {other != null && <path d={`M${X(other)} 4V50`} stroke="#fff" strokeWidth="3" />}
                <path d={`M${X(mean(d))} 4V50`} stroke="var(--accent)" strokeWidth="3" />
                <text x="0" y="62">Earlier</text>
                <text x="240" y="62" textAnchor="end">Corner</text>
              </svg>
              <footer>
                <span><b>{mean(d).toFixed(1)}</b> m before</span>
                <span>
                  <b>{(displaySpeed(mean(laps.map((l) => l.brakes[k].min_speed)), unit) ?? 0).toFixed(1)}</b> {unit} min
                </span>
              </footer>
            </div>
          );
        })}
      </div>
      <p className="rt-note">
        Worked out from the car's speed in the video, so lifting off and braking look the same.
      </p>
    </div>
  );
}

function ConsistencyTab({ result, focus, personalBest, onLap, onInspect, onShowFrame }: Props) {
  const ch = result.chrono;
  const cars = result.cars.filter((c) => c.laps.length);
  if (!cars.length)
    return (
      <div className="rt-card">
        <p className="rt-note">Set a finish line to see lap times.</p>
      </div>
    );
  const cleanTimes = cars.flatMap((c) =>
    c.laps.filter((_, i) => ch?.cars[c.id]?.stats?.clean[i] !== false).map((l) => l.lap_time),
  );
  const lo = Math.min(...cleanTimes) - 0.1,
    hi = Math.max(...cleanTimes) + 0.1;
  const X = (t: number) => 10 + Math.min(1, (t - lo) / (hi - lo)) * 880;
  const scores = cars.map((c) => ch?.cars[c.id]?.stats?.consistency ?? null);
  const topScore = Math.max(...scores.filter((s): s is number => s != null));
  const mine = ch?.cars[focus.id];
  const ideal = mine?.ideal;
  return (
    <div className="consistency">
      <div className="rt-card">
        <div className="rt-head">
          <h3>How repeatable is each car?</h3>
          <p>Every dot is a lap. A shorter band is more consistent.</p>
        </div>
        {cars.map((car, ci) => {
          const st = ch?.cars[car.id]?.stats;
          return (
            <div className="strip-row" key={car.id}>
              <div>
                <span>{car.name}</span>
                <b className={scores[ci] != null && scores[ci] === topScore && cars.length > 1 ? "top" : undefined}>
                  {scores[ci] == null ? "—" : scores[ci]!.toFixed(1) + "%"}
                </b>
              </div>
              <svg className="chart" viewBox="0 0 900 40" role="img" aria-label={`Lap times for ${car.name}`}>
                <path d="M10 20H890" stroke="var(--line)" />
                {car.laps.map((lap, i) => {
                  const clean = st?.clean[i] !== false;
                  return (
                    <circle
                      key={lap.lap_number}
                      cx={X(lap.lap_time)}
                      cy={20}
                      r={7}
                      fill={clean ? carColor(car.id) : "none"}
                      fillOpacity=".7"
                      stroke={clean ? "none" : "var(--amber)"}
                      strokeWidth="2"
                      style={{ cursor: "pointer" }}
                      onClick={() => onLap(car.id, lap)}
                    >
                      <title>{`Lap ${lap.lap_number} · ${seconds(lap.lap_time)} s`}</title>
                    </circle>
                  );
                })}
              </svg>
            </div>
          );
        })}
        <p className="rt-note">Laps more than 7% slower than usual are outlined and left out of the score.</p>
      </div>
      <div className="rt-card">
        <div className="rt-head">
          <h3>Ideal lap for {focus.name}</h3>
          <p>Pick a sector to see where your best time came from.</p>
        </div>
        {ideal && personalBest ? (
          <>
            <div className="ideal-time">
              <strong>{seconds(ideal.time)}</strong>
              <span>{seconds(personalBest.lap_time - ideal.time)} s quicker than your best</span>
            </div>
            <div className="ideal-parts">
              {ideal.sectors.map((s, k) => {
                const lap = focus.laps.find((l) => l.lap_number === s.lap);
                const source = mine?.laps[s.lap];
                return (
                  <button key={k} type="button" disabled={!lap || !source}
                    onClick={() => {
                      if (!lap || !source) return;
                      onInspect(lap, sectorStart(source, k));
                      onShowFrame();
                    }}>
                    Sector {k + 1}
                    <b>{seconds(s.time)}</b>
                    Lap {s.lap}
                  </button>
                );
              })}
            </div>
          </>
        ) : (
          <p className="rt-note">Needs the floor scale and a full lap.</p>
        )}
      </div>
    </div>
  );
}
