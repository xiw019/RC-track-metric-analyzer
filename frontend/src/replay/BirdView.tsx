import { useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent } from "react";
import {
  Clock3,
  Download,
  Flag,
  Grid3X3,
  LoaderCircle,
  Maximize,
  Minimize,
  Route,
} from "lucide-react";
import type { BirdProjection, Point, ResultCar, Sample, Lap } from "../types";
import { bySamples, frameRange } from "./paths";
import { drawEstimates, estimateGaps, between, type Estimate } from "./estimatedPath";
import {
  accelerationText, displaySpeed, measuredSpeedColor, speedCeiling, speedColor, speedFraction,
  speedLabel, speedStops, trendFor, trends, unknownSpeed,
  type DisplaySettings, type PathMode,
} from "./speedColors";
import { useReplayDisplay } from "./ReplayDisplay";
import { PathLegend, paintLegend } from "./PathLegend";
import "./bird-view.css";
import { GAIN, LOSS } from "./chrono";

const sessionPaths = bySamples(buildPaths);
export const overheadPath = (car: ResultCar) => sessionPaths(car.samples).outline;

type Props = {
  lap?: Lap;
  car: ResultCar;
  cars: ResultCar[];
  view: BirdProjection;
  frame: number;
  fps: number;
  seek: (n: number) => void;
  onFinish?: () => void;
  /** Gain or loss against another lap, and where the car started braking. */
  marks?: Marks;
};
export type Marks = { line: Point[]; colors: string[]; dots: Point[] };
function paintMarks(ctx: CanvasRenderingContext2D, marks: Marks, unit: number) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(5,9,14,.85)";
  ctx.lineWidth = 7 * unit;
  ctx.beginPath();
  marks.line.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
  ctx.stroke();
  ctx.lineWidth = 4 * unit;
  for (let i = 1; i < marks.line.length; i++) {
    ctx.strokeStyle = marks.colors[i];
    ctx.beginPath();
    ctx.moveTo(...marks.line[i - 1]);
    ctx.lineTo(...marks.line[i]);
    ctx.stroke();
  }
  const r = 6 * unit;
  for (const [x, y] of marks.dots) {
    ctx.beginPath();
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r, y);
    ctx.lineTo(x, y + r);
    ctx.lineTo(x - r, y);
    ctx.closePath();
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = "#0e131b";
    ctx.lineWidth = 2 * unit;
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}
type Located = Sample & { bev: Point };
const located = (s?: Sample): s is Located =>
  !!(s?.observed && s.bev && s.bev.every(Number.isFinite));
const clock = (time: number) => {
  const ms = Math.round(time * 1000);
  return (
    String(Math.floor(ms / 60000)).padStart(2, "0") +
    ":" +
    String(Math.floor(ms / 1000) % 60).padStart(2, "0") +
    "." +
    String(ms % 1000).padStart(3, "0")
  );
};
function scaleBar(ppm: number, target: number) {
  if (!(ppm > 0)) return null;
  const metres = target / ppm,
    decade = 10 ** Math.floor(Math.log10(metres));
  const step = metres / decade >= 5 ? 5 : metres / decade >= 2 ? 2 : 1;
  const value = Number((step * decade).toPrecision(3));
  return { length: value * ppm, label: value + " m" };
}
const connected = (a: Located, b: Located) =>
  a.frame + 1 === b.frame && b.state !== "corrected";

function buildPaths(data: Sample[]) {
  const outline = new Path2D();
  const positions = new Map<number, Located>();
  let previous: Located | undefined;
  for (const sample of data) {
    if (!located(sample)) {
      previous = undefined;
      continue;
    }
    positions.set(sample.frame, sample);
    if (previous && connected(previous, sample)) {
      outline.moveTo(...previous.bev);
      outline.lineTo(...sample.bev);
    }
    previous = sample;
  }
  return { outline, positions };
}

// Stroke in time order so the most recent lap stays on top at crossings.
function paintTrack(
  ctx: CanvasRenderingContext2D,
  positions: Map<number, Located>,
  max: number | null,
  mode: PathMode,
) {
  let previous: Located | undefined;
  let from: number | null = null;
  for (const sample of positions.values()) {
    const to = mode === "speed" ? speedFraction(sample.speed, max) : null;
    if (previous && connected(previous, sample)) {
      if (mode === "trend") {
        ctx.strokeStyle = trendFor(sample).color;
      } else if (from == null || to == null) {
        ctx.strokeStyle = unknownSpeed;
      } else if (Math.abs(to - from) < 1 / 60) {
        // Tiny changes need no individual canvas gradient.
        ctx.strokeStyle = speedColor((from + to) / 2);
      } else {
        const gradient = ctx.createLinearGradient(...previous.bev, ...sample.bev);
        gradient.addColorStop(0, speedColor(from));
        for (let i = 1; i < speedStops.length - 1; i++) {
          const t = (i / (speedStops.length - 1) - from) / (to - from);
          if (t > 0 && t < 1) gradient.addColorStop(t, speedStops[i]);
        }
        gradient.addColorStop(1, speedColor(to));
        ctx.strokeStyle = gradient;
      }
      ctx.beginPath();
      ctx.moveTo(...previous.bev);
      ctx.lineTo(...sample.bev);
      ctx.stroke();
    }
    previous = sample;
    from = to;
  }
}

function drawGrid(
  ctx: CanvasRenderingContext2D,
  view: BirdProjection,
  pixel: number,
) {
  const step = view.ppm / 2;
  if (!(step >= 5 * pixel) || !view.gridOrigin?.every(Number.isFinite)) return;
  const [ox, oy] = view.gridOrigin;
  const start = (n: number) => ((n % step) + step) % step;
  ctx.save();
  ctx.beginPath();
  for (let x = start(ox); x <= view.width; x += step) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, view.height);
  }
  for (let y = start(oy); y <= view.height; y += step) {
    ctx.moveTo(0, y);
    ctx.lineTo(view.width, y);
  }
  ctx.lineWidth = 2 * pixel;
  ctx.strokeStyle = "rgba(6,11,18,.30)";
  ctx.stroke();
  ctx.lineWidth = pixel;
  ctx.strokeStyle = "rgba(245,250,255,.48)";
  ctx.stroke();
  ctx.restore();
}
function paint(
  ctx: CanvasRenderingContext2D,
  view: BirdProjection,
  paths: ReturnType<typeof buildPaths> | null,
  max: number | null,
  mode: PathMode,
  unit: number,
  estimates: Estimate[],
) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (paths) {
    ctx.strokeStyle = "rgba(5,9,14,.85)";
    ctx.lineWidth = 6 * unit;
    ctx.stroke(paths.outline);
    ctx.lineWidth = 3.1 * unit;
    paintTrack(ctx, paths.positions, max, mode);
    drawEstimates(ctx, estimates, 2.5 * unit);
  }
  // A saved timing line stays visible when the driver hides the racing path.
  if (view.finish.length === 2) {
    ctx.lineCap = "butt";
    ctx.beginPath();
    ctx.moveTo(...view.finish[0]);
    ctx.lineTo(...view.finish[1]);
    ctx.strokeStyle = "#11141c";
    ctx.lineWidth = 6 * unit;
    ctx.stroke();
    ctx.lineWidth = 3.5 * unit;
    ctx.setLineDash([5 * unit, 5 * unit]);
    ctx.strokeStyle = "#ffbd5b";
    ctx.stroke();
  }
  ctx.restore();
}
function savePng(
  image: HTMLImageElement,
  view: BirdProjection,
  car: ResultCar,
  paths: ReturnType<typeof buildPaths>,
  max: number | null,
  display: DisplaySettings,
  grid: boolean,
  interval: string,
  estimates: Estimate[],
  failed: () => void,
) {
  // Use an independent export canvas so hidden layers or UI state never leak into the map.
  const canvas = document.createElement("canvas");
  const W = Math.round(
    Math.min(
      3600,
      Math.max(1280, view.width),
      (3000 * view.width) / view.height,
    ),
  );
  const H = Math.round((W * view.height) / view.width);
  const width = Math.max(W, 1050),
    left = (width - W) / 2,
    unit = width / 1280;
  canvas.width = width;
  canvas.height = H + Math.round(88 * unit);
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    failed();
    return;
  }
  ctx.fillStyle = "#111419";
  ctx.fillRect(0, 0, width, canvas.height);
  ctx.drawImage(image, left, 0, W, H);
  ctx.save();
  ctx.translate(left, 0);
  ctx.scale(W / view.width, H / view.height);
  if (grid) drawGrid(ctx, view, view.width / W);
  paint(ctx, view, paths, max, display.mode, ((Math.max(W, 900) / 1000) * view.width) / W, estimates);
  ctx.restore();
  ctx.scale(unit, unit);
  const y = H / unit;
  ctx.textBaseline = "middle";
  ctx.font = "bold 19px 'Segoe UI', sans-serif";
  ctx.fillStyle = "#fff";
  ctx.fillText("RC TRACK STUDIO   /   " + car.name + interval, 24, y + 29, 455);
  ctx.font = "16px 'Segoe UI', sans-serif";
  ctx.fillStyle = "#aeb6c1";
  ctx.fillText(
    (display.mode === "trend"
      ? "Overhead   ·   Acceleration trend ±" + view.threshold + " m/s²"
      : "Overhead   ·   Speed (" + display.unit + ")") +
      (estimates.length ? "   ·   Dashed = estimated" : "") +
      (grid && (view.ppm * W) / view.width >= 10 ? "   ·   50 cm grid" : ""),
    24,
    y + 60,
    449,
  );
  paintLegend(ctx, y, max, display);
  const scale = scaleBar((view.ppm * W) / view.width / unit, 165);
  if (scale) {
    ctx.fillStyle = "#f7f8fa";
    ctx.textAlign = "center";
    ctx.fillText(scale.label, 1146, y + 32);
    const x0 = 1146 - scale.length / 2;
    ctx.fillRect(x0, y + 54, scale.length, 2);
    ctx.fillRect(x0, y + 46, 2, 10);
    ctx.fillRect(x0 + scale.length - 2, y + 46, 2, 10);
  }
  canvas.toBlob((blob) => {
    if (!blob) {
      failed();
      return;
    }
    const a = document.createElement("a"),
      url = URL.createObjectURL(blob);
    a.href = url;
    a.download = "RC-Track-BEV-Car-" + car.id + ".png";
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 10000);
  }, "image/png");
}

export default function BirdView({ car, cars, view, frame, fps, seek, lap, onFinish, marks }: Props) {
  const root = useRef<HTMLElement>(null),
    image = useRef<HTMLImageElement>(null),
    overlay = useRef<HTMLCanvasElement>(null);
  const [loaded, setLoaded] = useState(""),
    [broken, setBroken] = useState(""),
    [exportError, setExportError] = useState(false);
  const [full, setFull] = useState(false),
    [theater, setTheater] = useState(false),
    [grid, setGrid] = useState(false),
    [recent, setRecent] = useState(false),
    [show, setShow] = useState(true);
  const [width, setWidth] = useState(0);
  const [cursor, setCursor] = useState<Located>();
  const { mode, unit } = useReplayDisplay();
  const max = speedCeiling(cars);
  const paths = useMemo(
    () => sessionPaths(lap ? frameRange(car.samples, lap.start_frame, lap.end_frame) : car.samples),
    [car.samples, lap],
  );
  const end = recent ? frame : null;
  const start = end === null ? lap?.start_frame ?? 0 : Math.max(lap?.start_frame ?? 0, end - Math.floor(5 * fps));
  const visible = useMemo(() => {
    if (end === null) return paths;
    const subset = [];
    for (let i = start; i <= end; i++) {
      const found = paths.positions.get(i);
      if (found) subset.push(found);
    }
    return buildPaths(subset);
  }, [paths, start, end]);
  const gaps = useMemo(
    () => estimateGaps(car.samples, fps, car.stats.top_speed, view.ppm),
    [car, fps, view.ppm],
  );
  const estimates = useMemo(() => {
    const stop = end ?? lap?.end_frame ?? Infinity;
    return between(gaps, start, stop).filter(g => g.start >= start && g.end <= stop);
  }, [gaps, start, end, lap]);
  const gridAvailable =
    !!view.gridOrigin?.every(Number.isFinite) &&
    (view.ppm * width) / view.width >= 10;
  const sample = paths.positions.get(frame);
  const valid = sample !== undefined;
  const fraction = speedFraction(sample?.speed, max);
  const speed = displaySpeed(sample?.speed, unit);
  const trend = trendFor(sample);
  const ink = mode === "trend" ? trend.color : speedColor(fraction);
  const reading = (point: Located) => {
    if (mode === "speed") return speedLabel(point.speed, unit);
    const status = trendFor(point);
    return status === trends.unknown
      ? "No trend data"
      : status.label + " · " + accelerationText(point.accel) + " m/s²";
  };
  const ready = loaded === view.image,
    failed = broken === view.image;
  const scale = scaleBar(
    (view.ppm * width) / view.width,
    Math.min(78, width * 0.145),
  );
  useEffect(() => {
    const ro = new ResizeObserver(([entry]) =>
      setWidth(entry.contentRect.width),
    );
    ro.observe(overlay.current!);
    const change = () => setFull(document.fullscreenElement === root.current);
    document.addEventListener("fullscreenchange", change);
    return () => {
      ro.disconnect();
      document.removeEventListener("fullscreenchange", change);
    };
  }, []);
  const enlarge = async () => {
    if (theater) {
      setTheater(false);
      return;
    }
    if (full) {
      await document.exitFullscreen();
      return;
    }
    try {
      await root.current?.requestFullscreen();
    } catch {
      setTheater(true);
    }
  };
  useEffect(() => {
    if (!width) return;
    const canvas = overlay.current!,
      ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, view.width, view.height);
    if (grid) drawGrid(ctx, view, view.width / width);
    const unit = view.width / Math.max(480, width);
    paint(ctx, view, show && !marks ? visible : null, max, mode, unit, estimates);
    if (show && marks) paintMarks(ctx, marks, unit);
  }, [visible, view, width, grid, show, max, mode, marks, estimates]);
  useEffect(() => {
    setCursor(undefined);
    setExportError(false);
  }, [car, view.image, show, recent]);
  const nearest = (e: MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) * view.width) / rect.width,
      y = ((e.clientY - rect.top) * view.height) / rect.height;
    let best: Located | undefined,
      limit = ((24 * view.width) / rect.width) ** 2;
    for (const s of visible.positions.values()) {
      const d = (s.bev[0] - x) ** 2 + (s.bev[1] - y) ** 2;
      if (d < limit) {
        limit = d;
        best = s;
      }
    }
    return best;
  };
  const pos = ([x, y]: Point) => ({
    left: (100 * x) / view.width + "%",
    top: (100 * y) / view.height + "%",
  });
  const save = () => {
    setExportError(false);
    try {
      const interval = (lap ? "   ·   Lap "+lap.lap_number : "") + (recent
        ? "   ·   " + clock(start / fps) + " – " + clock(frame / fps)
        : "");
      savePng(image.current!, view, car, visible, max, { mode, unit }, grid, interval, estimates, () =>
        setExportError(true),
      );
    } catch {
      setExportError(true);
    }
  };
  const screenLabel = full || theater ? "Exit full screen" : "Full screen";
  return (
    <section
      ref={root}
      className={"bird-player" + (theater ? " bv-theater" : "")}
      aria-label="Overhead track view"
      onKeyDown={(e) => {
        if (theater && e.key === "Escape") setTheater(false);
      }}
    >
      <div className="bv-top">
        <h3>Overhead</h3>
        <div className="bv-reading" title={valid ? reading(sample) : "No position"}>
          <i style={{ background: ink }} />
          {!valid ? (
            <span>No position</span>
          ) : mode === "trend" ? (
            trend === trends.unknown ? <span>No trend</span> : (
              <>
                <span className="bv-phase">{trend.label}</span>
                <strong>{accelerationText(sample.accel)} <small>m/s²</small></strong>
              </>
            )
          ) : speed != null ? (
            <strong>{speed.toFixed(1)} <small>{unit}</small></strong>
          ) : (
            <span>No speed</span>
          )}
        </div>
        <div className="bv-actions">
          <button
            type="button"
            className="bv-finish"
            aria-label="Set finish line on overhead map"
            title="Set finish line on overhead map"
            disabled={!ready || !onFinish}
            onClick={onFinish}
          >
            <Flag size={15} />
            <span>Finish line</span>
          </button>
          <button
            type="button"
            aria-label="Download overhead map as PNG"
            disabled={!ready}
            title={mode === "trend" ? "Download the acceleration map" : "Download the speed map"}
            onClick={save}
          >
            <Download size={16} />
            <span>PNG</span>
          </button>
          <button
            type="button"
            aria-label={screenLabel}
            title={screenLabel}
            onClick={enlarge}
          >
            {full || theater ? <Minimize size={17} /> : <Maximize size={17} />}
          </button>
        </div>
      </div>
      <div className="bv-stage">
        <div
          className="bv-map"
          style={{
            width: "min(100cqw, " + (100 * view.width) / view.height + "cqh)",
            aspectRatio: view.width + "/" + view.height,
          }}
        >
          <img
            ref={image}
            key={view.image}
            draggable={false}
            src={view.image}
            alt="Track seen from above"
            onLoad={() => {
              setLoaded(view.image);
              setBroken("");
            }}
            onError={() => {
              setBroken(view.image);
              setLoaded("");
            }}
          />
          <canvas
            ref={overlay}
            width={view.width}
            height={view.height}
            aria-label="Click the path to seek to that frame"
            style={{
              pointerEvents: show ? "auto" : "none",
            }}
            onMouseMove={(e) => setCursor(nearest(e))}
            onMouseLeave={() => setCursor(undefined)}
            onClick={(e) => {
              const hit = nearest(e);
              if (hit) {
                seek(hit.frame);
                setCursor(undefined);
              }
            }}
          />
          {valid && (
            <div
              className="bv-pin"
              style={{ ...pos(sample.bev), background: ink }}
            />
          )}
          {show && cursor && visible.positions.has(cursor.frame) && (
            <div className="bv-hover" style={{ ...pos(cursor.bev), background: mode === "trend" ? trendFor(cursor).color : measuredSpeedColor(cursor.speed, max) }}>
              <span
                style={{
                  transform:
                    "translate(" +
                    (cursor.bev[0] < view.width * 0.16
                      ? "-10%"
                      : cursor.bev[0] > view.width * 0.84
                        ? "-90%"
                        : "-50%") +
                    "," +
                    (cursor.bev[1] < view.height * 0.2
                      ? "17px"
                      : "calc(-100% - 9px)") +
                    ")",
                }}
              >
                F{cursor.frame} · {reading(cursor)}
              </span>
            </div>
          )}
        </div>
        {(!ready || exportError) && (
          <div className="bv-status" role="status">
            {exportError ? (
              "Couldn’t export the map. Try again."
            ) : failed ? (
              "Couldn’t load the map. Check the calibration or reload."
            ) : (
              <>
                <LoaderCircle className="bv-spinner" size={17} />
                Loading overhead map…
              </>
            )}
          </div>
        )}
      </div>
      <div className="bv-footer">
        {marks ? (
          <div className="gain-legend" aria-label="Path colours">
            <span><i style={{ background: GAIN }} />Gaining</span>
            <span><i style={{ background: LOSS }} />Losing</span>
            <span><i className="diamond" />Brake point</span>
          </div>
        ) : (
          <PathLegend max={max} fraction={fraction} threshold={view.threshold} />
        )}
        <div className="bv-options">
          <button
            type="button"
            aria-label="Show the color-coded path"
            title={show ? "Hide path" : "Show path"}
            aria-pressed={show}
            onClick={() => setShow(!show)}
          >
            <Route size={16} />
            <span>Path</span>
          </button>
          <button
            type="button"
            aria-label="Show only the last 5 seconds"
            title={
              recent ? "Show the entire path" : "Show only the last 5 seconds"
            }
            aria-pressed={recent}
            onClick={() => {
              setRecent(!recent);
              setShow(true);
            }}
          >
            <Clock3 size={16} />
            <span>Last 5 s</span>
          </button>
          <button
            type="button"
            aria-label="Show 50 cm grid"
            title={
              gridAvailable
                ? "Toggle 50 cm grid"
                : "Grid unavailable at this scale. Try full screen."
            }
            aria-pressed={grid && gridAvailable}
            disabled={!gridAvailable}
            onClick={() => setGrid(!grid)}
          >
            <Grid3X3 size={16} />
            <span>50 cm grid</span>
          </button>
          {show && <small>Click the path to seek</small>}
          {scale && (
            <div className="bv-scale">
              <i style={{ width: scale.length }} />
              {scale.label}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
