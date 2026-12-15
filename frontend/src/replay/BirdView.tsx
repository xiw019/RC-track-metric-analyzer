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
import "./bird-view.css";

const sessionPaths = bySamples(buildPaths);
export const overheadPath = (car: ResultCar) => sessionPaths(car.samples).outline;

type Props = {
  lap?: Lap;
  car: ResultCar;
  view: BirdProjection;
  frame: number;
  fps: number;
  seek: (n: number) => void;
  onFinish?: () => void;
};
const categories = {
  accel: ["Accelerating", "#60d3a9"],
  decel: ["Decelerating", "#f4867e"],
  steady: ["Steady", "#7ecce6"],
  unknown: ["Unknown", "#abb4c2"],
} as const;
type Phase = keyof typeof categories;
type Located = Sample & { bev: Point };
const located = (s?: Sample): s is Located =>
  !!(s?.observed && s.bev && s.bev.every(Number.isFinite));
const phase = (s: Sample): Phase =>
  s.accel == null ? "unknown" : (s.phase ?? "unknown");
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
function buildPaths(data: Sample[]) {
  // A separate path per continuous run preserves the order of overlapping laps.
  const outline = new Path2D();
  const positions = new Map<number, Located>();
  const runs: { phase: Phase; d: Path2D }[] = [];
  let previous: Located | undefined;
  for (const sample of data) {
    if (!located(sample)) {
      previous = undefined;
      continue;
    }
    positions.set(sample.frame, sample);
    if (
      previous &&
      previous.frame + 1 === sample.frame &&
      sample.state !== "corrected"
    ) {
      const p = phase(sample);
      let run = runs.at(-1);
      if (
        !run ||
        run.phase !== p ||
        phase(previous) !== p ||
        previous.state === "corrected"
      ) {
        run = { phase: p, d: new Path2D() };
        runs.push(run);
      }
      // moveTo also prevents a stroke across a short missing or corrected interval.
      run.d.moveTo(...previous.bev);
      run.d.lineTo(...sample.bev);
      outline.moveTo(...previous.bev);
      outline.lineTo(...sample.bev);
    }
    previous = sample;
  }
  return { outline, runs, positions };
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
  unit: number,
) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (paths) {
    ctx.strokeStyle = "rgba(5,9,14,.85)";
    ctx.lineWidth = 6 * unit;
    ctx.stroke(paths.outline);
    ctx.lineWidth = 3.1 * unit;
    for (const run of paths.runs) {
      ctx.strokeStyle = categories[run.phase][1];
      ctx.stroke(run.d);
    }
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
  grid: boolean,
  interval: string,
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
  paint(ctx, view, paths, ((Math.max(W, 900) / 1000) * view.width) / W);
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
    "Overhead   ·   Acceleration threshold ±" +
      view.threshold +
      " m/s²" +
      (grid && (view.ppm * W) / view.width >= 10 ? "   ·   50 cm grid" : ""),
    24,
    y + 60,
    449,
  );
  Object.values(categories).forEach(([label, color], i) => {
    const x = [496, 652, 810, 924][i];
    ctx.fillStyle = color;
    ctx.fillRect(x, y + 41, 22, 5);
    ctx.fillStyle = "#f7f8fa";
    ctx.fillText(label, x + 30, y + 44);
  });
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

export default function BirdView({ car, view, frame, fps, seek, lap, onFinish }: Props) {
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
  const gridAvailable =
    !!view.gridOrigin?.every(Number.isFinite) &&
    (view.ppm * width) / view.width >= 10;
  const sample = paths.positions.get(frame);
  const valid = sample !== undefined;
  const active = valid ? phase(sample) : "unknown";
  const [label, ink] = categories[active];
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
    paint(ctx, view, show ? visible : null, view.width / Math.max(480, width));
  }, [visible, view, width, grid, show]);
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
      savePng(image.current!, view, car, visible, grid, interval, () =>
        setExportError(true),
      );
    } catch {
      setExportError(true);
    }
  };
  const screenLabel = full || theater ? "Exit full screen" : "Full screen";
  const threshold = "Acceleration threshold ±" + view.threshold + " m/s²";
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
        <div className="bv-reading" style={{ color: ink }} title={threshold}>
          <span className={valid && sample.accel != null ? "bv-phase" : ""}>
            {valid ? label : "No position"}
          </span>
          {valid && sample.accel != null && (
            <strong>
              {sample.accel > 0 ? "+" : ""}
              {sample.accel.toFixed(1)} <small>m/s²</small>
            </strong>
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
            title="Download map with the color-coded path"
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
            <div className="bv-hover" style={pos(cursor.bev)}>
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
                F{cursor.frame}{" "}
                {cursor.accel != null
                  ? " · " +
                    (cursor.accel > 0 ? "+" : "") +
                    cursor.accel.toFixed(1) +
                    " m/s²"
                  : ""}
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
        <div className="bv-legend" aria-label={threshold} title={threshold}>
          {Object.entries(categories).map(([key, [text, color]]) => (
            <span key={key}>
              <i style={{ background: color }} />
              <span>{text}</span>
              {(key === "accel" || key === "decel") && (
                <abbr title={text}>
                  {key === "accel" ? "Accel." : "Decel."}
                </abbr>
              )}
            </span>
          ))}
          <small>±{view.threshold} m/s²</small>
        </div>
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
