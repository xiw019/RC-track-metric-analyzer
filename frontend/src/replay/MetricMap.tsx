import {
  drawEstimates,
  estimatedPosition,
  nearestEstimate,
  type Estimate,
} from "./estimatedPath";
import { useLayoutEffect, useRef, useState } from "react";
import {
  Layers,
  Route,
  Minus,
  Plus,
  Maximize,
  Minimize,
  ChevronsUpDown,
} from "lucide-react";
import type { BirdProjection, Lap, ResultCar, Point } from "../types";
import {
  brakeColor,
  brakeMin,
  brakeMax,
  brakeStops,
  nearestPoint,
  type TracePoint,
} from "./metricTrace";
import {
  speedColor,
  speedFraction,
  speedLabel,
  speedRamp,
  trendFor,
  trends,
} from "./speedColors";
import { useReplayDisplay } from "./ReplayDisplay";
import { carColor, frameRange } from "./paths";
import { traceSeconds, seconds } from "./chrono";
import type { Circuit } from "./circuit";
import { drawCircuit } from "./circuitLayer";

type Props = {
  brake: boolean;
  circuit?: Circuit;
  onPhoto?: (image: HTMLImageElement) => void;
  estimates: Map<number, Estimate[]>;
  segments: Estimate[];
  view: BirdProjection;
  points: TracePoint[];
  cars: ResultCar[];
  car: ResultCar;
  frame: number;
  fps: number;
  lap?: Lap;
  best?: boolean;
  max: number | null;
  seek: (frame: number) => void;
  onCar: (id: number) => void;
  reset: number;
};

const clamp = (v: number, min: number, max: number) =>
  Math.min(max, Math.max(min, v));
const fit = { scale: 1, x: 0, y: 0 };

export default function MetricMap({
  brake,
  circuit,
  onPhoto,
  estimates,
  segments,
  view,
  points,
  cars,
  car,
  frame,
  fps,
  lap,
  best,
  max,
  seek,
  onCar,
  reset,
}: Props) {
  const { unit, mode, changeDisplay } = useReplayDisplay();
  const trend = !brake && mode === "trend";
  const canvas = useRef<HTMLCanvasElement>(null),
    surface = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(
    null,
  );
  const [hover, setHover] = useState<{
    x: number;
    y: number;
    pt: { frame: number; point?: TracePoint };
  }>();
  const [zoom, setZoom] = useState(fit),
    [full, setFull] = useState(false);
  const [failed, setFailed] = useState("");
  const [hiddenMap, setHiddenMap] = useState("");
  const backdrop = !brake && hiddenMap !== view.image ? circuit : undefined;
  function move(scale: number, x: number, y: number) {
    const parent = surface.current!,
      el = canvas.current!;
    const dx = Math.max(0, (el.offsetWidth * scale - parent.clientWidth) / 2),
      dy = Math.max(0, (el.offsetHeight * scale - parent.clientHeight) / 2);
    setZoom({ scale, x: clamp(x, -dx, dx), y: clamp(y, -dy, dy) });
    setHover(undefined);
  }
  function resize(step: number, x = 0, y = 0) {
    const scale = clamp(zoom.scale + step, 1, 5);
    move(
      scale,
      x + ((zoom.x - x) * scale) / zoom.scale,
      y + ((zoom.y - y) * scale) / zoom.scale,
    );
  }
  useLayoutEffect(() => {
    setZoom(fit);
    setFull(false);
  }, [reset, view]);
  useLayoutEffect(() => {
    setHover(undefined);
  }, [points, full]);
  useLayoutEffect(() => {
    if (!full) return;
    const exit = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull(false);
    };
    window.addEventListener("keydown", exit);
    return () => window.removeEventListener("keydown", exit);
  }, [full]);
  useLayoutEffect(() => {
    const el = surface.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      resize(
        -Math.sign(e.deltaY) * 0.25,
        e.clientX - r.left - r.width / 2,
        e.clientY - r.top - r.height / 2,
      );
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [zoom]);

  // Only the position markers move during playback. Keep the two traces cached.
  useLayoutEffect(() => {
    const el = canvas.current!;
    const scale = Math.min(1, 3200 / Math.max(view.width, view.height));
    el.width = Math.round(view.width * scale);
    el.height = Math.round(view.height * scale);
    const ctx = el.getContext("2d")!;
    ctx.scale(scale, scale);
    if (backdrop) drawCircuit(ctx, backdrop);
    ctx.lineCap = "round";
    const weight = view.width / 106;
    function stroke(a: Point, b: Point, color: string, width: number) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.stroke();
    }
    for (let pass = 0; pass < (brake ? 3 : 2); pass++)
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1],
          b = points[i];
        if (!b.join) continue;
        if (!brake) {
          const color = trend
            ? trendFor(b.sample).color
            : speedColor(speedFraction(b.sample.speed, max));
          stroke(
            a.xy,
            b.xy,
            pass ? color : backdrop ? "#101925" : "#263344",
            weight * (pass ? 1 : 2.5),
          );
        } else if (!pass) stroke(a.xy, b.xy, "#101520", weight * 1.85);
        else if (pass === 1) stroke(a.xy, b.xy, "#93a2b3", weight * 0.46);
        else if (a.braking && b.braking) {
          const v = -b.sample.accel!;
          stroke(
            a.xy,
            b.xy,
            brakeColor(v),
            weight * (1.05 + 0.38 * Math.min(1, v / brakeMax)),
          );
        }
      }
    drawEstimates(ctx, segments, weight * 0.8);
    if (view.finish.length === 2) {
      ctx.setLineDash([weight * 0.75, weight * 0.65]);
      stroke(view.finish[0], view.finish[1], "white", weight * 0.44);
    }
  }, [points, segments, view, brake, max, trend, backdrop]);

  function locate(e: React.PointerEvent) {
    const r = canvas.current!.getBoundingClientRect(),
      s = view.width / r.width;
    const x = (e.clientX - r.left) * s,
      y = (e.clientY - r.top) * s;
    const point = nearestPoint(points, x, y, 16 * s);
    const radius = point
      ? Math.min(10 * s, Math.hypot(point.xy[0] - x, point.xy[1] - y))
      : 10 * s;
    const estimated = nearestEstimate(segments, x, y, radius);
    if (estimated !== undefined) return { frame: estimated };
    return point ? { frame: point.sample.frame, point } : undefined;
  }
  const title = brake ? "Overhead" : "Overhead path";
  const label =
    hover &&
    (!hover.pt.point
      ? "Estimated position"
      : brake
        ? hover.pt.point.braking
          ? "Decel " + (-hover.pt.point.sample.accel!).toFixed(1) + " m/s²"
          : "No braking estimate"
        : speedLabel(hover.pt.point.sample.speed, unit));
  return (
    <section className={"tm-map" + (full ? " tm-full" : "")} aria-label={title}>
      <h3>
        {brake ? (
          <Layers size={15} />
        ) : circuit ? (
          <button
            type="button"
            className="tm-circuit"
            aria-label="Virtual track"
            aria-pressed={!!backdrop}
            title={
              backdrop
                ? "Hide virtual track. Amber dashes mark inferred rails."
                : "Show virtual track"
            }
            onClick={() => setHiddenMap(backdrop ? view.image : "")}
          >
            <Layers size={15} />
          </button>
        ) : (
          <Route size={15} />
        )}
        {title}
        <small>
          {lap
            ? (best ? "Best · L" : "Lap ") + lap.lap_number
            : brake && car.laps.length
              ? "Partial lap"
              : "Session"}
        </small>
        {brake ? (
          <span
            className="tm-estimate"
            title="Estimated from video. Coasting and cornering can also slow the car."
          >
            Est. braking
          </span>
        ) : (
          <button
            type="button"
            className="tm-mode"
            title="Switch speed and acceleration trend"
            onClick={() =>
              changeDisplay({ unit, mode: trend ? "speed" : "trend" })
            }
          >
            {trend ? "Trend" : "Speed"}
            <ChevronsUpDown size={13} />
          </button>
        )}
        <button type="button" title="Zoom out" onClick={() => resize(-0.25)}>
          <Minus size={14} />
        </button>
        <button
          type="button"
          className="tm-fit"
          title="Fit view"
          onClick={() => move(1, 0, 0)}
        >
          {Number(zoom.scale.toFixed(2))}×
        </button>
        <button type="button" title="Zoom in" onClick={() => resize(0.25)}>
          <Plus size={14} />
        </button>
        <button
          type="button"
          title={full ? "Restore view" : "Expand view"}
          onClick={() => setFull(!full)}
        >
          {full ? <Minimize size={15} /> : <Maximize size={15} />}
        </button>
      </h3>
      <div
        className="tm-surface"
        ref={surface}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, ox: zoom.x, oy: zoom.y };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) {
            move(zoom.scale, d.ox + e.clientX - d.x, d.oy + e.clientY - d.y);
            return;
          }
          const pt = locate(e),
            r = e.currentTarget.getBoundingClientRect();
          setHover(
            pt
              ? {
                  pt,
                  x: clamp(e.clientX - r.left + 12, 0, r.width - 195),
                  y:
                    e.clientY - r.top < 42
                      ? e.clientY - r.top + 12
                      : e.clientY - r.top - 36,
                }
              : undefined,
          );
        }}
        onPointerLeave={() => setHover(undefined)}
        onLostPointerCapture={() => {
          drag.current = null;
        }}
        onPointerUp={(e) => {
          const d = drag.current;
          drag.current = null;
          if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return;
          const pt = locate(e);
          if (pt) seek(pt.frame);
        }}
      >
        <div
          className="tm-plane"
          style={{
            width: "min(100cqw, " + (100 * view.width) / view.height + "cqh)",
            aspectRatio: view.width + "/" + view.height,
            transform:
              "translate(" +
              zoom.x +
              "px," +
              zoom.y +
              "px) scale(" +
              zoom.scale +
              ")",
          }}
        >
          {brake && failed !== view.image && (
            <img
              key={view.image}
              src={view.image}
              onLoad={(event) => onPhoto?.(event.currentTarget)}
              alt=""
              draggable={false}
              onError={() => setFailed(view.image)}
            />
          )}
          <canvas ref={canvas} />
          {(brake ? cars : [car]).map((other) => {
            const row = frameRange(other.samples, frame, frame)[0];
            const estimated = !row?.observed;
            const where = estimated
              ? estimatedPosition(estimates.get(other.id) ?? [], frame)
              : row.bev;
            if (!where) return null;
            return (
              <button
                key={other.id}
                type="button"
                className="tm-dot"
                data-estimated={estimated || undefined}
                title={other.name + (estimated ? " · Estimated position" : "")}
                aria-pressed={other.id === car.id}
                style={{
                  background: brake ? carColor(other.id) : "white",
                  left: (100 * where[0]) / view.width + "%",
                  top: (100 * where[1]) / view.height + "%",
                  transform:
                    "translate(-50%,-50%) scale(" + 1 / zoom.scale + ")",
                }}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={() => onCar(other.id)}
              />
            );
          })}
        </div>
        {hover && (
          <output style={{ left: hover.x, top: hover.y }}>
            {label} ·{" "}
            {seconds(
              lap ? traceSeconds(lap, hover.pt.frame) : hover.pt.frame / fps,
            )}{" "}
            s
          </output>
        )}
      </div>
      <div className="tm-key">
        {!!segments.length && (
          <span
            className="tm-estimated"
            title="Dashed sections estimate position only"
          >
            Estimated
          </span>
        )}
        {trend ? (
          Object.values(trends)
            .slice(0, 3)
            .map((t) => (
              <span key={t.label} style={{ color: t.color }}>
                {t.label}
              </span>
            ))
        ) : (
          <>
            {brake ? brakeMin : 0}
            <i
              style={{
                background: brake
                  ? "linear-gradient(to right," + brakeStops.join(",") + ")"
                  : speedRamp,
              }}
            />
            {brake ? brakeMax + "+ m/s²" : speedLabel(max, unit)}
          </>
        )}
      </div>
    </section>
  );
}
