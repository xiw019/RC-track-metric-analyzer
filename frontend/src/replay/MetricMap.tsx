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
} from "lucide-react";
import type { BirdProjection, Lap, ResultCar, Point } from "../types";
import {
  nearestPoint,
  type TracePoint,
} from "./metricTrace";
import {
  accelerationText,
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
  photo: boolean;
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
  photo,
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
  const { unit } = useReplayDisplay();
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
  const backdrop = !photo && hiddenMap !== view.image ? circuit : undefined;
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
    for (let pass = 0; pass < 2; pass++)
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1],
          b = points[i];
        if (!b.join) continue;
        const color = !pass
          ? photo || backdrop ? "#101925" : "#263344"
          : photo
            ? speedColor(speedFraction(b.sample.speed, max))
            : trendFor(b.sample).color;
        stroke(a.xy, b.xy, color, weight * (pass ? 1 : photo ? 1.85 : 2.5));
      }
    drawEstimates(ctx, segments, weight * 0.8);
    if (view.finish.length === 2) {
      ctx.setLineDash([weight * 0.75, weight * 0.65]);
      stroke(view.finish[0], view.finish[1], "white", weight * 0.44);
    }
  }, [points, segments, view, photo, max, backdrop]);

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
  const title = photo ? "Bird’s Eye View" : "Simulated Track";
  const sample = hover?.pt.point?.sample;
  const phase = trendFor(sample);
  const label = !sample
    ? "Estimated position"
    : photo
      ? speedLabel(sample.speed, unit)
      : phase === trends.unknown
        ? "No acceleration data"
        : phase.short + " " + accelerationText(sample.accel) + " m/s²";
  return (
    <section className={"tm-map" + (full ? " tm-full" : "")} aria-label={title}>
      <h3>
        {photo ? (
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
            : photo && car.laps.length
              ? "Partial lap"
              : "Session"}
        </small>
        <span
          className="tm-mode"
          title={photo ? "Absolute speed" : "Acceleration and deceleration estimated from video"}
        >
          {photo ? "Speed" : "Accel / Decel"}
        </span>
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
          {photo && failed !== view.image && (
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
          {(photo ? cars : [car]).map((other) => {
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
                  background: photo ? carColor(other.id) : "white",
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
        {!photo ? (
          Object.values(trends)
            .slice(0, 3)
            .map((t) => (
              <span key={t.short} style={{ color: t.color }}>
                {t.label}
              </span>
            ))
        ) : (
          <>
            0
            <i style={{ background: speedRamp }} />
            {speedLabel(max, unit)}
          </>
        )}
      </div>
    </section>
  );
}
