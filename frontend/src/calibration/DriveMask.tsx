import { useEffect, useId, useRef, useState, type MouseEvent } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  CircleOff,
  LoaderCircle,
  Pentagon,
  ScanLine,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import type { BirdProjection, Point } from "../types";
import "./drive-mask.css";

export type DriveMaskData = { outer: Point[]; holes: Point[][] };
type Props = {
  view: BirdProjection & { maskOrigin?: Point };
  value?: DriveMaskData | null;
  onClose: () => void;
  onSave: (mask: DriveMaskData | null) => Promise<void> | void;
};
type Sketch = DriveMaskData & { draft: Point[] };
const empty: Sketch = { outer: [], holes: [], draft: [] };

// Check edges at drawing time, before sending the floor geometry to the server.
function crosses(a: Point, b: Point, c: Point, d: Point) {
  for (const i of [0, 1]) {
    if (
      Math.max(a[i], b[i]) < Math.min(c[i], d[i]) ||
      Math.max(c[i], d[i]) < Math.min(a[i], b[i])
    )
      return false;
  }
  const side = (u: Point, v: Point, p: Point) =>
    (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
  return (
    side(a, b, c) * side(a, b, d) <= 0 && side(c, d, a) * side(c, d, b) <= 0
  );
}
function inside([x, y]: Point, ring: Point[]) {
  let hit = false;
  ring.forEach(([a, b], i) => {
    const [c, d] = ring[(i + 1) % ring.length];
    if (b > y !== d > y && x < a + ((y - b) * (c - a)) / (d - b)) hit = !hit;
  });
  return hit;
}

export function LimitsOutline({ view, value }: { view: BirdProjection; value: DriveMaskData }) {
  if (!view.maskOrigin || !value.outer.length) return null;
  const [ox, oy] = view.maskOrigin;
  return (
    <svg viewBox={`0 0 ${view.width} ${view.height}`} aria-hidden="true">
      {[value.outer, ...value.holes].map((ring, i) => (
        <polygon key={i} fill="none" stroke={i ? "var(--negative)" : "var(--accent)"}
          strokeWidth={view.width / 280}
          points={ring.map(([x, y]) => [(x - ox) * view.ppm, (y - oy) * view.ppm]).join(" ")} />
      ))}
    </svg>
  );
}

export default function DriveMask({ view, value, onClose, onSave }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const maskId = useId();
  const [history, setHistory] = useState<Sketch[]>([{ ...empty, ...value }]);
  const [cursor, setCursor] = useState<Point | null>(null);
  const [highlight, setHighlight] = useState<number | null>(null);
  const [image, setImage] = useState("loading");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const sketch = history[history.length - 1];
  const [drag, setDrag] = useState<{ index: number; point: Point } | null>(null);
  const { holes, draft } = sketch;
  const outer = drag
    ? sketch.outer.map((p, i) => i === drag.index ? drag.point : p)
    : sketch.outer;
  const excluding = !!outer.length;
  const ink = excluding ? "var(--negative)" : "var(--accent)";
  const { width, height, ppm } = view;
  const [ox, oy] = view.maskOrigin ?? view.gridOrigin.map((x) => -x / ppm);
  const px = ([x, y]: Point): Point => [(x - ox) * ppm, (y - oy) * ppm];
  const points = (ring: Point[]) => ring.map(px).join(" ");
  const r = Math.max(width, height) / 195;
  const total =
    outer.length + draft.length + holes.reduce((n, h) => n + h.length, 0);
  const full = total >= 512 || draft.length >= 128 || holes.length >= 16;

  useEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    return () => modal.close();
  }, []);

  function update(next: Sketch) {
    setHistory([...history, next]);
    setError("");
    setCursor(null);
    setHighlight(null);
  }
  function undo() {
    if (history.length > 1) setHistory(history.slice(0, -1));
    setError("");
  }
  function mark(point: Point, close = false) {
    if (busy || image !== "ready") return;
    if (!close && full) {
      setError(
        "Point or area limit reached. Finish the shape or undo a point.",
      );
      return;
    }
    if (excluding && !inside(point, outer)) {
      setError("Keep exclusions inside the outer boundary.");
      return;
    }
    const end = draft.length - 1;
    if (end >= 0) {
      const start = draft[end];
      if (Math.hypot(start[0] - point[0], start[1] - point[1]) * ppm < 1)
        return;
      if (
        outer.some((a, i) =>
          crosses(start, point, a, outer[(i + 1) % outer.length]),
        )
      ) {
        setError("This edge crosses the outer boundary.");
        return;
      }
      for (let i = close ? 1 : 0; i < end - 1; i++) {
        if (crosses(start, point, draft[i], draft[i + 1])) {
          setError(
            "Edges cannot cross. Try a different point or undo the last one.",
          );
          return;
        }
      }
    }
    if (!close) return update({ ...sketch, draft: [...draft, point] });
    const area =
      Math.abs(
        draft.reduce((sum, [x, y], i) => {
          const [a, b] = draft[(i + 1) % draft.length];
          return sum + x * b - y * a;
        }, 0),
      ) / 2;
    if (area < 0.0001) {
      setError("Choose points that enclose an area.");
      return;
    }
    update(
      excluding
        ? { outer, holes: [...holes, draft], draft: [] }
        : { ...empty, outer: draft },
    );
  }

  function locate(e: MouseEvent<SVGElement>): Point | null {
    const svg = e.currentTarget.ownerSVGElement ?? e.currentTarget;
    const transform = (svg as SVGSVGElement).getScreenCTM();
    if (!transform) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      transform.inverse(),
    );
    if (p.x < 0 || p.y < 0 || p.x > width || p.y > height) return null;
    return [p.x / ppm + ox, p.y / ppm + oy];
  }

  async function save() {
    setBusy(true);
    setError("");
    try {
      await onSave(excluding ? { outer, holes } : null);
      onClose();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not save track limits.",
      );
      setBusy(false);
    }
  }
  return createPortal(
    <dialog
      ref={dialog}
      className="dm-modal"
      aria-labelledby="dm-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (busy || drag) return;
        if (
          ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") ||
          e.key === "Backspace"
        ) {
          e.preventDefault();
          undo();
        }
      }}
    >
      <header>
        <h2 id="dm-title">
          <ScanLine size={19} /> Track limits
        </h2>
        <small>
          Overhead · {(width / ppm).toFixed(1)} × {(height / ppm).toFixed(1)} m
        </small>
        <button
          type="button"
          disabled={busy}
          aria-label="Close track limits"
          onClick={onClose}
        >
          <X size={18} />
        </button>
      </header>
      <div className="dm-tools">
        <span className="dm-mode" style={{ color: ink }}>
          {excluding ? <CircleOff size={16} /> : <Pentagon size={16} />}
          {excluding ? "Exclude area" : "Outer boundary"}
        </span>
        <small>{draft.length || outer.length} points</small>
        <button
          type="button"
          disabled={busy || !!drag || !!draft.length || image !== "ready"}
          onClick={() => {
            if (!view.suggestedLimits?.outer.length) {
              setError("No clear RCP boundary found. Draw the outline by hand.");
              return;
            }
            update({ ...empty, outer: view.suggestedLimits.outer, holes });
          }}
        >
          <ScanLine size={15} /> Detect boundary
        </button>
        <button
          type="button"
          onClick={undo}
          disabled={busy || history.length === 1}
          title="Undo (Ctrl+Z)"
        >
          <Undo2 size={15} /> Undo
        </button>
        <button
          type="button"
          onClick={() => update(empty)}
          disabled={busy || !total}
        >
          <Trash2 size={14} /> Clear
        </button>
        <button
          type="button"
          className="dm-done"
          disabled={busy || draft.length < 3}
          onClick={() => mark(draft[0], true)}
        >
          <Check size={15} /> Close shape
        </button>
      </div>
      <div className="dm-photo">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{ aspectRatio: width / height }}
          className="dm-map"
          aria-label="Draw track limits on the calibrated overhead view"
          onMouseLeave={() => setCursor(null)}
          onMouseMove={(e) => {
            if (draft.length) setCursor(locate(e));
          }}
          onClick={(e) => {
            const p = locate(e);
            if (!p || e.detail > 1) return;
            if (
              draft.length >= 3 &&
              Math.hypot(p[0] - draft[0][0], p[1] - draft[0][1]) * ppm < r * 2.4
            ) {
              mark(draft[0], true);
            } else mark(p);
          }}
        >
          <image
            width={width}
            height={height}
            href={view.image}
            onLoad={() => setImage("ready")}
            onError={() => setImage("error")}
          />
          {excluding && (
            <>
              <mask id={maskId}>
                <rect width={width} height={height} fill="white" />
                <polygon points={points(outer)} fill="black" />
              </mask>
              <rect
                width={width}
                height={height}
                fill="#030509b8"
                mask={`url(#${maskId})`}
              />
              <polygon points={points(outer)} fill="none" stroke="var(--accent)" />
              {!draft.length && !busy && outer.map((p, i) => {
                const [cx, cy] = px(p);
                return (
                  <circle key={i} className="dm-handle" cx={cx} cy={cy} r={r * 1.4}
                    fill="var(--accent)" stroke="#11161b"
                    onClick={(e) => e.stopPropagation()}
                    onPointerDown={(e) => {
                      if (!e.isPrimary || e.button !== 0) return;
                      e.currentTarget.setPointerCapture(e.pointerId);
                      setDrag({ index: i, point: p });
                    }}
                    onPointerMove={(e) => {
                      if (drag?.index !== i || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
                      const point = locate(e);
                      if (point) setDrag({ index: i, point });
                    }}
                    onPointerUp={(e) => {
                      if (drag?.index !== i || !e.isPrimary) return;
                      setDrag(null);
                      if (drag.point !== sketch.outer[i]) update({ ...sketch, outer });
                    }}
                    onLostPointerCapture={() => setDrag(null)}
                  />
                );
              })}
              {holes.map((h, i) => (
                <polygon
                  key={i}
                  points={points(h)}
                  fill={highlight === i ? "#ed4036c0" : "#a0212390"}
                  stroke={highlight === i ? "white" : "var(--negative)"}
                />
              ))}
            </>
          )}
          {draft.length > 0 && (
            <>
              <polyline points={points(draft)} fill={ink} fillOpacity={0.16} stroke={ink} />
              {cursor && (
                <polyline
                  fill="none"
                  stroke={ink}
                  strokeDasharray="5 4"
                  points={points([draft[draft.length - 1], cursor])}
                />
              )}
              {draft.map((p, i) => {
                const [x, y] = px(p);
                return (
                  <circle
                    key={i}
                    cx={x}
                    cy={y}
                    r={i ? r : r * 1.55}
                    stroke={i ? "#11161b" : ink}
                    fill={i ? ink : "#11161b"}
                  />
                );
              })}
            </>
          )}
        </svg>
        {image !== "ready" && (
          <p role="status">
            {image === "loading"
              ? "Loading overhead view…"
              : "Overhead image unavailable. Reload this recording."}
          </p>
        )}
      </div>
      <div className="dm-notes">
        <p role={error ? "alert" : "status"}>
          {error ||
            (draft.length
              ? "Click along the edge. Return to the first point or choose Close shape."
              : excluding
                ? "Drag a point to adjust the boundary. Click inside to exclude an island or barrier."
                : "Click around the outside of the track. Use at least three points.")}
        </p>
        {holes.length > 0 && (
          <div className="dm-areas">
            {holes.map((_, i) => (
              <button
                type="button"
                key={i}
                disabled={busy || !!draft.length}
                aria-label={`Remove exclusion ${i + 1}`}
                title={`Remove exclusion ${i + 1}`}
                onMouseEnter={() => setHighlight(i)}
                onMouseLeave={() => setHighlight(null)}
                onFocus={() => setHighlight(i)}
                onBlur={() => setHighlight(null)}
                onClick={() =>
                  update({ ...sketch, holes: holes.filter((_, j) => j !== i) })
                }
              >
                Exclusion {i + 1} <X size={13} />
              </button>
            ))}
          </div>
        )}
      </div>
      <footer>
        <small>Applies to the next tracking run.</small>
        <button type="button" disabled={busy} onClick={onClose}>
          Cancel
        </button>
        <button
          type="button"
          disabled={
            busy || !!drag || !!draft.length || image !== "ready" || history.length === 1
          }
          className="dm-save"
          onClick={save}
        >
          {busy ? (
            <LoaderCircle size={15} className="spin" />
          ) : (
            <Check size={15} />
          )}
          {excluding || !value?.outer?.length ? "Save limits" : "Remove limits"}
        </button>
      </footer>
    </dialog>,
    document.body,
  );
}
