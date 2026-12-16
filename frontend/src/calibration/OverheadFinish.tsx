import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  Flag,
  LoaderCircle,
  Route,
  Trash2,
  Undo2,
  Video,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { BirdProjection, Point, ResultCar } from "../types";
import { overheadPath } from "../replay/BirdView";
import { lineLength, mapPoint, nearbyPass } from "./finishLine";
import { usePointDrag } from "./usePointDrag";
import "./overhead-finish.css";

type Props = {
  view: BirdProjection;
  car?: ResultCar;
  cars?: ResultCar[];
  hasLine: boolean;
  onClose: () => void;
  onCamera: () => void;
  onSave: (points: Point[]) => Promise<void>;
};
type Stroke = PointerEvent<HTMLDivElement>;
type Start = { id: number; point: Point; x: number; y: number };

export default function OverheadFinish({
  view,
  car,
  cars,
  hasLine,
  onClose,
  onCamera,
  onSave,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const plane = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const start = useRef<Start | null>(null);
  const [steps, setSteps] = useState<Point[][]>([view.finish]);
  const [preview, setPreview] = useState<Point[]>();
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [zoom, setZoom] = useState(1);
  const [showPath, setShowPath] = useState(true);
  const points = steps[steps.length - 1];
  const near = useMemo(() => nearbyPass(cars, points, view.ppm), [cars, points, view.ppm]);
  const changed = steps.length > 1;
  const clear = points.length === 0 && hasLine && changed;
  const enabled = ready && !saving;
  const ratio = view.width / view.height;

  function change(next: Point[]) {
    setPreview(undefined);
    setError("");
    setSteps((history) => [...history, next]);
  }
  const { drag, bind } = usePointDrag(
    view,
    enabled
      ? (index, position) =>
          change(points.map((p, i) => (i === index ? position : p)))
      : undefined,
  );
  const shown = drag
    ? points.map((p, i) => (drag.index === i ? drag.point : p))
    : (preview ?? points);
  const span = lineLength(shown);
  const tooShort = points.length === 2 && lineLength(points) < 2;
  const canSave =
    enabled &&
    changed &&
    !drag &&
    (clear || (points.length === 2 && !tooShort));
  useEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    return () => modal.close();
  }, []);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !car) return;
    ctx.clearRect(0, 0, view.width, view.height);
    const path = overheadPath(car);
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.lineWidth = 7;
    ctx.strokeStyle = "#050a10aa";
    ctx.stroke(path);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#7ecce6da";
    ctx.stroke(path);
  }, [car, view]);
  useEffect(() => {
    const node = plane.current;
    const box = node?.parentElement;
    if (!node || !box) return;
    const center =
      points.length === 2
        ? [(points[0][0] + points[1][0]) / 2, (points[0][1] + points[1][1]) / 2]
        : (points[0] ?? [view.width / 2, view.height / 2]);
    box.scrollTo(
      node.offsetLeft +
        (center[0] * node.clientWidth) / view.width -
        box.clientWidth / 2,
      node.offsetTop +
        (center[1] * node.clientHeight) / view.height -
        box.clientHeight / 2,
    );
  }, [zoom]);

  const locate = (e: Stroke) =>
    mapPoint(
      view,
      e.currentTarget.getBoundingClientRect(),
      e.clientX,
      e.clientY,
    );
  function begin(e: Stroke) {
    if (!enabled || !e.isPrimary || e.button !== 0 || points.length === 2)
      return;
    e.currentTarget.setPointerCapture(e.pointerId);
    start.current = {
      id: e.pointerId,
      point: locate(e),
      x: e.clientX,
      y: e.clientY,
    };
  }
  function proposed(e: Stroke) {
    const first = start.current;
    if (points.length === 1) return [points[0], locate(e)];
    if (
      first &&
      first.id === e.pointerId &&
      Math.hypot(e.clientX - first.x, e.clientY - first.y) >= 5
    )
      return [first.point, locate(e)];
  }
  function end(e: Stroke) {
    const first = start.current;
    if (!first || first.id !== e.pointerId) return;
    const next = proposed(e) ?? [first.point];
    start.current = null;
    if (enabled) change(next);
  }
  function cancelStroke() {
    start.current = null;
    setPreview(undefined);
  }
  async function save() {
    if (!canSave) return;
    setSaving(true);
    setError("");
    try {
      await onSave(points);
      onClose();
    } catch (err) {
      setSaving(false);
      setError((err as Error).message);
    }
  }

  return createPortal(
    <dialog
      className="of-modal"
      ref={dialog}
      aria-labelledby="of-title"
      onCancel={(e) => {
        e.preventDefault();
        if (start.current) cancelStroke();
        else if (!saving) onClose();
      }}
    >
      <header>
        <h2 id="of-title">
          <Flag size={17} /> Finish line
        </h2>
        <small>Overhead view · All cars</small>
        <button
          type="button"
          aria-label="Close finish line"
          disabled={saving}
          onClick={onClose}
        >
          <X size={18} />
        </button>
      </header>
      <div className="of-toolbar">
        <button
          type="button"
          onClick={onCamera}
          disabled={saving}
          title="Mark the line on the original video"
        >
          <Video size={15} /> Camera view
        </button>
        {car && (
          <button
            type="button"
            aria-pressed={showPath}
            title="Show the selected car's full path"
            onClick={() => setShowPath(!showPath)}
          >
            <Route size={15} />
            <span>{car.name || "Car " + car.id} path</span>
          </button>
        )}
        <div className="of-zoom">
          <button
            type="button"
            aria-label="Zoom out"
            disabled={zoom === 1}
            onClick={() => setZoom(zoom / 2)}
          >
            <ZoomOut size={16} />
          </button>
          <button type="button" aria-label="Fit map" onClick={() => setZoom(1)}>
            {zoom}×
          </button>
          <button
            type="button"
            aria-label="Zoom in"
            disabled={zoom === 4}
            onClick={() => setZoom(zoom * 2)}
          >
            <ZoomIn size={16} />
          </button>
        </div>
      </div>
      <div className="of-viewport">
        <div
          className="of-plane"
          ref={plane}
          data-draw={points.length < 2 && enabled}
          style={{
            width: "calc(min(100%, " + ratio * 60 + "svh) * " + zoom + ")",
            aspectRatio: ratio,
            touchAction: zoom === 1 && points.length < 2 ? "none" : "auto",
          }}
          onPointerDown={begin}
          onPointerMove={(e) => {
            if (enabled && !drag && e.isPrimary && points.length < 2)
              setPreview(proposed(e));
          }}
          onPointerLeave={() => {
            if (!start.current) setPreview(undefined);
          }}
          onPointerUp={end}
          onPointerCancel={cancelStroke}
          onLostPointerCapture={cancelStroke}
        >
          <img
            src={view.image}
            alt="Overhead track for finish line placement"
            draggable={false}
            onLoad={() => setReady(true)}
            onError={() =>
              setError("Could not load the map. Try the camera view.")
            }
          />
          {car && (
            <canvas
              ref={canvas}
              width={view.width}
              height={view.height}
              hidden={!showPath}
            />
          )}
          {shown.length === 2 && (
            <svg
              viewBox={"0 0 " + view.width + " " + view.height}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <line
                x1={shown[0][0]}
                y1={shown[0][1]}
                x2={shown[1][0]}
                y2={shown[1][1]}
                stroke="#071014"
                strokeWidth={6}
                vectorEffect="non-scaling-stroke"
              />
              <line
                x1={shown[0][0]}
                y1={shown[0][1]}
                x2={shown[1][0]}
                y2={shown[1][1]}
                stroke={preview ? "white" : "var(--amber)"}
                strokeDasharray={preview ? "5 4" : undefined}
                strokeWidth={3}
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          )}
          {shown.map(([x, y], i) => (
            <button
              type="button"
              className="of-end"
              key={i}
              aria-label={"Endpoint " + (i ? "B" : "A")}
              title={"Drag endpoint " + (i ? "B" : "A")}
              disabled={!enabled || !points[i]}
              {...(points[i] && bind(i, x, y))}
              style={{
                left: (100 * x) / view.width + "%",
                top: (100 * y) / view.height + "%",
              }}
            >
              <span style={{ top: y / view.height < 0.1 ? 20 : -23 }}>
                {i ? "B" : "A"}
              </span>
            </button>
          ))}
        </div>
      </div>
      <div className="of-hint" role="status">
        <span>
          {near && !drag && !preview
            ? near.name + " passed just beyond " + near.end + ". Check that the line spans the full lane."
            : points.length === 2
            ? "Drag A or B to cover the full width of one lane."
            : points.length === 1
              ? "Place B on the opposite edge of the same lane."
              : "Draw across the full width of one lane, from edge to edge."}
        </span>
        {span > 0 && <strong>{(span / view.ppm).toFixed(2)} m</strong>}
      </div>
      {(error || tooShort) && (
        <p role="alert">{error || "Move the endpoints farther apart."}</p>
      )}
      <footer>
        <button
          type="button"
          disabled={saving || !changed}
          onClick={() => {
            cancelStroke();
            setError("");
            setSteps(steps.slice(0, -1));
          }}
        >
          <Undo2 size={15} /> Undo
        </button>
        <button
          type="button"
          disabled={!enabled || (!points.length && (!hasLine || changed))}
          onClick={() => change([])}
        >
          <Trash2 size={15} /> Clear line
        </button>
        <button type="button" disabled={saving} onClick={onClose}>
          Cancel
        </button>
        <button
          type="button"
          className="cta"
          disabled={!canSave}
          onClick={save}
        >
          {saving ? (
            <LoaderCircle size={15} className="spin" />
          ) : (
            <Check size={15} />
          )}
          {saving
            ? "Saving…"
            : clear
              ? "Remove finish line"
              : "Save finish line"}
        </button>
      </footer>
    </dialog>,
    document.body,
  );
}
