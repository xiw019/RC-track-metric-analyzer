import { ReferenceFrame, useReferenceFrame } from "./ReferenceFrame";
import ZoomControls from "./ZoomControls";
import { useState } from "react";
import { createPortal } from "react-dom";
import { useSaveDialog } from "../useSaveDialog";
import {
  ChevronLeft,
  ChevronRight,
  Grid3X3,
  X,
} from "lucide-react";
import type { EditorSource } from "../library/recording";
import type { Cal, GridInspection, Video } from "../types";
import { useGridEdits, type GridEdits } from "./useGridEdits";
import { usePointDrag } from "./usePointDrag";
import GridMoves from "./GridMoves";
import "./grid-inspector.css";

type Props = {
  editor: EditorSource;
  video: Video;
  data: GridInspection;
  onClose: () => void;
  proposal?: {
    edits: GridEdits;
    edit?: () => void;
    discard: () => void;
    apply: (cal: Cal) => Promise<void>;
  };
  correction?: {
    cal: Cal;
    apply: (cal: Cal) => void | Promise<void>;
    label?: string;
  };
};
const cm = (n?: number | null) =>
  n == null || !Number.isFinite(n) ? "—" : n.toFixed(2) + " cm";
const methods = {
  grid: "Perspective grid",
  radial: "Perspective + radial correction",
  board: "Perspective + checkerboard lens correction",
};

export default function GridInspector({
  editor,
  video,
  data: original,
  onClose,
  proposal,
  correction,
}: Props) {
  const { dialog, saving, error, setError, save } = useSaveDialog(onClose);
  const local = useGridEdits(editor, correction?.cal, correction && original);
  const edits = proposal?.edits ?? local;
  const action = proposal ?? correction;
  const data = edits?.data ?? original;
  const { points, fit, error_cm, projected } = data;
  const excluded = new Set(data.rejected ?? fit.rejected ?? []);
  let worst = -1;
  points.forEach((_, i) => {
    if (!excluded.has(i) && (worst < 0 || error_cm[i] > error_cm[worst]))
      worst = i;
  });
  const [selected, select] = useState(Math.max(worst, 0));
  const frame = useReferenceFrame(video, data.reference, points[selected]);
  const { zoom, setZoom } = frame;
  const [grid, setGrid] = useState(true);
  const [marks, setMarks] = useState(true);
  const [offsets, setOffsets] = useState(false);
  const { drag, bind } = usePointDrag(
    video,
    edits && !saving && !edits.pending
      ? (index, position) => {
          select(index);
          setError("");
          void edits.move(index, position);
        }
      : undefined,
  );
  const [u, v, col, row] = points[selected] ?? [];
  const projection = projected[selected];
  const method = methods[fit.method];

  function inspect(i: number) {
    setMarks(true);
    select(i);
    frame.center(points[i]);
  }
  const toggle = (
    label: string,
    tip: string,
    active: boolean,
    update: (v: boolean) => void,
  ) => (
    <button
      type="button"
      title={tip}
      aria-pressed={active}
      onClick={() => update(!active)}
    >
      <i aria-hidden="true" />
      {label}
    </button>
  );
  return createPortal(
    <dialog
      className="gi-modal"
      ref={dialog}
      aria-labelledby="gi-title"
      onCancel={(e) => {
        e.preventDefault();
        // A preview lives inside TileEditor even when rendered through a portal.
        e.stopPropagation();
        if (!saving) onClose();
      }}
      onClick={(e) => {
        if (!saving && e.target === e.currentTarget) onClose();
      }}
    >
      <header className="gi-header">
        <h2 id="gi-title">
          <Grid3X3 size={18} />{" "}
          {proposal ? "Review detected tiles" : "Calibration inspection"}
        </h2>
        <small>Reference frame {data.reference} · 50 cm tiles</small>
        <button
          type="button"
          aria-label="Close calibration inspection"
          disabled={saving}
          title="Close (Esc)"
          onClick={onClose}
        >
          <X size={19} />
        </button>
      </header>
      <div className="gi-layout">
        <section className="gi-media" aria-label="Calibration overlay">
          <div className="gi-tools">
            <div className="gi-toggles">
              {toggle("Grid", "Fitted 50 cm tile lines", grid, setGrid)}
              {toggle("Marks", "Measured seam intersections", marks, setMarks)}
              {toggle(
                "Offsets",
                "Show the distance from each observation to its fitted position",
                offsets,
                setOffsets,
              )}
            </div>
            {edits && <GridMoves edits={edits} locked={saving} />}
            <div className="gi-zoom">
              <ZoomControls zoom={zoom} setZoom={setZoom} fitLabel="Fit whole frame" title="Fit whole frame"/>
            </div>
          </div>
          <ReferenceFrame view={frame}>
            <svg
              aria-hidden="true"
              viewBox={"0 0 " + video.width + " " + video.height}
              fill="none"
            >
              {grid &&
                data.lines.map((line, i) => (
                  <polyline
                    key={i}
                    stroke="var(--cyan)"
                    strokeOpacity=".76"
                    strokeWidth="1.25"
                    vectorEffect="non-scaling-stroke"
                    points={line.map(([x, y]) => x + "," + y).join(" ")}
                  />
                ))}
              {offsets &&
                points.map(
                  ([x, y], i) =>
                    projected[i] && (
                      <line
                        key={i}
                        x1={x}
                        y1={y}
                        x2={projected[i][0]}
                        y2={projected[i][1]}
                        stroke="var(--amber)"
                        strokeWidth="2"
                        vectorEffect="non-scaling-stroke"
                      />
                    ),
                )}
            </svg>
            {offsets &&
              projected.map(
                (p, i) =>
                  p && (
                    <span
                      key={i}
                      className="gi-fitted"
                      style={{
                        left: (100 * p[0]) / video.width + "%",
                        top: (100 * p[1]) / video.height + "%",
                      }}
                    />
                  ),
              )}
            {marks &&
              points.map(([px, py, c, r], i) => {
                const active = drag?.index === i;
                const [x, y] = active ? drag.point : [px, py];
                const tip =
                  "Point " +
                  (i + 1) +
                  " · Column " +
                  c +
                  ", row " +
                  r +
                  " · " +
                  cm(error_cm[i]) +
                  (excluded.has(i) ? " · Excluded" : "");
                return (
                  <button
                    key={i}
                    type="button"
                    title={tip}
                    aria-label={tip}
                    aria-pressed={selected === i}
                    data-draggable={!!edits && !edits.pending && !saving}
                    data-dragging={active}
                    {...bind(i, px, py)}
                    className={
                      "gi-mark" + (excluded.has(i) ? " gi-excluded" : "")
                    }
                    style={{
                      left: (100 * x) / video.width + "%",
                      top: (100 * y) / video.height + "%",
                    }}
                    onClick={() => select(i)}
                  >
                    {selected === i && (
                      <span
                        style={{
                          top: y / video.height < 0.12 ? 20 : -19,
                          left: x / video.width > 0.9 ? -25 : 12,
                        }}
                      >
                        {i + 1}
                      </span>
                    )}
                  </button>
                );
              })}
          </ReferenceFrame>
          <div className="gi-key">
            <span>
              <i />
              Measured seam
            </span>
            <span>
              <i />
              Fitted grid
            </span>
            {offsets && (
              <span>
                <i />
                Fitted point
              </span>
            )}
            {excluded.size > 0 && (
              <span className="gi-reject">
                <i />
                Excluded
              </span>
            )}
          </div>
        </section>
        <aside className="gi-rail">
          <div>
            <h3>{method}</h3>
            <div className="gi-stats">
              <div>
                Points used
                <strong>
                  {fit.used}
                  <small> / {fit.points}</small>
                </strong>
              </div>
              <div>
                Validation RMS<strong>{cm(fit.rms_cm)}</strong>
              </div>
            </div>
            <p>
              Each accepted point is held out in turn. RMS summarizes how far
              the grid misses those points on the floor.
            </p>
            {fit.radial_rms_cm != null && (
              <dl>
                <div data-fit={fit.method === "grid"}>
                  <dt>Grid only</dt>
                  <dd>{cm(fit.flat_rms_cm)}</dd>
                </div>
                <div data-fit={fit.method === "radial"}>
                  <dt>Grid + radial</dt>
                  <dd>{cm(fit.radial_rms_cm)}</dd>
                </div>
              </dl>
            )}
            <p>
              {fit.method === "board"
                ? "The saved checkerboard calibration corrects lens distortion."
                : fit.method === "radial"
                  ? "Radial correction improved the fit on held-out seams."
                  : "Radial correction did not show a reliable improvement."}
            </p>
          </div>
          {!!points.length && (
            <div>
              <div className="gi-picker">
                <button
                  type="button"
                  aria-label="Previous point"
                  onClick={() =>
                    inspect((selected + points.length - 1) % points.length)
                  }
                >
                  <ChevronLeft size={16} />
                </button>
                <select
                  aria-label="Inspect point"
                  value={selected}
                  onChange={(e) => inspect(+e.target.value)}
                >
                  {points.map((_, i) => (
                    <option key={i} value={i}>
                      Point {i + 1} · {cm(error_cm[i])}
                      {excluded.has(i) ? " · Excluded" : ""}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  aria-label="Next point"
                  onClick={() => inspect((selected + 1) % points.length)}
                >
                  <ChevronRight size={16} />
                </button>
              </div>
              <dl aria-live="polite">
                <div>
                  <dt>Column, row</dt>
                  <dd>
                    {col}, {row}
                  </dd>
                </div>
                <div>
                  <dt>Measured</dt>
                  <dd>
                    {u.toFixed(1)}, {v.toFixed(1)} px
                  </dd>
                </div>
                {projection && (
                  <div>
                    <dt>Fitted</dt>
                    <dd>
                      {projection[0].toFixed(1)}, {projection[1].toFixed(1)} px
                    </dd>
                  </div>
                )}
                <div>
                  <dt>
                    {excluded.has(selected) ? "Excluded point" : "Floor offset"}
                  </dt>
                  <dd>{cm(error_cm[selected])}</dd>
                </div>
              </dl>
              <p>
                {edits
                  ? "Drag a mark to adjust its position. Its column and row stay fixed. Zoom in for finer control."
                  : "Click a seam to inspect its offset from the final fitted grid. Zoom in to compare it with the image."}
              </p>
              {worst >= 0 && (
                <button
                  type="button"
                  className="gi-worst"
                  onClick={() => {
                    inspect(worst);
                    setOffsets(true);
                  }}
                >
                  Largest accepted offset · {cm(error_cm[worst])}
                </button>
              )}
            </div>
          )}
        </aside>
      </div>
      {edits && action && (
        <footer className="gi-decision">
          <div>
            <strong>
              {proposal || edits.changed ? "Draft · " : ""}
              {edits.cal.width * 2} × {edits.cal.height * 2} tiles ·{" "}
              {edits.cal.width} × {edits.cal.height} m
            </strong>
            <p>Check that each grid square covers one 50 cm tile.</p>
            {edits.cal.drive_mask && (
              <p>Changing the scale clears saved track limits.</p>
            )}
            {error && <p role="alert">{error}</p>}
          </div>
          <div className="gi-buttons">
            <button
              type="button"
              disabled={saving}
              onClick={proposal?.discard ?? onClose}
            >
              {proposal || edits.changed ? "Discard" : "Close"}
            </button>
            {proposal?.edit && (
              <button
                type="button"
                disabled={saving || edits.pending}
                onClick={proposal.edit}
              >
                Edit points
              </button>
            )}
            <button
              type="button"
              className="cta"
              disabled={
                saving ||
                edits.pending ||
                !!drag ||
                !frame.ready ||
                (!proposal && !edits.changed)
              }
              onClick={() => save(action.apply, edits.cal)}
            >
              {saving ? "Saving…" : (correction?.label ?? "Save calibration")}
            </button>
          </div>
        </footer>
      )}
    </dialog>,
    document.body,
  );
}
