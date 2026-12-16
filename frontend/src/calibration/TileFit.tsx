import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  ChevronRight,
  Grid3X3,
  LoaderCircle,
  Move,
  RotateCcw,
  ScanSearch,
  Trash2,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { Cal, Point, Video, GridInspection } from "../types";
import { api } from "../api";
import GridInspector from "./GridInspector";
import { cornersOf, moveIssue, withMarks } from "./pointEdits";
import { usePointDrag } from "./usePointDrag";
import "./tile-fit.css";

type Tie = [number, number, number, number];
type Entry = [number, number, string, string];
type Props = {
  video: Video;
  cal: Cal;
  onApply: (candidate: Cal) => Promise<void>;
  locked: boolean;
  fromGrid?: boolean;
};
type Snapshot = { rows: Entry[]; active: number };
const cross = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);

// A monotone-chain hull measures pixel coverage even when the floor is oblique.
function hullArea(points: Point[]) {
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  function half(list: Point[]) {
    const run: Point[] = [];
    for (const p of list) {
      while (
        run.length > 1 &&
        cross(run[run.length - 2], run[run.length - 1], p) <= 0
      )
        run.pop();
      run.push(p);
    }
    return run.slice(0, -1);
  }
  const hull = [...half(sorted), ...half(sorted.reverse())];
  return (
    Math.abs(
      hull.reduce(
        (total, p, i) => total + cross([0, 0], p, hull[(i + 1) % hull.length]),
        0,
      ),
    ) / 2
  );
}

// Unit-square-to-image homography. Find tile indices by solving the inverse
// at the clicked pixel. Keep the measured pixel independent of the guide.
export function tileMap(cal: Cal, video: Video) {
  const p = cal.points,
    cols = 2 * cal.width,
    rows = 2 * cal.height;
  if (
    p.length !== 4 ||
    ![cols, rows].every((n) => Number.isSafeInteger(n) && n > 0 && n <= 1000) ||
    !p.every(
      ([u, v]) => u >= 0 && v >= 0 && u < video.width && v < video.height,
    )
  )
    return null;
  const turns = p.map((q, i) => cross(q, p[(i + 1) % 4], p[(i + 2) % 4]));
  if (!turns.every((n) => n * turns[0] > 0) || hullArea(p) < 4) return null;
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = p;
  const a = x1 - x2,
    b = x3 - x2,
    c = x0 - x1 + x2 - x3;
  const d = y1 - y2,
    e = y3 - y2,
    f = y0 - y1 + y2 - y3;
  const g = (c * e - b * f) / (a * e - b * d),
    h = (a * f - c * d) / (a * e - b * d);
  const xx = (x1 * (1 + g) - x0) / cols,
    xy = (x3 * (1 + h) - x0) / rows;
  const yx = (y1 * (1 + g) - y0) / cols,
    yy = (y3 * (1 + h) - y0) / rows;
  const zx = g / cols,
    zy = h / rows;
  function infer(x: number, y: number): Point | null {
    const A = xx - x * zx,
      B = xy - x * zy,
      C = yx - y * zx,
      D = yy - y * zy;
    const det = A * D - B * C;
    if (Math.abs(det) < 1e-9) return null;
    const col = ((x - x0) * D - (y - y0) * B) / det;
    const row = ((y - y0) * A - (x - x0) * C) / det;
    if (!Number.isFinite(col + row) || 1 + zx * col + zy * row <= 0)
      return null;
    return [Math.round(col), Math.round(row)];
  }
  function homogeneous(col: number, row: number) {
    return [
      x0 + xx * col + xy * row,
      y0 + yx * col + yy * row,
      1 + zx * col + zy * row,
    ];
  }
  // Clip each line on the camera-facing side of the vanishing line.
  function segment(p: number[], q: number[]) {
    const near = 0.01;
    if (p[2] < near && q[2] < near) return "";
    if (p[2] < near) [p, q] = [q, p];
    if (q[2] < near)
      q = q.map((v, i) => v + ((p[i] - v) * (near - q[2])) / (p[2] - q[2]));
    return (
      "M" +
      p[0] / p[2] +
      "," +
      p[1] / p[2] +
      "L" +
      q[0] / q[2] +
      "," +
      q[1] / q[2]
    );
  }
  let lines = "";
  const margin = 16;
  for (
    let x = -margin;
    x <= cols + margin;
    x += Math.max(1, Math.ceil(cols / 96))
  )
    lines += segment(homogeneous(x, -margin), homogeneous(x, rows + margin));
  for (
    let y = -margin;
    y <= rows + margin;
    y += Math.max(1, Math.ceil(rows / 96))
  )
    lines += segment(homogeneous(-margin, y), homogeneous(cols + margin, y));
  const base: Entry[] = p.map(([u, v], i) => [
    u,
    v,
    String(i === 1 || i === 2 ? cols : 0),
    String(i >= 2 ? rows : 0),
  ]);
  return { base, lines, infer };
}
function checkRows(rows: Entry[], video: Video) {
  const ties: Tie[] = [],
    seen = new Map<string, number>();
  const problem = (error: string) => ({ ties, error });
  for (const [i, [u, v, x, y]] of rows.entries()) {
    if (
      ![x, y].every((n) => /^-?\d+$/.test(n) && Number.isSafeInteger(Number(n)))
    )
      return problem("Enter whole tile numbers for point " + (i + 1) + ".");
    if (Math.max(Math.abs(+x), Math.abs(+y)) > 1000)
      return problem(
        "Use coordinates between −1000 and 1000 for point " + (i + 1) + ".",
      );
    const key = Number(x) + "," + Number(y),
      prev = seen.get(key);
    if (prev !== undefined)
      return problem(
        "Points " +
          (prev + 1) +
          " and " +
          (i + 1) +
          " share a tile corner. Check X and Y.",
      );
    seen.set(key, i);
    if (ties.some(([a, b]) => Math.hypot(a - u, b - v) < 1))
      return problem(
        "Point " + (i + 1) + " overlaps another mark. Move or remove it.",
      );
    ties.push([u, v, Number(x), Number(y)]);
  }
  if (rows.length < 12) {
    const n = 12 - rows.length;
    return problem(
      "Mark " +
        n +
        " more intersection" +
        (n === 1 ? "" : "s") +
        " across the track.",
    );
  }
  if (rows.length > 96) return problem("Keep up to 96 points.");
  for (const axis of [2, 3]) {
    const values = ties.map((t) => t[axis]);
    if (
      new Set(values).size < 3 ||
      Math.max(...values) - Math.min(...values) < 3
    )
      return problem(
        axis === 2
          ? "Mark at least 3 columns spanning 3 tiles or more."
          : "Mark at least 3 rows spanning 3 tiles or more.",
      );
  }
  if (
    hullArea(ties.map(([x, y]) => [x, y])) <
    0.02 * video.width * video.height
  )
    return problem(
      "Spread points farther apart to cover at least 2% of the frame.",
    );
  if (hullArea(ties.map(([, , x, y]) => [x, y])) < 6)
    return problem("Mark a wider area, covering at least six tiles.");
  return { ties, error: "" };
}
// For recordings with a preset, choose a wide rectangle whose four corners
// are real measurements. Other saved points are not sent to the detector.
function seedFromGrid(grid: GridInspection, cal: Cal): Cal {
  const accepted = grid.points.filter((_, i) => !grid.rejected.includes(i));
  const byIndex = new Map(accepted.map((p) => [p[2] + "," + p[3], p]));
  let score = 0,
    seed: Cal | null = null;
  for (const a of accepted)
    for (const c of accepted) {
      const w = c[2] - a[2],
        h = c[3] - a[3];
      if (w < 2 || h < 2) continue;
      const b = byIndex.get(c[2] + "," + a[3]),
        d = byIndex.get(a[2] + "," + c[3]);
      if (!b || !d) continue;
      const points: Point[] = [a, b, c, d].map((p) => [p[0], p[1]]);
      const quality =
        w *
        h *
        Math.sqrt(hullArea(points)) *
        Math.sqrt(Math.min(w, h) / Math.max(w, h));
      if (quality > score) {
        seed = {
          ...cal,
          points,
          width: w / 2,
          height: h / 2,
          reference: grid.reference,
          tile_points: null,
          use_grid: false,
        };
        score = quality;
      }
    }
  if (!seed)
    throw new Error(
      "No wide rectangle found. Turn off Track grid and mark four corners.",
    );
  return seed;
}
function requestGrid<T>(video: Video, cal: Cal, action: "detect" | "inspect") {
  return api<T>("/videos/" + video.id + "/calibration/" + action, {
    method: "POST",
    body: JSON.stringify(cal),
  });
}
export default function TileFit({
  video,
  cal,
  onApply,
  locked,
  fromGrid,
}: Props) {
  const [editing, setEditing] = useState<Cal | null>(null);
  const [loading, setLoading] = useState(false);
  const [problem, setProblem] = useState("");
  const map = useMemo(
    () => tileMap(editing ?? cal, video),
    [editing, cal, video],
  );
  // The seam detector accepts up to 64 whole tiles on each side.
  const searchFromCorners =
    !!map && !cal.tile_points?.length && cal.width <= 32 && cal.height <= 32;
  async function open() {
    if (!fromGrid) {
      setEditing(cal);
      return;
    }
    setProblem("");
    setLoading(true);
    try {
      const grid = await requestGrid<GridInspection>(video, cal, "inspect");
      setEditing(seedFromGrid(grid, cal));
    } catch (e) {
      setProblem((e as Error).message);
    } finally {
      setLoading(false);
    }
  }
  return (
    <>
      <button
        type="button"
        className="tf-open"
        disabled={locked || loading || (!fromGrid && !map)}
        onClick={() => void open()}
        title={
          fromGrid
            ? "Use four measured corners to search for seams again"
            : map
              ? "Use tile intersections to refine this reference frame"
              : "Mark four corners and enter whole numbers of 50 cm tiles."
        }
      >
        {loading ? (
          <LoaderCircle className="spin" size={16} />
        ) : fromGrid || searchFromCorners ? (
          <ScanSearch size={16} />
        ) : (
          <Grid3X3 size={16} />
        )}
        {fromGrid
          ? "RCP Tile Detection"
          : cal.tile_points?.length
            ? "Edit tile fit"
            : searchFromCorners
              ? "Find RCP tiles from corners"
              : "Refine with 50 cm tiles"}
        {cal.tile_points?.length ? (
          <small>{cal.tile_points.length} points</small>
        ) : null}
        <ChevronRight size={15} />
      </button>
      {problem && <small role="alert">{problem}</small>}
      {editing &&
        map &&
        createPortal(
          <TileEditor
            {...{ map, video, onApply, locked, fromGrid }}
            autoDetect={fromGrid || searchFromCorners}
            cal={editing}
            close={() => setEditing(null)}
          />,
          document.body,
        )}
    </>
  );
}
export function TileEditor({
  map,
  fromGrid,
  autoDetect,
  video,
  cal,
  onApply,
  locked,
  close,
}: Props & {
  map: NonNullable<ReturnType<typeof tileMap>>;
  autoDetect?: boolean;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null),
    viewport = useRef<HTMLDivElement>(null),
    plane = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<Snapshot>(() => {
    const extras: Entry[] = [];
    for (const [u, v, x, y] of cal.tile_points ?? []) {
      if (!map.base.some(([a, b]) => Math.hypot(a - u, b - v) < 1))
        extras.push([u, v, String(x), String(y)]);
    }
    return { rows: [...map.base, ...extras], active: extras.length ? 4 : 0 };
  });
  const { rows, active } = draft;
  const [automatic, setAutomatic] = useState("");
  const [checking, setChecking] = useState(false);
  const [preview, setPreview] = useState<GridInspection | null>(null);
  const [scanning, setScanning] = useState(false);
  const started = useRef(false);
  const [undo, setUndo] = useState<Snapshot[]>([]),
    [ready, setReady] = useState(false),
    [failed, setFailed] = useState(false),
    [saving, setSaving] = useState(false),
    [guide, showGuide] = useState(true),
    [moving, move] = useState(false),
    [error, setError] = useState(""),
    [zoom, setZoom] = useState(1);
  const [u, v, x, y] = rows[active],
    frozen = locked || saving || scanning || checking;
  const { drag, bind } = usePointDrag(
    video,
    frozen || moving
      ? undefined
      : (index, point) => {
          const problem = moveIssue(rows, index, point);
          if (problem) {
            setError(problem);
            return;
          }
          const updated = rows.slice();
          updated[index] = [...point, rows[index][2], rows[index][3]];
          change(updated, index);
        },
  );
  const corners = useMemo(() => cornersOf(rows), [rows]);
  const currentMap = useMemo(
    () => tileMap({ ...cal, points: corners }, video) ?? map,
    [corners, cal, video, map],
  );
  const { ties, error: issue } = useMemo(
    () => checkRows(rows, video),
    [rows, video],
  );
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  useEffect(() => {
    if (!ready) return;
    const frame = plane.current!,
      container = viewport.current!;
    container.scrollTo(
      frame.offsetLeft +
        (u / video.width) * frame.offsetWidth -
        container.clientWidth / 2,
      frame.offsetTop +
        (v / video.height) * frame.offsetHeight -
        container.clientHeight / 2,
    );
  }, [zoom, ready]);
  function select(i: number) {
    setDraft({ rows, active: i });
    move(false);
    setError("");
  }
  function change(updated: Entry[], i: number) {
    setAutomatic("");
    setUndo((old) => [...old.slice(-95), draft]);
    setDraft({ rows: updated, active: i });
    move(false);
    setError("");
  }
  function replace(entry: Entry) {
    change(
      rows.map((p, i) => (i === active ? entry : p)),
      active,
    );
  }
  function mark(e: MouseEvent<HTMLDivElement>) {
    if (!ready || frozen) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = Math.max(
        0,
        Math.min(
          video.width - 1,
          ((e.clientX - r.left) * video.width) / r.width,
        ),
      ),
      py = Math.max(
        0,
        Math.min(
          video.height - 1,
          ((e.clientY - r.top) * video.height) / r.height,
        ),
      );
    if (moving) {
      replace([px, py, x, y]);
      return;
    }
    if (rows.length >= 96) {
      setError("Remove an intersection before adding another.");
      return;
    }
    const inferred = currentMap.infer(px, py);
    const next: Entry = [
      px,
      py,
      inferred ? String(inferred[0]) : "",
      inferred ? String(inferred[1]) : "",
    ];
    change([...rows, next], rows.length);
  }
  async function detect() {
    setError("");
    setAutomatic("");
    setScanning(true);
    try {
      const result = await requestGrid<{ points: Tie[] }>(
        video,
        { ...cal, points: corners, tile_points: null, use_grid: false },
        "detect",
      );
      const combined = rows.slice();
      for (const [a, b, c, r] of result.points) {
        if (combined.length >= 96) break;
        if (
          combined.some(
            ([x, y, i, j]) =>
              (+i === c && +j === r) || Math.hypot(x - a, y - b) < 3,
          )
        )
          continue;
        combined.push([a, b, String(c), String(r)]);
      }
      const added = combined.length - rows.length;
      if (added) change(combined, rows.length);
      setAutomatic(
        added
          ? added + " new candidates. Review the marks before applying."
          : "No new RCP tile corners found. Try four corners spanning at least 3 × 3 tiles, or add points by hand.",
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setScanning(false);
    }
  }
  useEffect(() => {
    if (autoDetect && ready && !started.current) {
      started.current = true;
      void detect();
    }
  }, [autoDetect, ready]);
  async function inspect() {
    setChecking(true);
    setError("");
    try {
      setPreview(
        await requestGrid<GridInspection>(
          video,
          withMarks(cal, ties),
          "inspect",
        ),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setChecking(false);
    }
  }
  async function apply() {
    if (frozen || !ready || issue) return;
    setError("");
    setSaving(true);
    try {
      await onApply(withMarks(cal, ties));
      close();
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Could not fit the grid. Check the marked intersections and try again.",
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <dialog
      className="tf-modal"
      ref={dialog}
      aria-labelledby="tf-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!frozen) close();
      }}
    >
      <div className="tf-top">
        {preview && (
          <GridInspector
            data={preview}
            video={video}
            correction={{
              cal: withMarks(cal, ties),
              label: "Keep changes",
              apply: (value) =>
                change(
                  value.tile_points!.map(([a, b, c, r]) => [
                    a,
                    b,
                    String(c),
                    String(r),
                  ]),
                  active,
                ),
            }}
            onClose={() => setPreview(null)}
          />
        )}
        <h2 id="tf-title">
          <Grid3X3 size={19} />
          50 cm tile calibration
        </h2>
        <button
          type="button"
          aria-label="Close tile calibration"
          disabled={frozen}
          onClick={close}
        >
          <X size={19} />
        </button>
      </div>
      <div className="tf-layout">
        <section className="tf-media">
          <div className="tf-bar">
            <small>Frame {cal.reference ?? 0}</small>
            <button
              type="button"
              aria-pressed={guide}
              onClick={() => showGuide(!guide)}
            >
              <Grid3X3 size={15} />
              Guide
            </button>
            <button
              type="button"
              aria-label="Zoom out"
              disabled={zoom === 1}
              onClick={() => setZoom(zoom / 2)}
            >
              <ZoomOut size={16} />
            </button>
            <small>{zoom}×</small>
            <button
              type="button"
              aria-label="Zoom in"
              disabled={zoom === 4}
              onClick={() => setZoom(zoom * 2)}
            >
              <ZoomIn size={16} />
            </button>
          </div>
          <div className="tf-scroll" ref={viewport}>
            <div
              className="tf-plane"
              ref={plane}
              onClick={mark}
              style={{
                width:
                  "calc(min(100%, " +
                  (video.width / video.height) * 64 +
                  "svh) * " +
                  zoom +
                  ")",
                aspectRatio: video.width + "/" + video.height,
              }}
            >
              <img
                src={
                  "/api/videos/" + video.id + "/frames/" + (cal.reference ?? 0)
                }
                alt="Calibration reference frame"
                draggable={false}
                onLoad={() => setReady(true)}
                onError={() => setFailed(true)}
              />
              {!ready ? (
                <div className="tf-loading">
                  {failed ? (
                    "Could not load the reference frame. Close and try again."
                  ) : (
                    <>
                      <LoaderCircle className="spin" size={17} />
                      Loading frame…
                    </>
                  )}
                </div>
              ) : (
                <>
                  <svg
                    aria-hidden="true"
                    viewBox={"0 0 " + video.width + " " + video.height}
                  >
                    {guide && (
                      <path
                        d={currentMap.lines}
                        fill="none"
                        stroke="var(--cyan)"
                        strokeOpacity={0.56}
                        strokeDasharray="5 4"
                        vectorEffect="non-scaling-stroke"
                      />
                    )}
                    <polygon
                      points={corners
                        .map(([a, b], i) =>
                          (drag?.index === i ? drag.point : [a, b]).join(","),
                        )
                        .join(" ")}
                      fill="none"
                      stroke="var(--cyan)"
                      strokeWidth="1.5"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                  {rows.map(([px, py], i) => {
                    const dragging = drag?.index === i;
                    const [a, b] = dragging ? drag.point : [px, py];
                    return (
                      <button
                        type="button"
                        key={i}
                        className={"tf-dot" + (i < 4 ? " tf-corner" : "")}
                        aria-pressed={active === i}
                        aria-label={"Select point " + (i + 1)}
                        disabled={frozen}
                        data-dragging={dragging}
                        {...bind(i, px, py)}
                        style={{
                          pointerEvents: moving ? "none" : "auto",
                          left: (100 * a) / video.width + "%",
                          top: (100 * b) / video.height + "%",
                        }}
                        onClick={(e) => {
                          e.stopPropagation();
                          select(i);
                        }}
                      >
                        <b
                          style={{
                            left: a / video.width > 0.94 ? "auto" : 10,
                            right: a / video.width > 0.94 ? 10 : "auto",
                            top: b / video.height < 0.08 ? 11 : -12,
                          }}
                        >
                          {i + 1}
                        </b>
                      </button>
                    );
                  })}
                </>
              )}
            </div>
          </div>
        </section>
        <section className="tf-edit">
          <div className="tf-heading">
            <strong>
              {moving
                ? "Move point " + (active + 1)
                : "Mark seam intersections"}
            </strong>
            <small>{rows.length} / 96</small>
          </div>
          <p>
            {moving
              ? "Click the new position. The tile coordinates stay the same."
              : fromGrid
                ? "Four blue corners come from the saved grid. Applying a new fit updates the manual scale. The original grid remains available."
                : "Drag any mark to a seam or click an empty spot to add one. Check at least 12 points. The dashed grid is a guide."}
          </p>
          <div className="tf-tools">
            <button
              type="button"
              disabled={frozen || !ready || rows.length >= 96}
              onClick={() => void detect()}
            >
              {scanning ? (
                <LoaderCircle className="spin" size={15} />
              ) : (
                <ScanSearch size={15} />
              )}
              {scanning ? "Calibrating track…" : "RCP Tile Detection"}
            </button>
          </div>
          {automatic && (
            <small role="status" className="tf-found">
              {automatic}
            </small>
          )}
          <div className="tf-tools">
            <button
              type="button"
              disabled={frozen || !undo.length}
              onClick={() => {
                setDraft(undo[undo.length - 1]);
                setAutomatic("");
                setUndo(undo.slice(0, -1));
                setError("");
                move(false);
              }}
            >
              <Undo2 size={14} />
              Undo
            </button>
            <button
              type="button"
              disabled={frozen || rows.length <= 4}
              title="Keep only the four scale corners"
              onClick={() => change(rows.slice(0, 4), 0)}
            >
              <RotateCcw size={14} />
              Reset
            </button>
          </div>
          <div className="tf-point">
            <select
              aria-label="Selected intersection"
              disabled={frozen}
              value={active}
              onChange={(e) => select(+e.target.value)}
            >
              {rows.map((r, i) => (
                <option key={i} value={i}>
                  {i < 4 ? "Corner" : "Point"} {i + 1} · ({r[2] || "?"},{" "}
                  {r[3] || "?"})
                </option>
              ))}
            </select>
            <div className="tf-tools">
              {(["X · column", "Y · row"] as const).map((title, i) => (
                <label key={title}>
                  {title}
                  <input
                    type="text"
                    value={i ? y : x}
                    disabled={active < 4 || frozen}
                    onFocus={(e) => e.currentTarget.select()}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (/^-?\d*$/.test(raw))
                        replace([u, v, i ? x : raw, i ? raw : y]);
                    }}
                  />
                </label>
              ))}
            </div>
            <p>
              Corner 1 is (0, 0). X grows right and Y grows down. Use negative
              values to the left or above.
            </p>
            {active >= 4 ? (
              <div className="tf-tools">
                <button
                  type="button"
                  disabled={frozen}
                  aria-pressed={moving}
                  onClick={() => move(!moving)}
                >
                  <Move size={14} />
                  {moving ? "Stop moving" : "Move"}
                </button>
                <button
                  type="button"
                  disabled={frozen}
                  onClick={() =>
                    change(
                      rows.filter((_, i) => i !== active),
                      Math.min(active, rows.length - 2),
                    )
                  }
                >
                  <Trash2 size={14} />
                  Remove
                </button>
              </div>
            ) : (
              <small>Drag a blue corner to adjust the scale rectangle.</small>
            )}
          </div>
          <div
            role="status"
            className={"tf-note" + (error || issue ? " tf-issue" : "")}
          >
            {!error && !issue && <Check size={15} />}
            {error || issue || "Ready to fit. Verify the tile numbers."}
          </div>
        </section>
      </div>
      <div className="tf-footer">
        <button type="button" disabled={frozen} onClick={close}>
          Cancel
        </button>
        <button
          type="button"
          disabled={frozen || !ready || !!issue}
          onClick={() => void inspect()}
        >
          {checking ? "Fitting…" : "Preview fit"}
        </button>
        <button
          type="button"
          className="cta"
          disabled={frozen || !ready || !!issue}
          onClick={() => void apply()}
        >
          {saving ? (
            <>
              <LoaderCircle size={16} className="spin" />
              Fitting…
            </>
          ) : (
            <>
              <Check size={16} />
              Fit &amp; apply
            </>
          )}
        </button>
      </div>
    </dialog>
  );
}
