import ZoomControls from "./ZoomControls";
import {type Tie,type Entry,checkRows,seedFromGrid,tileMap} from "./tileGeometry";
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
} from "lucide-react";
import type { Cal, Video, GridInspection } from "../types";
import { api } from "../api";
import GridInspector from "./GridInspector";
import { cornersOf, moveIssue, withMarks } from "./pointEdits";
import { usePointDrag } from "./usePointDrag";
import "./tile-fit.css";

type Props = {
  video: Video;
  cal: Cal;
  onApply: (candidate: Cal) => Promise<void>;
  locked: boolean;
  fromGrid?: boolean;
};
type Snapshot = { rows: Entry[]; active: number };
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
            <ZoomControls zoom={zoom} setZoom={setZoom} />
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
