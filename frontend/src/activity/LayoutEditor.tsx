import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import {
  Boundary,
  extent,
  TrackMap,
  type Outline,
  type Revision,
} from "./MetricMap";
import type { Point } from "../types";
import { svgPoint } from "../calibration/pointEdits";
import { usePointDrag } from "../calibration/usePointDrag";

type Draft = Outline & {
  tile_size_m?: number | null;
  video_id?: string;
  source_key?: string;
  base_revision_id?: string;
};
type Props = {
  revisions: Revision[];
  library: { id: string; name: string }[];
  publish: (draft: Draft, done: () => void) => void;
};

export default function LayoutEditor({ revisions, library, publish }: Props) {
  const [draft, setDraft] = useState<Draft>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  async function review(video: string) {
    const controller = new AbortController();
    pending.current = controller;
    setError("");
    setLoading(true);
    try {
      const source = await api<Draft>("/track-library/sources/" + video, {
        signal: controller.signal,
      });
      if (!controller.signal.aborted) setDraft(source);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }
  if (draft)
    return (
      <Editor
        draft={draft}
        close={() => setDraft(undefined)}
        publish={publish}
      />
    );
  return (
    <>
      {!!revisions.length && (
        <div className="actMaps">
          {revisions.map((rev) => (
            <figure key={rev.id}>
              <TrackMap revision={rev} />
              <figcaption>v{rev.number}</figcaption>
              <button
                disabled={loading}
                onClick={() => {
                  setError("");
                  setDraft({
                    outer: rev.outer,
                    holes: rev.holes,
                    tile_size_m: rev.tile_size_m,
                    base_revision_id: rev.id,
                  });
                }}
              >
                Edit map
              </button>
            </figure>
          ))}
        </div>
      )}
      <form
        className="actBar"
        onSubmit={(e) => {
          e.preventDefault();
          void review(String(new FormData(e.currentTarget).get("video")));
        }}
      >
        {!!library.length && (
          <>
            <label>
              Reference run
              <select name="video" required disabled={loading} defaultValue="">
                <option value="">Choose a run</option>
                {library.map((v) => (
                  <option translate="no" key={v.id} value={v.id}>
                    {v.name}
                  </option>
                ))}
              </select>
            </label>
            <button disabled={loading}>Review outline</button>
          </>
        )}
        <button
          type="button"
          disabled={loading}
          onClick={() => {
            setError("");
            setDraft({
              outer: [
                [0, 0],
                [6, 0],
                [6, 4],
                [0, 4],
              ],
              holes: [],
            });
          }}
        >
          Draw map
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
    </>
  );
}

function Editor({
  draft,
  publish,
  close,
}: {
  draft: Draft;
  publish: Props["publish"];
  close: () => void;
}) {
  const [rings, setRings] = useState([draft.outer, ...draft.holes]);
  const [ring, chooseRing] = useState(0);
  const [index, choosePoint] = useState(0);
  const [tile, setTile] = useState(draft.tile_size_m?.toString() ?? "");
  const bounds = extent(rings[0]);
  const points = rings[ring],
    point = points[index];
  function select(r: number, i = 0) {
    chooseRing(r);
    choosePoint(i);
  }
  function change(next: number[][]) {
    setRings(rings.map((ps, r) => (r === ring ? next : ps)));
  }
  function move(next: number[]) {
    change(points.map((p, i) => (i === index ? next : p)));
  }
  // A drag starts by selecting its corner, so it always moves the selected one.
  const { drag, bind } = usePointDrag(
    (event) => svgPoint(event)?.map((v) => Number(v.toFixed(3))) as Point | null ?? null,
    (_, next) => move(next),
  );
  const shown = drag
    ? rings.map((ps, r) => r === ring ? ps.map((p, i) => i === index ? drag.point : p) : ps)
    : rings;
  function addIsland() {
    const { left, top, width, height } = bounds;
    const rectangle = [
      [0.4, 0.4],
      [0.6, 0.4],
      [0.6, 0.6],
      [0.4, 0.6],
    ].map(([x, y]) => [left + x * width, top + y * height]);
    setRings([...rings, rectangle]);
    select(rings.length);
  }
  return (
    <form
      className="actEdit"
      onSubmit={(e) => {
        e.preventDefault();
        publish(
          {
            ...draft,
            outer: rings[0],
            holes: rings.slice(1),
            tile_size_m: tile ? Number(tile) : null,
          },
          close,
        );
      }}
    >
      <p>
        Drag a corner or edit its coordinates in metres. Leave tile spacing
        empty for a surface without tiles.
      </p>
      <svg
        className="metricCanvas"
        aria-label="Edit outline"
        viewBox={bounds.box}
      >
        <Boundary outline={{ outer: shown[0], holes: shown.slice(1) }} />
        {shown.map((ps, r) =>
          ps.map(([x, y], i) => (
            <circle
              key={r + "/" + i}
              cx={x}
              cy={y}
              r={bounds.span * 0.017}
              fill={r === ring && index === i ? "var(--accent)" : "var(--text)"}
              stroke="var(--raised)"
              vectorEffect="non-scaling-stroke"
              onPointerDownCapture={(e) => {
                if (e.currentTarget.closest("fieldset")?.disabled) e.stopPropagation();
                else if (e.isPrimary && !drag) select(r, i);
              }}
              {...bind(i, x, y)}
            />
          )),
        )}
      </svg>
      <div className="actFields">
        <label>
          Boundary
          <select value={ring} onChange={(e) => select(Number(e.target.value))}>
            {rings.map((_, i) => (
              <option key={i} value={i}>
                {i ? "#" + i : "Outer boundary"}
              </option>
            ))}
          </select>
        </label>
        <label>
          Map corner
          <select
            value={index}
            onChange={(e) => choosePoint(Number(e.target.value))}
          >
            {points.map((_, i) => (
              <option key={i} value={i}>
                {i + 1}
              </option>
            ))}
          </select>
        </label>
        {["X (m)", "Y (m)"].map((label, axis) => (
          <label key={label}>
            {label}
            <input
              type="number"
              required
              min={-100000}
              max={100000}
              step="any"
              key={[ring, index, points.length, drag?.point].join("/")}
              defaultValue={(drag?.point ?? point)[axis]}
              onChange={(e) => {
                if (Number.isFinite(e.target.valueAsNumber))
                  move(
                    point.map((v, i) =>
                      i === axis ? e.target.valueAsNumber : v,
                    ),
                  );
              }}
            />
          </label>
        ))}
        <label>
          Tile spacing (m)
          <input
            type="number"
            step="any"
            min="0.001"
            value={tile}
            onChange={(e) => setTile(e.target.value)}
          />
        </label>
      </div>
      <div className="actBar">
        <button
          type="button"
          disabled={points.length >= 128}
          onClick={() => {
            const next = points.slice();
            next.splice(
              index + 1,
              0,
              point.map(
                (v, j) => (v + points[(index + 1) % points.length][j]) / 2,
              ),
            );
            change(next);
            choosePoint(index + 1);
          }}
        >
          Insert corner
        </button>
        <button
          type="button"
          disabled={points.length <= 3}
          onClick={() => {
            change(points.filter((_, i) => index !== i));
            choosePoint(0);
          }}
        >
          Remove corner
        </button>
        <button type="button" disabled={rings.length >= 17} onClick={addIsland}>
          Add exclusion
        </button>
        {ring > 0 && (
          <button
            type="button"
            onClick={() => {
              setRings(rings.filter((_, i) => ring !== i));
              select(0);
            }}
          >
            Remove exclusion
          </button>
        )}
      </div>
      <div className="actActions">
        <button type="button" onClick={close}>
          Cancel
        </button>
        <button className="cta">Publish revision</button>
      </div>
    </form>
  );
}
