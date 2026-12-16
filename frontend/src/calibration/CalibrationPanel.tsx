import {
  Ruler,
  Flag,
  Trash2,
  RotateCcw,
  Check,
  Undo2,
  ChevronRight,
  Map as TrackMap,
  ArrowRight,
} from "lucide-react";
import type { Video, Cal } from "../types";
import { type Mode } from "../replay/RacePlayer";
import LensPanel from "./LensPanel";
import type { BirdProjection } from "../types";
import TileFit from "./TileFit";
import AutoTiles from "./AutoTiles";
import { useTrackGrid } from "./useTrackGrid";

type Props = {
  v: Video;
  mode: Mode;
  frame: number;
  cal: Cal;
  saved: Cal;
  tiles: boolean;
  trackGrid: ReturnType<typeof useTrackGrid>;
  fit: BirdProjection["fit"];
  fitMode: string;
  locked: boolean;
  updated: boolean;
  lineOnly: boolean;
  switchMode: (mode: Mode) => void;
  pause: () => void;
  seek: (n: number) => void;
  setCal: (value: Cal) => void;
  setTiles: (value: boolean) => void;
  inspect: (value: Cal) => void;
  applyTiles: (value: Cal) => Promise<void>;
  openFinish: () => void;
  task: (fn: () => Promise<void>) => Promise<void>;
  reloadLens: () => Promise<void>;
  save: () => void;
};
export default function CalibrationPanel({
  v,
  mode,
  frame,
  cal,
  saved,
  tiles,
  trackGrid,
  fit,
  fitMode,
  locked,
  updated,
  lineOnly,
  switchMode,
  pause,
  seek,
  setCal,
  setTiles,
  inspect,
  applyTiles,
  openFinish,
  task,
  reloadLens,
  save,
}: Props) {
  const calibrated = !!saved.points.length;
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  const k = mode === "finish" ? "finish" : "points";
  const grid = !!v.grid && cal.use_grid !== false;
  const calNames =
    mode === "finish"
      ? ["Point A", "Point B"]
      : ["Top left", "Top right", "Bottom right", "Bottom left"];
  const full = cal[k].length === calNames.length;
  return (
    <fieldset className="pane tools" disabled={locked}>
      <div className="line">
        <h2>
          <Ruler size={18} />
          Calibrate
        </h2>
        <small>
          {autoScale && previewGrid
            ? "Preview"
            : updated
              ? "Unsaved"
              : calibrated || saved.finish.length
                ? "Saved"
                : "Not set"}
        </small>
      </div>
      <div className="segments">
        <button
          aria-pressed={mode === "scale"}
          onClick={() => switchMode("scale")}
        >
          <Ruler size={15} />
          Scale
        </button>
        <button
          aria-pressed={mode === "finish"}
          onClick={() => switchMode("finish")}
        >
          <Flag size={15} />
          Finish line
        </button>
      </div>
      {mode === "scale" && (
        <AutoTiles
          video={v}
          cal={cal}
          frame={frame}
          search={trackGrid}
          pause={() => pause()}
          seek={seek}
          onApply={applyTiles}
        />
      )}
      {mode === "finish" && calibrated && !updated && (
        <button className="tf-open" type="button" onClick={openFinish}>
          <TrackMap size={16} /> Set on overhead map <ChevronRight size={15} />
        </button>
      )}
      {!autoScale && (
        <>
          {mode === "scale" && v.grid && (
            <label className="toggle mini-grid">
              <TrackMap size={15} />
              Track grid · {v.grid[0]} × {v.grid[1]} tiles
              <input
                type="checkbox"
                checked={grid}
                onChange={(e) =>
                  setCal({
                    ...cal,
                    use_grid: e.target.checked,
                    tile_points: null,
                  })
                }
              />
            </label>
          )}
          <p>
            {mode === "scale"
              ? grid
                ? "Uses 50 cm tile seams across the track. Switch off to use the four corners or mark your own grid."
                : tiles
                  ? full
                    ? "Check the tile counts across and down before saving."
                    : "Mark a rectangle clockwise from the top left. Count the 50 cm tiles along each side."
                  : "Mark the corners of a rectangle on the track and enter its actual dimensions."
              : "Mark a line across one lane. Two passes in the same direction define a lap. With a fixed camera you can save this line without setting a scale."}
          </p>
          {mode === "scale" && !full && (
            <div className="grid-next" role="status">
              <b>{cal.points.length + 1} / 4</b>
              Click the {calNames[cal.points.length].toLowerCase()} corner
            </div>
          )}
          <div className="steps">
            {calNames.map((name, i) => (
              <div
                key={name}
                data-step={
                  i < cal[k].length
                    ? "done"
                    : i === cal[k].length
                      ? "target"
                      : "wait"
                }
              >
                <b>{i < cal[k].length ? <Check size={14} /> : i + 1}</b>
                {name}
              </div>
            ))}
          </div>
          <div className="actions">
            <button
              disabled={!cal[k].length}
              onClick={() =>
                setCal({
                  ...cal,
                  [k]: cal[k].slice(0, -1),
                  ...(k === "points"
                    ? { use_grid: false, tile_points: null }
                    : {}),
                })
              }
            >
              <Undo2 size={14} />
              Undo
            </button>
            <button
              disabled={!cal[k].length}
              onClick={() =>
                setCal({
                  ...cal,
                  [k]: [],
                  ...(k === "points"
                    ? { use_grid: false, tile_points: null }
                    : {}),
                })
              }
            >
              <Trash2 size={14} />
              {mode === "scale" ? "Clear corners" : "Clear line"}
            </button>
          </div>
          {mode === "scale" ? (
            <>
              <div className="segments dimension-mode">
                <button aria-pressed={tiles} onClick={() => setTiles(true)}>
                  Mini-Z · 50 cm
                </button>
                <button aria-pressed={!tiles} onClick={() => setTiles(false)}>
                  Custom size
                </button>
              </div>
              <div className="pair">
                {(["width", "height"] as const).map((key) => (
                  <label key={key}>
                    {tiles
                      ? key === "width"
                        ? "Columns"
                        : "Rows"
                      : key === "width"
                        ? "Width"
                        : "Height"}
                    <div>
                      <input
                        type="number"
                        min={tiles ? 1 : 0.001}
                        step={tiles ? 1 : 0.01}
                        value={cal[key] ? cal[key] * (tiles ? 2 : 1) : ""}
                        onChange={(e) =>
                          setCal({
                            ...cal,
                            use_grid: false,
                            tile_points: null,
                            [key]: +e.target.value / (tiles ? 2 : 1),
                          })
                        }
                      />
                      <small>{tiles ? "tiles" : "m"}</small>
                    </div>
                  </label>
                ))}
              </div>
              {tiles && (
                <small className="tile-size">
                  {grid && v.grid
                    ? "Track ≈ " +
                      v.grid[0] / 2 +
                      " × " +
                      v.grid[1] / 2 +
                      " m · "
                    : ""}
                  Selection {+cal.width.toFixed(3)} × {+cal.height.toFixed(3)} m
                </small>
              )}
            </>
          ) : (
            cal.points.length !== 4 && (
              <button className="text-btn" onClick={() => switchMode("scale")}>
                {lineOnly ? "Add a scale for speed" : "Complete the scale"}{" "}
                <ArrowRight size={14} />
              </button>
            )
          )}
          {mode === "scale" && (grid || cal.tile_points?.length) && full && (
            <button
              type="button"
              className="tf-open"
              disabled={locked}
              onClick={() => inspect(cal)}
            >
              <TrackMap size={16} /> Inspect calibration{" "}
              <ChevronRight size={15} />
            </button>
          )}
          {mode === "scale" && grid && full && (
            <TileFit
              fromGrid
              video={v}
              cal={cal}
              onApply={applyTiles}
              locked={locked || cal.finish.length === 1}
            />
          )}
          {mode === "scale" && fit && !updated && (
            <div className="fit-report">
              <div className="line">
                <b>{fitMode}</b>
                <span>
                  {fit.used}/{fit.points} points
                </span>
              </div>
              <p>
                {fit.method === "radial" ? (
                  <>
                    Radial correction reduced the grid error from{" "}
                    {fit.flat_rms_cm.toFixed(2)} to{" "}
                    <b>{fit.rms_cm.toFixed(2)} cm</b>.
                  </>
                ) : (
                  <>
                    Grid error <b>{fit.rms_cm.toFixed(2)} cm</b>.{" "}
                    {fit.method === "grid"
                      ? "Extra lens correction did not reliably improve the fit."
                      : "Using the uploaded lens profile."}
                  </>
                )}
              </p>
              <small>
                Leave-one-out RMS on tile seams, independent of car tracking.
              </small>
            </div>
          )}
          {mode === "scale" && tiles && !grid && full && (
            <>
              <TileFit
                video={v}
                cal={cal}
                onApply={applyTiles}
                locked={locked || cal.finish.length === 1}
              />
              {cal.tile_points && (
                <button
                  className="text-btn"
                  onClick={() => setCal({ ...cal, tile_points: null })}
                >
                  <RotateCcw size={14} />
                  Use four corners only
                </button>
              )}
            </>
          )}
          {full && !grid && !cal.tile_points && (
            <p>
              Click the video to start a new{" "}
              {mode === "scale" ? "rectangle" : "finish line"}.
            </p>
          )}
          <LensPanel video={v} task={task} reload={reloadLens} />
          <div className="flex-end">
            <div className="line">
              <small>
                Corners {cal.points.length}/4 · Line {cal.finish.length}/2
              </small>
              <button
                className="text-btn"
                disabled={!updated}
                onClick={() => setCal(saved)}
              >
                <RotateCcw size={14} />
                Reset
              </button>
            </div>
            <button
              className="cta fill"
              disabled={
                !updated ||
                (!lineOnly && cal.points.length !== 4) ||
                cal.finish.length === 1 ||
                cal.width <= 0 ||
                cal.height <= 0
              }
              onClick={save}
            >
              <Check size={18} />
              {lineOnly
                ? "Save finish line"
                : calibrated
                  ? "Save calibration"
                  : "Map my track"}
            </button>
          </div>
        </>
      )}
      {mode === "scale" && !calibrated && (
        <div className="no-tiles">
          <b>No tiles on your track?</b>
          <p>
            Measure a rectangle on the floor and enter its size instead. Or skip
            this and get lap times without speed.
          </p>
          <div className="actions">
            <button type="button" onClick={() => setTiles(false)}>
              Enter a size
            </button>
            <button type="button" onClick={() => switchMode("select")}>
              Skip, laps only
            </button>
          </div>
        </div>
      )}
    </fieldset>
  );
}
