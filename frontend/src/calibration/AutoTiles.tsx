import { useState } from "react";
import { createPortal } from "react-dom";
import { ChevronRight, LoaderCircle, ScanSearch } from "lucide-react";
import { api } from "../api";
import type { Cal, GridInspection, Video } from "../types";
import GridInspector from "./GridInspector";
import { TileEditor, tileMap } from "./TileFit";

type Detection = Pick<
  Cal,
  "points" | "width" | "height" | "reference" | "tile_points"
> & {
  inspection: GridInspection;
};

type Draft = {
  cal: Cal;
  inspection: GridInspection;
  map: ReturnType<typeof tileMap>;
};

type Props = {
  video: Video;
  cal: Cal;
  frame: number;
  task: (action: () => Promise<void>) => Promise<void>;
  onApply: (value: Cal) => Promise<void>;
};

export default function AutoTiles({ video, cal, frame, task, onApply }: Props) {
  const [draft, setDraft] = useState<Draft>();
  const [editing, setEditing] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [attempt, setAttempt] = useState<{ frame: number; dotted: boolean }>();
  const [failure, setFailure] = useState<{ frame: number; message: string }>();

  function scan(dotted = false) {
    void task(async () => {
      setAttempt({ frame, dotted });
      setScanning(true);
      setFailure(undefined);
      try {
        const found = await api<Detection>(
          "/videos/" +
            video.id +
            "/calibration/auto?reference=" +
            frame +
            (dotted ? "&dotted=true" : ""),
          { method: "POST" },
        );
        // Keep manual points, timing and the saved scale intact until approval.
        const next: Cal = {
          ...cal,
          points: found.points,
          width: found.width,
          height: found.height,
          reference: found.reference,
          tile_points: found.tile_points,
          use_grid: false,
        };
        setDraft({
          cal: next,
          inspection: found.inspection,
          map: tileMap(next, video),
        });
      } catch (err) {
        setFailure({ frame, message: (err as Error).message });
      } finally {
        setScanning(false);
      }
    });
  }

  return (
    <div className="auto-tiles">
      <button
        className="tf-open"
        type="button"
        disabled={scanning || cal.finish.length === 1}
        onClick={() => scan()}
      >
        {scanning ? (
          <LoaderCircle className="spin" size={17} />
        ) : (
          <ScanSearch size={17} />
        )}
        {scanning
          ? attempt?.dotted
            ? "Looking for dotted seams…"
            : "Looking for tile seams…"
          : "Find tiles automatically"}
        <ChevronRight size={15} />
      </button>
      {failure && failure.frame === frame ? (
        <small role="alert">{failure.message}</small>
      ) : (
        <small>
          {cal.finish.length === 1
            ? "Complete or clear the finish line first."
            : scanning
              ? "Comparing the surrounding frames. Your current scale stays in place."
              : "For 50 cm tiles. Review the grid before saving."}
        </small>
      )}
      {attempt?.frame === frame &&
        !attempt.dotted &&
        !draft &&
        !scanning &&
        cal.finish.length !== 1 && (
          <button
            type="button"
            className="text-btn"
            onClick={() => scan(true)}
            title="Interlocking tiles can look like rows of dots. This search may take longer."
          >
            <ScanSearch size={15} /> Try dotted seams on interlocking mats
          </button>
        )}
      {draft &&
        (editing && draft.map ? (
          createPortal(
            <TileEditor
              video={video}
              cal={draft.cal}
              map={draft.map}
              locked={false}
              onApply={onApply}
              close={() => setEditing(false)}
            />,
            document.body,
          )
        ) : (
          <GridInspector
            video={video}
            data={draft.inspection}
            onClose={() => setDraft(undefined)}
            proposal={{
              cal: draft.cal,
              edit: draft.map ? () => setEditing(true) : undefined,
              apply: () => onApply(draft.cal),
            }}
          />
        ))}
    </div>
  );
}
