import { createPortal } from "react-dom";
import {
  ChevronRight,
  Grid3X3,
  LoaderCircle,
  MousePointer2,
  ScanSearch,
} from "lucide-react";
import type { EditorSource } from "../library/recording";
import type { Cal, Video } from "../types";
import GridInspector from "./GridInspector";
import { TileEditor } from "./TileFit";
import { tileMap } from "./tileGeometry";
import GridMoves from "./GridMoves";
import type { useTrackGrid } from "./useTrackGrid";
import "./auto-tiles.css";

type Props = {
  editor: EditorSource;
  video: Video;
  cal: Cal;
  frame: number;
  search: ReturnType<typeof useTrackGrid>;
  pause: () => void;
  seek: (frame: number) => void;
  onApply: (value: Cal) => Promise<void>;
};

export default function AutoTiles({
  editor,
  video,
  cal,
  frame,
  search,
  pause,
  seek,
  onApply,
}: Props) {
  const { state } = search;
  const partialLine = cal.finish.length === 1;
  function retry(dotted = false) {
    pause();
    search.scan(frame, dotted);
  }
  if (state.kind === "manual") {
    return (
      <div className="auto-tiles">
        {state.message && (
          <small role="status" className="grid-miss">
            {state.message}
          </small>
        )}
        <button
          className={state.message || state.discarded ? "text-btn" : "tf-open"}
          type="button"
          disabled={partialLine}
          onClick={() => retry()}
        >
          <ScanSearch size={17} />
          RCP Tile Detection · F{frame}
          <ChevronRight size={15} />
        </button>
        {state.discarded && !partialLine && !cal.tile_points?.length && (
          <button
            className="text-btn"
            type="button"
            onClick={() => retry(true)}
          >
            Try dotted RCP tiles only
          </button>
        )}
        {partialLine && <small>Complete or clear the finish line first.</small>}
      </div>
    );
  }
  const ready = state.kind === "ready";
  const { edits } = search;
  const dialog = ready && state.dialog;
  const proposal = dialog && edits?.cal;
  const map = proposal && tileMap(proposal, video);
  const reference = ready ? state.found.reference : state.frame;
  return (
    <div className="auto-tiles grid-first">
      <div role="status">
        {edits ? (
          <>
            <strong>
              <Grid3X3 size={18} /> Track grid found
            </strong>
            <p>
              {edits.data.fit.used} crossings ·{" "}
              {edits.data.fit.rms_cm.toFixed(2)} cm RMS
            </p>
            <small>
              Check that each square covers one 50 cm tile. Your scale stays
              unchanged until you save.
            </small>
          </>
        ) : (
          <>
            <strong>
              <LoaderCircle className="spin" size={17} /> RCP Tile Detection · Calibrating track…
            </strong>
            <p>Using frame {reference} and nearby views.</p>
            <small>
              Looking for{" "}
              {state.kind === "searching" && state.dotted
                ? "dotted"
                : "straight and dotted"}{" "}
              seams on 50 cm tiles.
            </small>
          </>
        )}
      </div>
      {edits && !proposal && <GridMoves edits={edits} />}
      {partialLine && (
        <small>Complete or clear the finish line before saving a grid.</small>
      )}
      {ready && (
        <button
          type="button"
          className="cta fill"
          disabled={partialLine}
          onClick={() => {
            seek(reference);
            search.show("review");
          }}
        >
          Review grid <ChevronRight size={16} />
        </button>
      )}
      {reference !== frame && (
        <div className="actions">
          <button type="button" onClick={() => seek(reference)}>
            Show F{reference}
          </button>
          <button type="button" onClick={() => retry()}>
            Try F{frame}
          </button>
        </div>
      )}
      <button
        className="text-btn"
        type="button"
        onClick={() => {
          pause();
          search.manual(ready);
        }}
      >
        <MousePointer2 size={15} /> Mark corners instead
      </button>
      {edits &&
        proposal &&
        (dialog === "edit" && map ? (
          createPortal(
            <TileEditor
              editor={editor}
              video={video}
              cal={proposal}
              map={map}
              locked={false}
              onApply={onApply}
              close={() => search.show("review")}
            />,
            document.body,
          )
        ) : (
          <GridInspector
            editor={editor}
            video={video}
            data={edits.data}
            onClose={() => search.show()}
            proposal={{
              edits,
              discard: () => search.manual(true),
              edit: map ? () => search.show("edit") : undefined,
              apply: onApply,
            }}
          />
        ))}
    </div>
  );
}
