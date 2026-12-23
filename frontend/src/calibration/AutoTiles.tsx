import { useState } from "react";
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

export function GridShortcut({
  search,
  open,
  disabled,
  count,
}: {
  search: Props["search"];
  open: () => void;
  disabled: boolean;
  count: number;
}) {
  const { state, edits } = search;
  const ready = state.kind === "ready";
  const busy = state.kind === "searching";
  return (
    <div className="grid-shortcut" data-phase={state.kind}>
      {busy ? (
        <LoaderCircle className="spin" size={17} />
      ) : (
        <Grid3X3 size={17} />
      )}
      <div role="status">
        <strong>
          {busy
            ? "RCP Tile Detection · Calibrating track…"
            : ready
              ? edits?.changed
                ? "Track grid adjusted"
                : "Track grid found"
              : count
                ? "Finish calibration"
                : state.message
                  ? "Grid needs help"
                  : "Track scale"}
        </strong>
        <small>
          {busy
            ? "Checking 50 cm tiles."
            : ready
              ? `${(edits?.data ?? state.found.inspection).fit.used} points · 50 cm tiles`
              : count
                ? `${count} of 4 corners marked`
                : "Mark a rectangle to set scale."}
        </small>
      </div>
      <button type="button" disabled={disabled} onClick={open}>
        {busy
          ? "Use corners"
          : ready
            ? "Review grid"
            : count
              ? "Continue"
              : "Mark corners"}
        <ChevronRight size={14} />
      </button>
    </div>
  );
}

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
  const [editing, setEditing] = useState(false);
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
  const found = state.kind === "ready" ? state.found : undefined;
  const edits = search.edits;
  const proposal = search.reviewing && edits?.cal;
  const map = proposal && tileMap(proposal, video);
  const reference =
    state.kind === "ready" ? state.found.reference : state.frame;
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
      {edits && !search.reviewing && <GridMoves edits={edits} />}
      {partialLine && (
        <small>Complete or clear the finish line before saving a grid.</small>
      )}
      {found && (
        <button
          type="button"
          className="cta fill"
          disabled={partialLine}
          onClick={() => {
            seek(reference);
            search.review();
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
          search.manual(!!found);
        }}
      >
        <MousePointer2 size={15} /> Mark corners instead
      </button>
      {edits &&
        proposal &&
        (editing && map ? (
          createPortal(
            <TileEditor
              editor={editor}
              video={video}
              cal={proposal}
              map={map}
              locked={false}
              onApply={onApply}
              close={() => setEditing(false)}
            />,
            document.body,
          )
        ) : (
          <GridInspector
            editor={editor}
            video={video}
            data={edits.data}
            onClose={search.closeReview}
            proposal={{
              edits,
              discard: () => search.manual(true),
              edit: map ? () => setEditing(true) : undefined,
              apply: onApply,
            }}
          />
        ))}
    </div>
  );
}
