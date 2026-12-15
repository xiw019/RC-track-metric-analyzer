import { LoaderCircle, Undo2 } from "lucide-react";
import type { GridEdits } from "./useGridEdits";

export default function GridMoves({
  edits,
  locked,
}: {
  edits: GridEdits;
  locked?: boolean;
}) {
  return (
    <div className="grid-moves">
      <span role="status" data-warning={!!edits.message}>
        {edits.pending ? (
          <>
            <LoaderCircle className="spin" size={14} /> Updating grid…
          </>
        ) : (
          edits.message ||
          (edits.changed
            ? "Unsaved changes"
            : "Drag a mark to align it with a seam.")
        )}
      </span>
      <button
        type="button"
        disabled={locked || edits.pending || !edits.changed}
        onClick={edits.undo}
      >
        <Undo2 size={14} /> Undo move
      </button>
    </div>
  );
}
