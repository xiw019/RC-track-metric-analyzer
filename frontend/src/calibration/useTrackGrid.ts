import { useEffect, useState } from "react";
import type { EditorSource } from "../library/recording";
import { useGridEdits } from "./useGridEdits";
import type { Cal, Video } from "../types";
import {
  initialGridSearch,
  gridProposal,
  type Detection,
  type GridSearch,
} from "./gridSearch";

// Workspace is keyed by recording. Scrubbing, selecting cars and changing
// tabs must not trigger another scan or move its reference frame.
export function useTrackGrid(
  editor: EditorSource,
  video: Video,
  cal: Cal,
  tiles: boolean,
  start: number,
  paused: boolean,
) {
  const [state, setState] = useState<GridSearch>(() =>
    initialGridSearch(video, cal, tiles, start),
  );
  const [reviewing, setReviewing] = useState(false);
  const found = state.kind === "ready" ? state.found : undefined;
  const edits = useGridEdits(
    editor,
    found && gridProposal(cal, found),
    found?.inspection,
  );
  useEffect(() => {
    if (state.kind !== "searching" || paused) return;
    const controller = new AbortController();
    const query = new URLSearchParams({ reference: String(state.frame) });
    if (state.dotted) query.set("dotted", "true");
    function finish(next: GridSearch) {
      if (!controller.signal.aborted)
        setState((current) => (current === state ? next : current));
    }
    // Avoid opening the decoder for recordings passed over in the library.
    const timer = window.setTimeout(async () => {
      try {
        const found = await editor.request<Detection>(
          `/calibration/auto?${query}`,
          { method: "POST", signal: controller.signal },
        );
        finish({ kind: "ready", found });
      } catch (error) {
        finish({ kind: "manual", message: (error as Error).message });
      }
    }, 180);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [editor, state, paused]);

  function manual(discarded = false) {
    setReviewing(false);
    setState({ kind: "manual", discarded });
  }

  return {
    state,
    edits,
    reviewing,
    manual,
    review: () => setReviewing(true),
    closeReview: () => setReviewing(false),
    scan: (frame: number, dotted = false) => {
      setReviewing(false);
      setState({ kind: "searching", frame, dotted });
    },
  };
}
