import { useEffect, useState } from "react";
import type { EditorSource } from "../library/recording";
import { useGridEdits } from "./useGridEdits";
import type { Cal, Video } from "../types";
import {
  initialGridSearch,
  gridProposal,
  type Detection,
  type GridDialog,
  type GridSearch,
} from "./gridSearch";

// A recording is scanned by itself once. Reopening it waits for the driver to try again.
const scanned = new Set<string>();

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
    scanned.has(editor.key) ? { kind: "manual" } : initialGridSearch(video, cal, tiles, start),
  );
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
      if (controller.signal.aborted) return;
      scanned.add(editor.key);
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

  return {
    state,
    edits,
    manual: (discarded = false) => setState({ kind: "manual", discarded }),
    scan: (frame: number, dotted = false) => setState({ kind: "searching", frame, dotted }),
    show: (dialog?: GridDialog) =>
      setState((current) => current === state && current.kind === "ready" ? { ...current, dialog } : current),
  };
}
