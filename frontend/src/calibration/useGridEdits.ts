import { useEffect, useRef, useState } from "react";
import type { EditorSource } from "../library/recording";
import type { Cal, GridInspection, Point } from "../types";
import { moveIssue, withMarks } from "./pointEdits";

type Edits = {
  source: GridInspection;
  history: GridInspection[];
  pending?: GridInspection;
  message?: string;
};

export function inspectGrid(editor: EditorSource, cal: Cal, signal?: AbortSignal) {
  return editor.request<GridInspection>("/calibration/inspect", {
    method: "POST",
    body: JSON.stringify(cal),
    signal,
  });
}

// The inline overlay and the review dialog share the same unsaved fit.
export function useGridEdits(editor: EditorSource, cal?: Cal, source?: GridInspection) {
  const [edits, setEdits] = useState<Edits>();
  const request = useRef<AbortController | null>(null);
  useEffect(() => {
    setEdits((previous) =>
      previous?.source === source ? previous : undefined,
    );
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [editor, source]);
  if (!source || !cal?.tile_points?.length || cal.use_grid) return;
  const current = edits?.source === source ? edits : undefined;
  const history = current?.history ?? [];
  const confirmed = history.at(-1) ?? source;
  const data = current?.pending ?? confirmed;
  const candidate = withMarks(cal, confirmed.points);
  const snapshot = { source, history };

  async function move(index: number, point: Point) {
    if (request.current) return;
    const issue = moveIssue(confirmed.points, index, point);
    if (issue) {
      setEdits({ ...snapshot, message: issue });
      return;
    }
    const points = confirmed.points.slice();
    const [, , col, row] = points[index];
    points[index] = [...point, col, row];
    const controller = new AbortController();
    request.current = controller;
    setEdits({ ...snapshot, pending: { ...confirmed, points } });
    try {
      const fit = await inspectGrid(editor, withMarks(candidate, points), controller.signal);
      if (!controller.signal.aborted)
        setEdits({
          ...snapshot,
          history: [...history, fit],
          message: fit.rejected.includes(index)
            ? "Point " + (index + 1) + " is outside the fit. Adjust it or undo."
            : "",
        });
    } catch (error) {
      if (!controller.signal.aborted)
        setEdits({
          ...snapshot,
          message: "Move reverted. " + (error as Error).message,
        });
    } finally {
      if (request.current === controller) request.current = null;
    }
  }

  return {
    data,
    cal: candidate,
    move,
    pending: !!current?.pending,
    message: current?.message,
    changed: history.length > 0,
    undo: () => setEdits({ ...snapshot, history: history.slice(0, -1) }),
  };
}

export type GridEdits = NonNullable<ReturnType<typeof useGridEdits>>;
