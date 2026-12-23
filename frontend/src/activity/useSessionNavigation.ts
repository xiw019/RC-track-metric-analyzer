import { useCallback, useRef, useState } from "react";
import type { EditorState } from "../library/recording";
import type { Run } from "./model";
import type { RunReturn } from "./runReturn";
import { createSessionSearch } from "./sessionSearch";

type HomeTab = "sessions" | "tracks";
type View =
  | { kind: "timing"; sessionId: string; runId: string; title: string }
  | { kind: "live"; sessionId: string }
  | { kind: "recording"; editor: EditorState };

export function useSessionNavigation() {
  const [tab, changeTab] = useState<HomeTab>("sessions");
  const [selected, select] = useState<string>();
  const [search] = useState(createSessionSearch);
  const [view, setView] = useState<View>();
  const returnTo = useRef<RunReturn | null>(null);

  // Discovery can lose the camera before its Session is confirmed. Keep the
  // previous home selection until the driver actually leaves the Live view.
  const showLive = useCallback((sessionId?: string) => {
    returnTo.current = null;
    setView(sessionId ? { kind: "live", sessionId } : undefined);
  }, []);

  function review(sessionId: string, run: Run) {
    setView({ kind: "timing", sessionId, runId: run.id, title: run.name });
  }

  function showRecording(editor: EditorState) {
    setView({ kind: "recording", editor });
  }

  function backToRuns(liveRunId?: string) {
    if (!view) return;
    const source = view.kind === "recording" ? view.editor.source : view;
    const { sessionId } = source;
    const runId = "runId" in source ? source.runId : liveRunId;
    const linkId = view.kind === "recording" ? view.editor.source.id : undefined;
    returnTo.current = runId ? { sessionId, runId, linkId } : null;
    changeTab("sessions");
    select(sessionId);
    setView(undefined);
  }

  function reset() {
    search.set("");
    returnTo.current = null;
    changeTab("sessions");
    select(undefined);
    setView(undefined);
  }

  return {
    tab: view ? "sessions" as const : tab,
    changeTab, selected, select, search, returnTo,
    view: view?.kind === "recording" ? undefined : view,
    editor: view?.kind === "recording" ? view.editor : undefined,
    review, showLive, showRecording, backToRuns, reset,
  };
}

export type SessionNavigation = ReturnType<typeof useSessionNavigation>;
