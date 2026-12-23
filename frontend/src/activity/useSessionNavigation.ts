import { useCallback, useRef, useState } from "react";
import type { EditorState, ReportOwner } from "../library/recording";
import { viewName, type Activity, type Run, type Source } from "./model";
import type { RunReturn } from "./runReturn";
import { createSessionSearch } from "./sessionSearch";

type HomeTab = "sessions" | "tracks";
type View =
  | { kind: "timing"; sessionId: string; runId: string; title: string }
  | ({ kind: "report"; title: string } & ReportOwner)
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

  function review(session: Activity, run: Run, link?: Source) {
    const owner = { sessionId: session.id, runId: run.id };
    setView(link
      ? { kind: "report", ...owner, linkId: link.id, title: viewName(session, run, link) }
      : { kind: "timing", ...owner, title: run.name });
  }

  function showRecording(editor: EditorState) {
    setView({ kind: "recording", editor });
  }

  function backToRuns(liveRunId?: string) {
    if (!view) return;
    const source = view.kind === "recording"
      ? { ...view.editor.source, linkId: view.editor.source.id }
      : view;
    const { sessionId } = source;
    const runId = "runId" in source ? source.runId : liveRunId;
    const linkId = "linkId" in source ? source.linkId : undefined;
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
