import { useLayoutEffect, useRef, useState } from "react";
import { enterEditor, initialNavigation, showAnalysis, type Mode } from "./navigation";
import type { EditorState } from "../library/recording";

export function useWorkspaceNavigation(initial: EditorState, hasReport: boolean) {
  const [state, setState] = useState(() => initialNavigation(initial));
  const editing = state.surface === "editor";
  const step = useRef<HTMLButtonElement>(null);
  const wasEditing = useRef(editing);
  useLayoutEffect(() => {
    if (editing && !wasEditing.current && !document.querySelector("dialog[open]"))
      step.current?.focus({ preventScroll: true });
    wasEditing.current = editing;
  }, [editing]);

  return {
    mode: state.mode,
    returnTo: state.returnTo,
    editing,
    step,
    edit: (mode: Mode) => setState((prior) => enterEditor(prior, mode, hasReport)),
    report: (step?: "review") => setState((prior) => showAnalysis(prior, step)),
  };
}
