import { useReducer, useRef } from "react";
import { initialNavigation, navigate } from "./navigation";
import type { EditorState } from "../library/recording";
import type { Mode } from "../replay/RacePlayer";

export function useWorkspaceNavigation(initial: EditorState) {
  const [{ surface, mode }, dispatch] = useReducer(
    navigate,
    initial,
    initialNavigation,
  );
  const calibrationReturn = useRef<"select" | "review">(
    initial.draft?.returnTo ?? (initial.result ? "review" : "select"),
  );
  function setMode(next: Mode) {
    if (
      (next === "scale" || next === "finish") &&
      (mode === "select" || mode === "review")
    )
      calibrationReturn.current = mode;
    dispatch({ mode: next });
  }
  return {
    surface,
    mode,
    calibrationReturn,
    setMode,
    editing: surface === "editor",
    setSurface: (target: typeof surface) => dispatch({ surface: target }),
  };
}
