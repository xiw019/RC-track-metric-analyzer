import { createElement, lazy, type ComponentType } from "react";

// Load only the views needed for this visit before publishing the editor.
// A new analysis can still open its desk later through the lazy path.
function view<P extends object>(load: () => Promise<{ default: ComponentType<P> }>) {
  const Lazy = lazy(load);
  let ready: ComponentType<P> | undefined;
  function View(props: P) {
    return createElement(ready ?? Lazy, props);
  }
  View.prepare = async () => {
    ready ??= (await load()).default;
  };
  return View;
}

export const Workspace = view(() => import("./Workspace"));
export const AnalysisDesk = view(() => import("./analysis/workbench/AnalysisDesk"));
