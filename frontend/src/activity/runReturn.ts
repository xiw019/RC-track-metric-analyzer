export type RunReturn = {
  sessionId: string;
  runId: string;
  linkId?: string;
};

// A refreshed Run can move, lose its recording or gain another camera.
export function focusRun(main: HTMLElement, { runId, linkId }: RunReturn) {
  const run = main.querySelector(`[data-run-id="${CSS.escape(runId)}"]`);
  const action =
    linkId === undefined
      ? "[data-run-timing]"
      : `[data-link-id="${CSS.escape(linkId)}"]`;
  const target = run
    ? run.querySelector<HTMLButtonElement>(`button${action}:enabled`) ??
      run.querySelector("h3")
    : main.querySelector<HTMLElement>("[data-runs-heading]");
  if (!target || target === document.activeElement) return target;
  target.focus({ preventScroll: true });
  const center = () =>
    target.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
  center();
  // Nearby Runs can replace estimated heights during the first paint.
  const checkPosition = () => {
    if (document.activeElement !== target) return;
    const { top, bottom } = target.getBoundingClientRect();
    if (top < 0 || bottom > innerHeight) center();
  };
  requestAnimationFrame(() => requestAnimationFrame(checkPosition));
  return target;
}
