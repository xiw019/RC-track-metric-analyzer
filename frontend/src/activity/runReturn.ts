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
  if (target) return focusAndKeepVisible(target);
}

// Rows and the vehicle summary can settle on different frames. A change in
// scrollY alone can come from Chrome anchoring the list during that layout.
function focusAndKeepVisible(target: HTMLElement) {
  const center = () =>
    target.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
  if (target !== document.activeElement) {
    target.focus({ preventScroll: true });
    center();
  }

  const events = new AbortController();
  let interrupted = false;
  const unchanged = () => !interrupted && document.activeElement === target;
  const observer = new IntersectionObserver(() => {
    if (events.signal.aborted || !unchanged()) return;
    const { top, bottom } = target.getBoundingClientRect();
    if (top < 0 || bottom > innerHeight) center();
  }, { threshold: 1 });
  function stop() {
    events.abort();
    observer.disconnect();
  }
  function interrupt() {
    interrupted = true;
    stop();
  }
  const options = { signal: events.signal, passive: true, capture: true };
  target.addEventListener("blur", interrupt, options);
  for (const event of ["wheel", "pointerdown", "keydown"])
    window.addEventListener(event, interrupt, options);
  observer.observe(target);
  return { unchanged, stop };
}
