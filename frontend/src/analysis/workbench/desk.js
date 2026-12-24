import { createMeasurements } from "./measurements.js";
import { createControls } from "./controls.js";
import { createMedia } from "./media.js";
import { createPlayback } from "./playback.js";
import { createViews } from "./views.js";
import { createVisuals } from "./visuals.js";
import { createChannels } from "./channels.js";
import { createTimeline } from "./timeline.js";

// One controller per mounted report. The recording is a snapshot. Playback,
// lap selection and view preferences live only as long as this desk.
export function createDesk(root, env = globalThis) {
  const state = {
    selection: [],
    distanceSync: true,
    follow: true,
    boxes: true,
    trackLayer: 0,
    channels: [4, 0],
    sorted: false,
    summaryOpen: false,
    page: 1,
    activeCar: 0,
    frame: 0,
    q: 0,
    playing: false,
    rate: 0.5,
    token: 0,
    stamp: 0,
  };
  const events = new AbortController();
  const { signal } = events;
  const drags = new WeakMap();
  const scope = { root, env, state, commands: {}, ...createMeasurements(state) };
  const desk = Object.assign(
    scope,
    createControls(scope),
    createMedia(scope),
    createPlayback(scope),
    createViews(scope),
    createVisuals(scope),
    createChannels(scope),
    createTimeline(scope),
    { pointer, dispose },
  );

  function pointer(id, callback) {
    drags.set(root.getElementById(id), callback);
  }
  function drag(event) {
    if (root.host.inert) return;
    const target = event.target;
    const callback = drags.get(target);
    if (!callback) return;
    if (event.type === "pointerdown") target.setPointerCapture(event.pointerId);
    else if (!target.hasPointerCapture(event.pointerId)) return;
    callback(event.offsetX, event.offsetY, target);
  }
  root.addEventListener("pointerdown", drag, { signal });
  root.addEventListener("pointermove", drag, { signal });
  function dispatch(event) {
    if (root.host.inert) return;
    const control = event.target.closest("[data-action]");
    if (!control || control.disabled) return;
    const { action, args } = control.dataset;
    if (!Object.hasOwn(desk.commands, action)) return;
    // A checkbox on a selectable row owns its click, even before change fires.
    const range = control.type === "range";
    const field = control.matches("input, select");
    const trigger = range ? "input" : field ? "change" : "click";
    if (event.type !== trigger) return;
    const values = args
      ? JSON.parse(args)
      : field
        ? [Number(control.value)]
        : [];
    desk.commands[action](...values);
  }
  for (const event of ["click", "change", "input"]) {
    root.addEventListener(event, dispatch, { signal });
  }
  env.window.addEventListener("resize", () => desk.paint(), { signal });
  env.window.addEventListener(
    "keydown",
    (event) => {
      if (event.composedPath().includes(root.host)) desk.keyboard(event);
    },
    { signal },
  );
  function dispose() {
    if (signal.aborted) return;
    events.abort();
    desk.halt();
    desk.disposeMedia();
  }
  return desk;
}
