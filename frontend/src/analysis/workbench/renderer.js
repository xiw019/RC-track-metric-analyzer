import { createMeasurements } from "./measurements.js";
import { createMedia } from "./media.js";
import { createPlayback } from "./playback.js";
import { createVisuals } from "./visuals.js";
import { createChannels } from "./channels.js";
import { createTimeline } from "./timeline.js";

// The renderer owns decoding and per-frame drawing. React owns the controls.
export function createRenderer(root, state, env = globalThis) {
  const $ = (x) => root.getElementById(x),
    themeColor = (name) =>
      env
        .getComputedStyle(root.host)
        .getPropertyValue("--" + name)
        .trim(),
    G = themeColor("positive"),
    R = themeColor("negative"),
    W = themeColor("text"),
    A = themeColor("amber"),
    cols = [G, R, "#e59ed5", "#d6c5ff", "#ffce81", "#8ce2ea"];

  const tone = (v) => (v > 0 ? R : v < 0 ? G : W);
  const co = (slot) => colors[slot];
  let colors = [],
    paletteByLap = new Map();
  function updateColors() {
    const keys = state.selection.map(({ car, lap }) => car + ":" + lap);
    const retained = new Map(
      keys
        .filter((key) => paletteByLap.has(key))
        .map((key) => [key, paletteByLap.get(key)]),
    );
    const assigned = new Set(retained.values());
    colors = state.selection.map(({ car }, i) => {
      if (retained.has(keys[i])) return retained.get(keys[i]);
      let hue = assigned.size;
      let color = [cols[car], A, ...cols].find((x) => x && !assigned.has(x));
      while (!color || assigned.has(color))
        color = "hsl(" + ((hue++ * 137) % 360) + " 73% 68%)";
      assigned.add(color);
      retained.set(keys[i], color);
      return color;
    });
    paletteByLap = retained;
  }

  function selectedChannels() {
    return state.channels.filter((k) => k !== 0 || state.selection.length > 1);
  }
  const desk = {
    root, env, state, $, G, W, A, cols, tone, co, updateColors, selectedChannels,
    ...createMeasurements(state),
  };
  Object.assign(desk, createMedia(desk), createPlayback(desk), createVisuals(desk),
    createChannels(desk), createTimeline(desk));
  const resize = () => desk.paint();
  env.window.addEventListener("resize", resize);
  desk.dispose = () => {
    env.window.removeEventListener("resize", resize);
    desk.halt();
    desk.disposeMedia();
  };
  return desk;
}
