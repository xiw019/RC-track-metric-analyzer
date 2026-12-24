import { clamp } from "./measurements.js";

export function createMedia(desk) {
  const { state, root, env } = desk;
  const image = new env.Image();
  const videos = [0, 1].map((_, i) => {
    let v = env.document.createElement("video");
    v.preload = "auto";
    v.muted = true;
    v.playsInline = true;
    v.onerror = () => {
      if (state.data) desk.paintVideo();
    };
    v.onloadeddata = () => {
      sync(i);
      desk.paint();
    };
    v.onseeked = () => {
      desk.paintVideo();
      sync(i);
    };
    root.appendChild(v);
    return v;
  });
  // Charts always use distance. Only replay and the moving markers change clock.
  function vf(i) {
    if (state.page !== 3) return state.frame;
    const lap = desk.selectedLap(i);
    const t = state.distanceSync
      ? desk.elapsed(i, state.q)
      : Math.min(lap.total, desk.elapsed(0, state.q));
    return clamp(
      desk.frameAt(lap.start + t),
      state.data.first,
      state.data.last,
    );
  }
  function sync(i) {
    const v = videos[i];
    if (
      !v.readyState ||
      v.seeking ||
      (i === 1 && (state.page !== 3 || state.selection.length < 2))
    )
      return;
    const target = clamp(
      (vf(i) + 0.25) / state.data.fps,
      0,
      v.duration - 0.001,
    );
    if (Math.abs(v.currentTime - target) > 0.45 / state.data.fps)
      v.currentTime = target;
  }
  image.onload = () => desk.paint();

  function disposeMedia() {
    image.onload = null;
    image.removeAttribute("src");
    for (const video of videos) {
      video.onerror = video.onloadeddata = video.onseeked = null;
      video.removeAttribute("src");
      video.load();
      video.remove();
    }
  }
  return { image, videos, vf, sync, disposeMedia };
}
