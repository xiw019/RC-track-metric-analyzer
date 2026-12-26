import { clamp, sec } from "./measurements.js";
import { num, sg } from "../../format.ts";

export function createPlayback(desk) {
  const { state, root, env } = desk;
  function usesFrames() {
    return state.page !== 3;
  }
  const put = (id, s) => {
    const el = desk.$(id);
    if (el && el.textContent !== String(s)) el.textContent = s;
  };
  // The metrics panel reads the sample at the playhead after each paint.
  const listeners = new Set();
  let readings = [];
  const carId = (car) => [state.data.key, state.data.revision, car.id].join("/");
  function readNow() {
    readings = state.data.cars.map((car, i) => {
      const lap = car.laps[desk.lapIndexAt(i)];
      const { speed, accel, g_long, g_lat, g_total } = desk.currentSample(i) ?? {};
      return {
        car: carId(car),
        lap: lap?.n ?? null,
        elapsed: lap ? state.frame / state.data.fps - lap.start : null,
        speed, accel, g_long, g_lat, g_total,
      };
    });
    for (const listener of listeners) listener();
  }
  const clock = {
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    read: () => readings,
  };
  function paint() {
    if (!desk.$("slider")) return;
    if (state.page !== 3) readNow();
    desk.sync(0);
    desk.sync(1);
    desk.paintVideo();
    if (state.page === 2 || !state.data.mapped) {
      desk.paintTimeline();
      return;
    }

    if (state.page === 1) {
      if (state.trackLayer === 1) desk.overhead("bird");
      else desk.course("map", state.trackLayer === 2 ? "accel" : "report");
      const graph = desk.$("pacegraph");
      const key = graph && [
        graph.clientWidth,
        graph.clientHeight,
        env.devicePixelRatio,
        root.host.lang,
      ].join("|");
      if (graph && graph.layout !== key) {
        desk.paceGraph();
        graph.layout = key;
      }
      desk.liveG();
      put(
        "where",
        desk.frameTime(state.frame) +
          " / " +
          desk.frameTime(state.data.last) +
          " s",
      );
      desk.$("slider").value = state.frame;
      return;
    }
    desk.course("map");
    desk.chart("chart", desk.selectedChannels());
    desk.meter();
    put("speed", num(desk.channelAt(0, state.q, 4), 1));
    put("dist", num((state.q * state.data.length) / 200, 1));
    put("acc", num(desk.channelAt(0, state.q, 5), 2));
    put("lat", num(desk.channelAt(0, state.q, 7), 2));
    put("long", num(desk.channelAt(0, state.q, 6), 2));
    if (state.selection.length > 1) {
      put("gap", sg(desk.diff(state.q)));
      desk.$("gap").style.color = desk.tone(desk.diff(state.q));
    }
    for (let i = 0; i < 4; i++)
      desk.$("part" + i).classList.toggle("sel", i === sec(state.q) - 1);
    put(
      "where",
      "S" +
        sec(state.q) +
        "　 " +
        num((state.data.length * state.q) / 200, 1) +
        " / " +
        num(state.data.length, 1) +
        " m",
    );
    put(
      "elapsed",
      num(desk.elapsed(0, state.q)) +
        " / " +
        num(desk.selectedLap(0).total) +
        " s",
    );
    desk.$("slider").value = state.q;
  }
  function halt() {
    state.playing = false;
    env.cancelAnimationFrame(state.token);
    put("play", "▶　Play");
  }
  function seek(v) {
    halt();
    if (usesFrames())
      state.frame = clamp(Math.round(v), state.data.first, state.data.last);
    else state.q = clamp(v);
    desk.paint();
  }
  function part(j) {
    seek(j === 3 ? 200 : (j * 200) / 3);
  }
  function step(direction) {
    if (usesFrames()) seek(state.frame + direction);
    else {
      const t = desk.elapsed(0, state.q) + direction / state.data.fps;
      seek(t <= 0 ? 0 : t >= desk.selectedLap(0).total ? 200 : desk.byTime(t));
    }
  }
  function turn(i) {
    seek((state.data.turns[i].distance / state.data.length) * 200);
  }
  function play() {
    if (state.playing) {
      halt();
      return;
    }
    const byFrame = usesFrames();
    if (byFrame ? state.frame >= state.data.last : state.q >= 199.995) seek(0);
    state.playing = true;
    put("play", "Ⅱ　Pause");
    state.stamp = env.performance.now();
    const start = byFrame
      ? state.frame / state.data.fps
      : desk.elapsed(0, state.q);
    let lastTick = -Infinity,
      paintedFrame;
    function tick(t) {
      if (!state.playing) return;
      if (t - lastTick < 1000 / Math.min(state.data.fps, 60) - 0.8) {
        state.token = env.requestAnimationFrame(tick);
        return;
      }
      lastTick = t;
      const n = start + (Math.max(t - state.stamp, 0) * state.rate) / 1000;
      if (byFrame)
        state.frame = clamp(desk.frameAt(n), state.data.first, state.data.last);
      else state.q = n >= desk.selectedLap(0).total ? 200 : desk.byTime(n);
      // Lap comparison interpolates telemetry between video frames.
      if (!byFrame || state.frame !== paintedFrame) {
        desk.paint();
        paintedFrame = state.frame;
      }
      if (byFrame ? state.frame >= state.data.last : state.q >= 200) halt();
      else state.token = env.requestAnimationFrame(tick);
    }
    state.token = env.requestAnimationFrame(tick);
  }
  return {
    carId,
    clock,
    put,
    paint,
    halt,
    seek,
    part,
    step,
    turn,
    play,
  };
}
