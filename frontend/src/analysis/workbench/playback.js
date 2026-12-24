import { btn } from "./markup.js";
import { clamp, sec, num, sg } from "./measurements.js";

export function createPlayback(desk) {
  const { state, root, env } = desk;
  function paintFocusSpeeds() {
    state.data.cars.forEach((_, i) =>
      put(
        "rfocus" + i,
        num(desk.speed(desk.currentSample(i)?.speed), 1) + " " + state.unit,
      ),
    );
  }
  function usesFrames() {
    return state.page !== 3;
  }
  const put = (id, s) => {
    const el = desk.$(id);
    if (el && el.textContent !== String(s)) el.textContent = s;
  };
  function paint() {
    if (!state.data) return;
    desk.sync(0);
    desk.sync(1);
    desk.paintVideo();
    if (state.data.basic) {
      desk.paintTimeline();
      return;
    }

    if (state.page === 1) {
      if (state.trackLayer === 1) desk.overhead("bird");
      else desk.course("map", state.trackLayer === 2 ? "accel" : "report");
      const graph = desk.$("pacegraph");
      const key = [
        graph.clientWidth,
        graph.clientHeight,
        env.devicePixelRatio,
        root.host.lang,
      ].join("|");
      if (graph.layout !== key) {
        desk.paceGraph();
        graph.layout = key;
      }
      state.data.cars.forEach((_, i) => {
        const j = desk.lapIndexAt(i);
        put(
          "liveSpeed" + i,
          num(desk.speed(desk.currentSample(i)?.speed), 1) + " " + state.unit,
        );
        put(
          "liveLap" + i,
          j < 0
            ? "—"
            : "L" +
                desk.lapsFor(i)[j].n +
                " · " +
                num(state.frame / state.data.fps - desk.lapsFor(i)[j].start) +
                " s",
        );
        const jump = desk.$("jump" + i);
        if (jump.currentLap !== j) {
          jump.currentLap = j;
          jump.disabled = j < 0;
          jump.dataset.args = JSON.stringify([i, j, true]);
        }
      });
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
  function player() {
    const target = desk.$("transport") ?? desk.$("foot");
    target.className = "transport";
    const toggle = (label, event, active) =>
      btn(label, event, active ? "flat on" : "flat");
    target.innerHTML =
      '<button id="play" class="action" data-action="play">▶　Play</button>' +
      '<button class="flat" aria-label="Previous frame" data-action="step" data-args="[-1]">◀Ⅰ</button><button class="flat" aria-label="Next frame" data-action="step" data-args="[1]">Ⅰ▶</button>' +
      '<select aria-label="Playback speed" data-action="changeRate">' +
      [0.25, 0.5, 1, 2]
        .map(
          (v) =>
            "<option " +
            (v === state.rate ? "selected" : "") +
            ' value="' +
            v +
            '">' +
            v +
            "×</option>",
        )
        .join("") +
      '</select><span id="' +
      (usesFrames() ? "where" : "elapsed") +
      '"></span><input id="slider" aria-label="Position" type="range" min="' +
      (usesFrames() ? state.data.first : 0) +
      '" max="' +
      (usesFrames() ? state.data.last : 200) +
      '" step="any" data-action="seek">' +
      (state.page === 3 && state.selection.length > 1
        ? toggle(
            state.distanceSync ? "Distance sync" : "Time sync",
            "toggleSync",
            true,
          )
        : "") +
      (state.page === 3
        ? toggle("Follow zoom", "toggleFollow", state.follow)
        : "") +
      toggle("Tracking boxes", "toggleBoxes", state.boxes);
    if (desk.$("chart")) desk.pointer("chart", (x, _y, el) => seek(el.xq(x)));
  }
  function render() {
    const focused = root.activeElement;
    const keepControl = focused?.matches(":focus-visible[data-action]");
    halt();
    desk.updateColors();
    if (!desk.videos[0].src)
      desk.videos[0].src = "/api/videos/" + state.data.key + "/preview";
    if (state.page === 3 && state.selection.length > 1) {
      if (!desk.videos[1].src) desk.videos[1].src = desk.videos[0].src;
    } else if (desk.videos[1].src) {
      desk.videos[1].removeAttribute("src");
      desk.videos[1].load();
    }
    desk.$("primary").innerHTML =
      btn("Run overview", ["go", 1], state.page === 1 ? "on" : "") +
      (state.data.basic
        ? btn("Replay", ["go", 2], state.page === 2 ? "on" : "")
        : btn("Lap Analysis", ["go", 3], state.page === 3 ? "on" : ""));
    desk.$("tools").innerHTML =
      btn("Run data", "runData", "") +
      btn("Track setup", ["go", 5], "") +
      btn("Tracking", ["go", 6], "") +
      btn("All tools", ["leave", "review"], "") +
      '<button data-language translate="no" data-action="changeLanguage">简体中文</button>' +
      '<button class="back" data-action="go" data-args="[0]"><span aria-hidden="true">← </span><span>Back to runs</span></button>';
    const main = desk.$("main");
    const next = state.data.basic
      ? "basic"
      : state.page === 1
        ? "overview"
        : "analysis";
    const previous = main.className;
    const scroll = main.scrollTop;
    const list = root.querySelector(".lapRail .block");
    const offset = list?.scrollTop;
    const table = root.querySelector(".overviewTables .block");
    const rowOffset = table?.scrollTop;
    main.className = next;
    if (state.data.basic) desk.timelinePage();
    else if (state.page === 1) desk.report();
    else desk.compare();
    main.scrollTop = previous === next ? scroll : 0;
    if (offset != null)
      root.querySelector(".lapRail .block")?.scrollTo(0, offset);
    else if (state.page === 3)
      root.querySelector(".rowpick.sel")?.scrollIntoView({ block: "nearest" });
    if (rowOffset != null)
      root.querySelector(".overviewTables .block")?.scrollTo(0, rowOffset);
    desk.paint();
    // Replacing a focused control otherwise sends subsequent shortcuts to the
    // document body. Keep keyboard navigation on its equivalent, when present.
    if (focused && !focused.isConnected && !root.host.inert) {
      let destination = root.host;
      if (keepControl) {
        const { action, args } = focused.dataset;
        const selector =
          '[data-action="' +
          CSS.escape(action) +
          '"]' +
          (args ? '[data-args="' + CSS.escape(args) + '"]' : "");
        destination = root.querySelector(selector) ?? root.host;
      }
      destination.focus({ preventScroll: true });
    }
  }

  function keyboard(e) {
    if (
      e.defaultPrevented ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      root.host.inert
    )
      return;
    const tag = e.composedPath()[0].tagName;
    if (
      e.key === "Escape" &&
      !env.document.fullscreenElement &&
      tag !== "SELECT"
    ) {
      e.preventDefault();
      desk.go(0);
      return;
    }
    if (!desk.$("play") || ["INPUT", "SELECT"].includes(tag)) return;
    if (e.code === "Space" && tag !== "BUTTON") {
      e.preventDefault();
      play();
    }
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      step(e.key === "ArrowLeft" ? -1 : 1);
    }
  }
  return {
    paintFocusSpeeds,
    put,
    paint,
    halt,
    seek,
    part,
    step,
    turn,
    play,
    player,
    render,
    keyboard,
  };
}
