function paintFocusSpeeds() {
  d.cars.forEach((_, i) =>
    put("rfocus" + i, num(speed(curr(i)?.speed), 1) + " " + unit),
  );
}
function usesFrames() {
  return page !== 3;
}
const put = (id, s) => {
  const el = $(id);
  if (el && el.textContent !== String(s)) el.textContent = s;
};
function paint() {
  if (!d) return;
  sync(0);
  sync(1);
  paintVideo();
  if (d.basic) {
    paintTimeline();
    return;
  }

  if (page === 1) {
    if (trackLayer === 1) overhead("bird");
    else course("map", trackLayer === 2 ? "accel" : "report");
    const graph = $("pacegraph");
    const key = [
      graph.clientWidth,
      graph.clientHeight,
      devicePixelRatio,
      document.documentElement.lang,
    ].join("|");
    if (graph.layout !== key) {
      paceGraph();
      graph.layout = key;
    }
    d.cars.forEach((_, i) => {
      const j = at(i);
      put("liveSpeed" + i, num(speed(curr(i)?.speed), 1) + " " + unit);
      put(
        "liveLap" + i,
        j < 0
          ? "—"
          : "L" +
              laps(i)[j].n +
              " · " +
              num(frame / d.fps - laps(i)[j].start) +
              " s",
      );
      const jump = $("jump" + i);
      if (jump.currentLap !== j) {
        jump.currentLap = j;
        jump.disabled = j < 0;
        jump.onclick = j < 0 ? null : () => singleLap(i, j, true);
      }
    });
    liveG();
    put("where", time(frame) + " / " + time(d.last) + " s");
    $("slider").value = frame;
    return;
  }
  course("map");
  chart("chart", selectedChannels());
  meter();
  put("speed", num(channelAt(0, q, 4), 1));
  put("dist", num((q * d.length) / 200, 1));
  put("acc", num(channelAt(0, q, 5), 2));
  put("lat", num(channelAt(0, q, 7), 2));
  put("long", num(channelAt(0, q, 6), 2));
  if (selection.length > 1) {
    put("gap", sg(diff(q)));
    $("gap").style.color = tone(diff(q));
  }
  for (let i = 0; i < 4; i++)
    $("part" + i).classList.toggle("sel", i === sec(q) - 1);
  put(
    "where",
    "S" +
      sec(q) +
      "　 " +
      num((d.length * q) / 200, 1) +
      " / " +
      num(d.length, 1) +
      " m",
  );
  put("elapsed", num(elapsed(0, q)) + " / " + num(race(0).total) + " s");
  $("slider").value = q;
}
function halt() {
  playing = false;
  cancelAnimationFrame(token);
  put("play", "▶　Play");
}
function seek(v) {
  halt();
  if (usesFrames()) frame = clamp(Math.round(v), d.first, d.last);
  else q = clamp(v);
  paint();
}
function part(j) {
  seek(j === 3 ? 200 : (j * 200) / 3);
}
function step(direction) {
  if (usesFrames()) seek(frame + direction);
  else {
    const t = elapsed(0, q) + direction / d.fps;
    seek(t <= 0 ? 0 : t >= race(0).total ? 200 : byTime(t));
  }
}
function turn(i) {
  seek((d.turns[i].distance / d.length) * 200);
}
function play() {
  if (playing) {
    halt();
    return;
  }
  const byFrame = usesFrames();
  if (byFrame ? frame >= d.last : q >= 199.995) seek(0);
  playing = true;
  put("play", "Ⅱ　Pause");
  stamp = performance.now();
  const start = byFrame ? frame / d.fps : elapsed(0, q);
  let lastTick = -Infinity, paintedFrame;
  function tick(t) {
    if (!playing) return;
    if (t - lastTick < 1000 / Math.min(d.fps, 60) - 0.8) {
      token = requestAnimationFrame(tick);
      return;
    }
    lastTick = t;
    const n = start + (Math.max(t - stamp, 0) * rate) / 1000;
    if (byFrame) frame = clamp(fl(n), d.first, d.last);
    else q = n >= race(0).total ? 200 : byTime(n);
    // Lap comparison interpolates telemetry between video frames.
    if (!byFrame || frame !== paintedFrame) {
      paint();
      paintedFrame = frame;
    }
    if (byFrame ? frame >= d.last : q >= 200) halt();
    else token = requestAnimationFrame(tick);
  }
  token = requestAnimationFrame(tick);
}
function player() {
  const target = $("transport") ?? $("foot");
  target.className = "transport";
  const toggle = (label, event, active) =>
    btn(label, event, active ? "flat on" : "flat");
  target.innerHTML =
    '<button id="play" class="action" onclick="desk.play()">▶　Play</button>' +
    '<button class="flat" aria-label="Previous frame" onclick="desk.step(-1)">◀Ⅰ</button><button class="flat" aria-label="Next frame" onclick="desk.step(1)">Ⅰ▶</button>' +
    '<select aria-label="Playback speed" onchange="desk.changeRate(+this.value)">' +
    [0.25, 0.5, 1, 2]
      .map(
        (v) =>
          "<option " +
          (v === rate ? "selected" : "") +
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
    (usesFrames() ? d.first : 0) +
    '" max="' +
    (usesFrames() ? d.last : 200) +
    '" step="any" oninput="desk.seek(+this.value)">' +
    (page === 3 && selection.length > 1
      ? toggle(
          distanceSync ? "Distance sync" : "Time sync",
          "toggleSync()",
          true,
        )
      : "") +
    (page === 3 ? toggle("Follow zoom", "toggleFollow()", follow) : "") +
    toggle("Tracking boxes", "toggleBoxes()", boxes);
  if ($("chart")) pointer("chart", (x, y, el) => seek(el.xq(x)));
}
function render() {
  halt();
  updateColors();
  if (!videos[0].src) videos[0].src = "/api/videos/" + d.key + "/preview";
  if (page === 3 && selection.length > 1) {
    if (!videos[1].src) videos[1].src = videos[0].src;
  } else if (videos[1].src) {
    videos[1].removeAttribute("src");
    videos[1].load();
  }
  $("primary").innerHTML =
    btn("Run overview", "go(1)", page === 1 ? "on" : "") +
    (d.basic
      ? btn("Replay", "go(2)", page === 2 ? "on" : "")
      : btn("Lap Analysis", "go(3)", page === 3 ? "on" : ""));
  $("tools").innerHTML =
    btn("Run data", "runData()", "") +
    btn("Track setup", "go(5)", "") +
    btn("Tracking", "go(6)", "") +
    btn("All tools", "leave(&quot;review&quot;)", "") +
    '<button data-language translate="no" onclick="desk.changeLanguage()">简体中文</button>' +
    '<button class="back" onclick="desk.go(0)"><span aria-hidden="true">← </span><span>Back to runs</span></button>';
  const main = $("main");
  const next = d.basic ? "basic" : page === 1 ? "overview" : "analysis";
  const previous = main.className;
  const scroll = main.scrollTop;
  const list = document.querySelector(".lapRail .block");
  const offset = list?.scrollTop;
  const table = document.querySelector(".overviewTables .block");
  const rowOffset = table?.scrollTop;
  main.className = next;
  if (d.basic) timelinePage();
  else if (page === 1) report();
  else compare();
  main.scrollTop = previous === next ? scroll : 0;
  if (offset != null)
    document.querySelector(".lapRail .block")?.scrollTo(0, offset);
  else if (page === 3)
    document
      .querySelector(".rowpick.sel")
      ?.scrollIntoView({ block: "nearest" });
  if (rowOffset != null)
    document.querySelector(".overviewTables .block")?.scrollTo(0, rowOffset);
  paint();
}
window.onresize = () => {
  if (d) paint();
};
window.onkeydown = (e) => {
  if (!$("play") || ["INPUT", "SELECT"].includes(e.target.tagName)) return;
  if (e.code === "Space" && e.target.tagName !== "BUTTON") {
    e.preventDefault();
    play();
  }
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    step(e.key === "ArrowLeft" ? -1 : 1);
  }
};
window.addEventListener("keydown", (e) => {
  if (
    e.key === "Escape" &&
    !document.fullscreenElement &&
    e.target.tagName !== "SELECT"
  ) {
    go(0);
  }
});
