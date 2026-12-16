function paintFocusSpeeds() {
  d.cars.forEach((_, i) =>
    put("rfocus" + i, num(speed(curr(i)?.[4]), 1) + " " + unit),
  );
}
function usesFrames() {
  return d.basic || page === 2;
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
    course("map", "report");
    paceGraph();
  }
  if (page === 2) {
    overhead("bird");
    if (
      !$("map").points ||
      $("map").lastWidth !== $("map").clientWidth ||
      $("map").lastHeight !== $("map").clientHeight ||
      $("map").lastCircuit !== circuit()
    ) {
      course("map", "accel");
      $("map").lastWidth = $("map").clientWidth;
      $("map").lastHeight = $("map").clientHeight;
      // The circuit appears once the overhead image has loaded.
      $("map").lastCircuit = circuit();
    }
    put("speed", num(speed(curr(a)?.[4]), 1));
    let j = at(a, frame);
    put("nowLap", j < 0 ? "—" : laps(a)[j].n);
    paintFocusSpeeds();
    const selected = j >= 0 ? $("lap" + a + j) : null;
    if (!selected?.classList.contains("sel")) {
      document.querySelector("tr.sel")?.classList.remove("sel");
      selected?.classList.add("sel");
      selected?.scrollIntoView({ block: "nearest" });
    }
    put("where", time(frame) + " / " + num(d.duration) + " s");
    $("slider").value = frame;
  }
  if (page === 3 || page === 4) {
    if (page === 3) {
      course("map");
      chart("chart", [4, 0]);
      $("compareLive").innerHTML =
        chip(co(0)) +
        num(channelAt(0, q, 4), 1) +
        " " +
        unit +
        "　　 " +
        chip(co(1)) +
        num(channelAt(1, q, 4), 1) +
        " " +
        unit +
        "　　 Δ　" +
        tint(sg(diff(q)) + " s", tone(diff(q)));
      put("rfocusB", num(elapsed(1, q)) + " s");
      if (activePart !== 3 && activePart !== sec(q) - 1) {
        activePart = sec(q) - 1;
        for (let i = 0; i < 4; i++)
          $("part" + i).classList.toggle("sel", i === activePart);
      }
    } else {
      chart("chart", [4, 5, 7, 0]);
      meter();
      put("speed", num(channelAt(0, q, 4), 1));
      put("dist", num((q * d.length) / 200, 1));
      put("acc", num(channelAt(0, q, 5), 2));
      put("lat", num(channelAt(0, q, 7), 2));
      put("long", num(channelAt(0, q, 6), 2));
      put("gap", sg(diff(q)));
      $("gap").style.color = tone(diff(q));
    }
    put("rfocusA", num(elapsed(0, q)) + " s");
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
    $("slider").value = q;
  }
}
function halt() {
  playing = false;
  cancelAnimationFrame(token);
  put("play", "▶　Play");
}
function seek(v) {
  halt();
  if (page === 3) activePart = -1;
  if (usesFrames()) frame = clamp(Math.round(v), d.first, d.last);
  else q = clamp(v);
  paint();
}
function part(j) {
  seek(j === 3 ? 0 : (j * 200) / 3);
  activePart = j;
  for (let i = 0; i < 4; i++) $("part" + i).classList.toggle("sel", j === i);
}
function turn(i) {
  seek((d.turns[i].distance / d.length) * 200);
}
function play() {
  if (playing) {
    halt();
    return;
  }
  if (usesFrames() ? frame >= d.last : q >= 199.995) seek(0);
  playing = true;
  put("play", "Ⅱ　Pause");
  stamp = performance.now();
  let start = usesFrames() ? frame / d.fps : elapsed(0, q),
    lastDraw = -Infinity;
  function tick(t) {
    if (!playing) return;
    if (t - lastDraw < 1000 / Math.min(d.fps, 60) - 0.8) {
      token = requestAnimationFrame(tick);
      return;
    }
    lastDraw = t;
    let n = start + (Math.max(t - stamp, 0) * rate) / 1000;
    if (usesFrames()) frame = clamp(fl(n), d.first, d.last);
    else q = n >= race(0).total ? 200 : byTime(n);
    paint();
    if (usesFrames() ? frame >= d.last : q >= 200) halt();
    else token = requestAnimationFrame(tick);
  }
  token = requestAnimationFrame(tick);
}
function player() {
  $("foot").className = "";
  $("foot").innerHTML =
    '<button id="play" class="action" onclick="desk.play()">▶　Play</button><select aria-label="Playback speed" onchange="desk.changeRate(+this.value)">' +
    [0.25, 0.5, 1]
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
    '</select><span id="where" style="min-width:155px"></span><input id="slider" aria-label="Position" type="range" min="' +
    (usesFrames() ? d.first : 0) +
    '" max="' +
    (usesFrames() ? d.last : 200) +
    '" step="any" oninput="desk.seek(+this.value)">' +
    small(usesFrames() ? "←　→　 Frame" : "Drag the chart or use ←　→");
  if ($("chart")) pointer("chart", (x, y, el) => seek(el.xq(x)));
}
function render() {
  halt();
  // Decode only the streams used by the open tab.
  if ((d.basic || page !== 1) && !videos[0].src)
    videos[0].src = "/api/videos/" + d.key + "/preview";
  if (page === 3 && !videos[1].src) videos[1].src = videos[0].src;
  const nav = pages.map((name, i) => {
    if (i === 0 && archived) return "";
    const reason = unavailable(i);
    return reason
      ? '<button disabled title="' + reason + '">' + name + "</button>"
      : btn(name, "go(" + i + ")", page === i ? "on" : "");
  });
  $("primary").innerHTML = nav.slice(0, 5).join("");
  $("tools").innerHTML =
    (archived
      ? btn("Back to reports", "leave(&quot;review&quot;)", "")
      : nav.slice(5).join("") +
        btn("All tools", "leave(&quot;review&quot;)", "")) +
    '<button data-language translate="no" onclick="desk.changeLanguage()">简体中文</button>';
  if (d.basic) timelinePage();
  else [report, replay, compare, telemetry][page - 1]();
  paint();
  if (page === 3)
    document
      .querySelector(".rowpick.sel")
      ?.scrollIntoView({ block: "nearest" });
  if (!d.basic && page === 1)
    $("lap" + a + fst(a))?.scrollIntoView({ block: "nearest" });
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
    seek((usesFrames() ? frame : q) + (e.key === "ArrowLeft" ? -1 : 1));
  }
};
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && e.target.tagName !== "SELECT") {
    if (archived) leave("review");
    else go(0);
  }
});
