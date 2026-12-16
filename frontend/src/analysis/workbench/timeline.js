// Incomplete sessions still have a time axis. Never manufacture distance traces.
function timelinePage() {
  const tracked = d.cars.length > 0;
  const lapsTotal = allLaps().length;
  const reason = !tracked
    ? "Choose the track and cars to start analysis."
    : !d.hasCalibration
      ? "Calibrate the track for speed and distance."
      : !d.hasFinish
        ? "Set a finish line to time laps."
        : lapsTotal < 2
          ? "Two complete laps are needed for comparison."
          : "Some laps have incomplete distance data. All recorded times are shown.";
  const action = archived
    ? ""
    : !d.hasCalibration
      ? btn("Track setup", "go(5)", "action")
      : !tracked
        ? btn("Choose cars", "go(6)", "action")
        : !d.hasFinish
          ? btn("Place the line", "leave(&quot;finish&quot;)", "action")
          : btn("Review tracking", "go(6)");
  const toolbar =
    page === 0
      ? btn("Saved sessions", "sessions()") +
        btn("Import video", "choose(&quot;&quot;)", "action")
      : (tracked && !archived ? btn("Save session", "sessions()") : "") +
        (tracked ? carSelect() : "") +
        action;
  context(
    page === 0 ? libraryRows.length + " recordings" : "Recording timeline",
    toolbar,
  );
  const cameraView = block(
    head("Camera", num(d.duration, 1) + " s　 /　 " + num(d.fps, 1) + " fps") +
      canvas("cam"),
  );
  const message = add(
    "<span>" + reason + "</span>" + (page === 0 ? action : ""),
    "detail",
  );
  const stats = band(
    tracked
      ? [
          ["Speed", "—", unit, cols[a], "speed"],
          [
            "Peak",
            d.hasSpeed ? num(speed(c(a).stats.top_speed), 1) : "—",
            unit,
          ],
          ["Lap", "—", "", W, "nowLap"],
          ["Best lap", num(raceBest(a)?.total), "s"],
          ["Observed", num(c(a).stats.observed_fraction * 100, 1), "%"],
        ]
      : [
          ["Duration", num(d.duration, 1), "s"],
          ["Frames", d.frames],
          ["Frame rate", num(d.fps, 1), "fps"],
        ],
  );
  if (page === 0) {
    const list = block(
      head("Recordings", "Select to open") +
        '<div class="block">' +
        recordingRows() +
        "</div>",
    );
    const selected = block(
      add(
        '<strong translate="no" style="overflow:hidden;white-space:nowrap;text-overflow:ellipsis">' +
          d.title +
          "</strong>" +
          btn("Watch replay", "go(2)", "action"),
        "quick",
      ) +
        canvas("cam") +
        stats +
        message,
    );
    main("39% 1fr", "1fr", list + selected);
  } else {
    const summary = tracked
      ? tab(
          ["Car", "Laps", "Best lap", "Observed"],
          d.cars.map((car, i) =>
            row(
              [
                label(i),
                car.laps.length,
                num(raceBest(i)?.total),
                num(car.stats.observed_fraction * 100, 1) + "%",
              ],
              "selectCar(" + i + ")",
              i === a,
              cols[i],
            ),
          ),
          "tight",
        )
      : "";
    const times = lapsTotal
      ? tab(
          ["Car", "Lap", "Time", "Missed frames"],
          d.cars.flatMap((car, i) =>
            car.laps.map((l, j) =>
              row(
                [label(i), l.n + (l.est ? " ≈" : ""), num(l.total), l.miss],
                "jumpToLap(" + i + "," + j + ")",
                false,
                cols[i],
                "lap" + i + j,
              ),
            ),
          ),
          "tight",
        )
      : add("No complete laps");
    const side = block(
      head("Session report") +
        summary +
        head("Lap times", lapsTotal ? "Select a lap to jump" : "") +
        '<div class="block">' +
        times +
        "</div>" +
        (!tracked && !archived
          ? add(
              btn("Choose cars", "go(6)") + " " + btn("Track setup", "go(5)"),
              "detail",
            )
          : ""),
    );
    const top = page === 2 && tracked ? cameraPanels() : cameraView;
    const panels = split("1fr 35%", "1fr", [
      top,
      tracked && d.image && page === 2
        ? block(head("Bird’s eye view") + canvas("bird"))
        : side,
    ]);
    const graph = block(head("Speed", unit) + canvas("chart", "interact"));
    main(
      "1fr",
      d.hasSpeed ? "auto 1fr minmax(132px,25%) auto" : "auto 1fr auto",
      stats + panels + (d.hasSpeed ? graph : "") + message,
    );
  }
  player();
}
function jumpToLap(i, j) {
  a = i;
  frame = clamp(fl(laps(i)[j].start), d.first, d.last);
  go(2);
}
function paintTimeline() {
  const data = d.cars.length ? curr(a) : null;
  put("where", time(frame) + " / " + num(d.duration) + " s");
  $("slider").value = frame;
  put("speed", num(speed(data?.[4]), 1));
  if (!d.cars.length) return;
  const j = at(a, frame);
  put("nowLap", j < 0 ? "—" : laps(a)[j].n);
  paintFocusSpeeds();
  if ($("bird")) overhead("bird");
  const selected = $("lap" + a + j);
  const prev = document.querySelector("tr[id^=lap].sel");
  if (selected !== prev) {
    prev?.classList.remove("sel");
    selected?.classList.add("sel");
  }
  const chart = $("chart");
  if (!chart) return;
  const [ctx, w, h] = setup(chart);
  const cache = chart.background;
  if (!cache || cache.width !== chart.width || cache.height !== chart.height) {
    const layer = document.createElement("canvas");
    layer.width = chart.width;
    layer.height = chart.height;
    const pen = layer.getContext("2d");
    pen.setTransform(ctx.getTransform());
    drawTimeline(chart, pen, w, h);
    chart.background = layer;
  }
  ctx.drawImage(chart.background, 0, 0, w, h);
  const x = 45 + ((w - 70) * (frame - d.first)) / Math.max(1, d.last - d.first);
  line(
    ctx,
    [
      [x, 6],
      [x, h - 22],
    ],
    W,
    1.4,
  );
}
function drawTimeline(chart, ctx, w, h) {
  const span = Math.max(1, d.last - d.first),
    x = (f) => 45 + ((w - 70) * (f - d.first)) / span,
    y = (v) => h - 22 - ((h - 39) * v) / d.ceiling;
  chart.xq = (u) => d.first + ((u - 45) * span) / (w - 70);
  for (let n = 0; n <= 3; n++) {
    const v = (n * d.ceiling) / 3;
    text(ctx, num(speed(v), 1), 36, y(v), "#bbb", 11, "right");
    line(
      ctx,
      [
        [45, y(v)],
        [w - 25, y(v)],
      ],
      "#333",
    );
  }
  for (let i = 0; i <= 8; i++) {
    let f = d.first + (i * span) / 8;
    text(ctx, num(f / d.fps, 1) + " s", x(f), h - 10, "#bbb", 11, "center");
  }
  for (let i = 0; i < d.cars.length; i++) {
    ctx.strokeStyle = cols[i];
    ctx.lineWidth = i === a ? 2 : 1;
    ctx.globalAlpha = i === a ? 1 : 0.55;
    let connected = false;
    ctx.beginPath();
    for (let f = d.first; f <= d.last; f++) {
      let v = curr(i, f)?.[4];
      if (Number.isFinite(v)) ctx[connected ? "lineTo" : "moveTo"](x(f), y(v));
      connected = Number.isFinite(v);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}
