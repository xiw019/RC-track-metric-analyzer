const allLaps = () => d.cars.flatMap((r) => r.laps),
  best = () => Math.min(...allLaps().map((l) => l.total)),
  order = () =>
    d.cars
      .map((r, i) => i)
      .sort((i, j) => c(i).stats.best_lap_time - c(j).stats.best_lap_time),
  ideal = (i) =>
    [0, 1, 2].reduce(
      (s, j) => s + Math.min(...laps(i).map((l) => l.sec[j])),
      0,
    ),
  legend = () => d.cars.map((r, i) => label(i)).join("　 ");
const add = (s, cl = "note") => '<div class="' + cl + '">' + s + "</div>",
  space = '<span class="sp"></span>',
  next = () => btn("Compare laps", "go(3)", "action");
function standings(compact = false) {
  return tab(
    [
      "Car",
      "Laps",
      "Best lap",
      "Gap",
      ...(compact ? [] : ["Ideal", "Max " + unit]),
    ],
    order().map((i, n) => {
      let t = c(i).stats;
      return row(
        [
          label(i),
          laps(i).length,
          tint(num(t.best_lap_time), n ? W : G),
          n ? sg(t.best_lap_time - best()) : "—",
          ...(compact ? [] : [num(ideal(i)), num(speed(t.top_speed), 1)]),
        ],
        "selectCar(" + i + ")",
        page === 1 && a === i,
        cols[i],
      );
    }),
  );
}
function sectors(i, j) {
  return laps(i)[j].sec.map((t, n) =>
    tint(num(t), t === Math.min(...laps(i).map((l) => l.sec[n])) ? G : W),
  );
}
function timing() {
  return tab(
    ["Car", "Lap", "S1", "S2", "S3", "Time", "Gap"],
    d.cars.flatMap((r, i) =>
      r.laps.map((l, j) =>
        row(
          [
            label(i),
            l.n + (l.est ? " ≈" : l.miss ? " *" : ""),
            ...sectors(i, j),
            "<b>" + num(l.total) + "</b>",
            l.total === best() ? tint("Best", G) : sg(l.total - best()),
          ],
          "chooseLap(" + i + "," + j + ",2)",
          false,
          cols[i],
          "lap" + i + j,
        ),
      ),
    ),
    "tight",
  );
}
function library() {
  context(
    libraryRows.length + " recordings",
    btn("Saved sessions", "halt();onSessions()") +
      btn("Import video", "choose(&quot;&quot;)", "action"),
  );
  const names = recordingRows();
  const left = block(
    head("Recordings", "Select to open") +
      '<div class="block">' +
      names +
      "</div>" +
      head("Classification", "By best lap") +
      standings(true),
  );
  const right = block(
    add(
      '<div style="min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"><strong>' +
        d.title +
        "</strong><br>" +
        small(num(d.duration, 1) + " s　 /　 " + num(d.fps, 1) + " fps") +
        "</div>" +
        btn("Open report　 →", "go(1)", "action"),
      "quick",
    ) +
      canvas("cam") +
      band([
        ["Best lap", num(best()), "s", G],
        ["Cars", d.cars.length],
        ["Timed laps", allLaps().length],
        ["Reference line", num(d.length, 1), "m"],
      ]) +
      add(
        btn("Watch replay", "go(2)") +
          space +
          btn("Telemetry", "go(4)") +
          next(),
        "detail",
      ),
  );
  main("39% 1fr", "1fr", left + right);
  foot(
    "Local library" +
      space +
      "Open a recording to review the session or complete setup.",
  );
}
function report() {
  context(
    "Session report",
    (archived ? "" : btn("Save session", "halt();onSessions()")) +
      carSelect() +
      btn("Watch replay", "go(2)") +
      next(),
  );
  let left = split("1fr", "minmax(0,1fr) auto", [
    block(
      head("Classification", "Ranked by best lap") +
        standings() +
        head("Lap times", "Select a lap to replay") +
        '<div class="block">' +
        timing() +
        add(chip(G) + "Personal best sector　 ·　 * Gaps　 ·　 ≈ Estimated") +
        "</div>",
    ),
    block(breakdown()),
  ]);
  let right = split("1fr", "1.7fr 1fr", [
    block(
      head("Fastest lines", legend()) +
        canvas("map") +
        add(
          "Dashed lines show tracking gaps　 ·　 " + num(d.length, 1) + " m",
          "legend",
        ),
    ),
    block(head("Lap progression", "Time in seconds") + canvas("pacegraph")),
  ]);
  main(
    "1fr",
    "auto 1fr",
    band([
      ["Fastest car", c(order()[0]).name, "", cols[order()[0]]],
      ["Best lap", num(best()), "s"],
      ["Timed laps", allLaps().length],
      [
        "Peak speed",
        num(speed(Math.max(...d.cars.map((r) => r.stats.top_speed))), 1),
        unit,
      ],
      ["Observed", num(c(a).stats.observed_fraction * 100, 1), "%", cols[a]],
    ]) + split("50% 1fr", "1fr", [left, right]),
  );
  foot(
    "Recorded timing　 /　 " +
      allLaps().filter((l) => l.miss).length +
      " of " +
      allLaps().length +
      " laps contain tracking gaps" +
      space +
      "Select a car to inspect its sector potential",
  );
}
function videoPanel(id, name, color, read = "") {
  return (
    '<figure><canvas id="' +
    id +
    '"></canvas><span class="tag" style="color:' +
    color +
    '">' +
    name +
    '</span><span class="readout" id="r' +
    id +
    '">' +
    read +
    "</span></figure>"
  );
}
function replay() {
  let t = c(a).stats;
  context(
    "Synchronized replay",
    carSelect() + btn("Lap analysis", "go(3)") + btn("Telemetry", "go(4)"),
  );
  const live = cameraPanels();
  let left = split("1fr", "minmax(0,1fr) auto minmax(165px,31%)", [
    live,
    band([
      ["Speed", "—", unit, cols[a], "speed"],
      ["Average", num(speed(t.average_speed), 1), unit],
      ["Peak", num(speed(t.top_speed), 1), unit],
      ["Lap", "—", "", W, "nowLap"],
      ["Best", num(t.best_lap_time), "s"],
    ]),
    block(
      head("Lap times", "Select a lap to jump") +
        '<div class="block">' +
        timing() +
        "</div>",
    ),
  ]);
  let right = split("1fr", "1fr 1fr", [
    block(
      head("Bird’s eye view", label(a) + "　<span>Current lap</span>") +
        canvas("bird") +
        add("Speed　 " + speedLegend(), "legend"),
    ),
    block(
      head(
        "Simulated racing line",
        label(a) + "　<span>Best lap " + laps(a)[fst(a)].n + "</span>",
      ) +
        canvas("map") +
        add(
          chip(settings.trends.decel.color) +
            "Slowing　 " +
            chip(settings.trends.steady.color) +
            "Steady　 " +
            chip(settings.trends.accel.color) +
            "Acceleration",
          "legend",
        ),
    ),
  ]);
  main("65% 1fr", "1fr", left + right);
  player();
}
function chooseRef(k) {
  let [i, j] = k.split(",").map(Number);
  b = i;
  lb = j;
  halt();
  render();
}
const refs = () =>
  small("Reference") +
  '<select aria-label="Reference lap" onchange="chooseRef(this.value)">' +
  d.cars
    .map((r, i) =>
      r.laps
        .map((l, j) =>
          i === a && j === la
            ? ""
            : '<option value="' +
              i +
              "," +
              j +
              '" ' +
              (i === b && j === lb ? "selected" : "") +
              ">" +
              r.name +
              "　L" +
              l.n +
              "　 " +
              num(l.total) +
              "</option>",
        )
        .join(""),
    )
    .join("") +
  "</select>";
function laplist() {
  return d.cars
    .map((r, i) =>
      r.laps
        .map((l, j) =>
          btn(
            label(i) +
              space +
              small("L" + l.n) +
              "<strong>" +
              num(l.total) +
              "</strong>",
            "chooseLap(" + i + "," + j + ")",
            "rowpick " + (i === a && j === la ? "sel" : ""),
          ).replace(
            'class="rowpick',
            'style="--c:' + cols[i] + '" class="rowpick',
          ),
        )
        .join(""),
    )
    .join("");
}
function splitTimes() {
  return tab(
    ["", "Lap", "Ref", "Δ s"],
    [0, 1, 2, 3].map((j) => {
      let v = [0, 1].map((i) => (j === 3 ? race(i).total : race(i).sec[j])),
        dlt = v[0] - v[1];
      return row(
        [
          j === 3 ? "Lap" : "S" + (j + 1),
          num(v[0]),
          num(v[1]),
          tint(sg(dlt), tone(dlt)),
        ],
        "part(" + j + ")",
        j === activePart,
        W,
        "part" + j,
      );
    }),
    "tight",
  );
}
function compare() {
  context("Distance sync", refs() + btn("Telemetry", "go(4)"));
  let left = block(
    head("Select lap", "Seconds") +
      '<div class="block">' +
      laplist() +
      "</div>" +
      head("Sector times", "Lap minus reference") +
      splitTimes(),
  );
  let mid = block(
    videoPanel("focusA", who(0), co(0)) + videoPanel("focusB", who(1), co(1)),
  );
  let right = block(
    head("Racing lines", pair()) +
      canvas("map", "interact") +
      add("Dashed lines show tracking gaps", "legend"),
  );
  main(
    "1fr",
    "56% 1fr",
    split("minmax(254px,19%) 1fr 1.02fr", "1fr", [left, mid, right]) +
      block(
        head("Speed and time gap", '<span id="compareLive"></span>') +
          canvas("chart", "interact"),
      ),
  );
  player();
  pointer("map", (x, y, el) => {
    let pts = el.points.map(([u, v]) => Math.hypot(u - x, v - y));
    seek(pts.indexOf(Math.min(...pts)));
  });
}
function telemetry() {
  context("Telemetry", refs() + btn("Lap analysis", "go(3)"));
  let left = block(
    head("Distance traces", pair()) +
      canvas("chart", "interact") +
      add(
        small("Corners") +
          '<div class="cornerList">' +
          d.turns.map((t, i) => btn(esc(t.name), "turn(" + i + ")")).join("") +
          "</div>" +
          space,
        "detail",
      ),
  );
  let right = block(
    head("Selected lap", small("Distance sync")) +
      '<select aria-label="Selected lap" style="margin:8px 12px" onchange="chooseLap(...this.value.split(String.fromCharCode(44)).map(Number))">' +
      d.cars
        .map((r, i) =>
          r.laps
            .map(
              (l, j) =>
                "<option " +
                (i === a && j === la ? "selected" : "") +
                ' value="' +
                i +
                "," +
                j +
                '">' +
                r.name +
                "　 L" +
                l.n +
                "　　" +
                num(l.total) +
                " s</option>",
            )
            .join(""),
        )
        .join("") +
      "</select>" +
      videoPanel("focusA", who(0), co(0)) +
      head("G meter", "Lateral and longitudinal") +
      canvas("meter"),
  );
  main(
    "1fr",
    "auto 1fr",
    band([
      ["Distance", "—", "m", W, "dist"],
      ["Speed", "—", unit, co(0), "speed"],
      ["Acceleration", "—", "m/s²", W, "acc"],
      ["Lateral", "—", "g", W, "lat"],
      ["Longitudinal", "—", "g", W, "long"],
      ["Time gap", "—", "s", W, "gap"],
    ]) + split("1fr 27%", "1fr", [left, right]),
  );
  player();
}
function breakdown() {
  const pb = raceBest(a),
    fast = [0, 1, 2].map((j) => Math.min(...laps(a).map((l) => l.sec[j]))),
    spread = Math.max(...laps(a).map((l) => l.total)) - pb.total;
  return (
    head(
      label(a) + "　<span>Sector potential</span>",
      "Compared with best lap " + pb.n,
    ) +
    '<div class="sectors">' +
    tab(
      ["Sector", "Best lap", "Fastest split", "From", "Potential"],
      fast.map((t, j) => {
        let k = laps(a).findIndex((l) => l.sec[j] === t),
          z = pb.sec[j] - t;
        return row(
          [
            "S" + (j + 1),
            num(pb.sec[j]),
            num(t),
            "L" + laps(a)[k].n,
            z > 0.0005 ? tint(num(z), A) : "—",
          ],
          z > 0.0005 ? "inspect(" + j + "," + k + ")" : "",
        );
      }),
      "tight",
    ) +
    "</div>" +
    band([
      ["Best lap", num(pb.total), "s"],
      ["Ideal lap", num(ideal(a)), "s"],
      ["Potential", num(pb.total - ideal(a)), "s", A],
      [
        c(a).consistency == null ? "Lap range" : "Consistency",
        c(a).consistency == null
          ? laps(a).length > 1
            ? num(spread)
            : "—"
          : num(c(a).consistency, 1),
        c(a).consistency == null ? "s" : "%",
      ],
    ])
  );
}
function inspect(j, k) {
  b = a;
  lb = k;
  la = fst(a);
  go(3);
  part(j);
}
const raceBest = (i) => laps(i)[fst(i)];

function recordingRows() {
  const names = libraryRows
    .map((r, i) =>
      btn(
        '<span style="min-width:0;text-align:left;overflow:hidden;text-overflow:ellipsis">' +
          esc(r.name.replace(/^[a-f0-9]{8}_/i, "")) +
          "<br>" +
          small(esc(r.folder || "Local recordings")) +
          "</span>" +
          space +
          small(r.tracked ? "Tracked" : "Video"),
        "openRow(" + i + ")",
        "rowpick " + (r.id === d.key ? "sel" : ""),
      ).replace(
        'class="rowpick',
        'style="height:60px;--c:#ddd" class="rowpick',
      ),
    )
    .join("");
  return names;
}

function cameraPanels() {
  return split("1fr " + (d.cars.length > 3 ? "31%" : "23%"), "1fr", [
    block(head("Camera", "Fading trail　 /　 0.8 s") + canvas("cam")),
    block(
      head("Car focus") +
        split(
          d.cars.length > 3 ? "1fr 1fr" : "1fr",
          "repeat(" +
            Math.ceil(d.cars.length / (d.cars.length > 3 ? 2 : 1)) +
            ",1fr)",
          d.cars.map((r, i) => videoPanel("focus" + i, r.name, cols[i])),
          "flex:1",
        ),
    ),
  ]);
}
