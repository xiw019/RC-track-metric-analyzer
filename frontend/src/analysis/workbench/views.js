const allLaps = () => d.cars.flatMap((r) => r.laps),
  best = () => Math.min(...allLaps().map((l) => l.total)),
  order = () =>
    d.cars
      .map((r, i) => i)
      // Cars without a timed lap come last.
      .sort((i, j) => bestTime(i) - bestTime(j) || i - j),
  bestTime = (i) => c(i).stats.best_lap_time ?? Number.MAX_VALUE,
  ideal = (i) => sectorBests(i).reduce((s, t) => s + t, 0);
const add = (s, cl = "note") => '<div class="' + cl + '">' + s + "</div>";
const sectorBests = (i) =>
  [0, 1, 2].map((k) =>
    Math.min(
      ...laps(i)
        .filter((l) => l.traced)
        .map((l) => l.sec[k]),
    ),
  );
function standings() {
  return tab(
    ["Car", "Laps", "Best lap", "Gap", "Ideal", "Max " + unit],
    order().map((i, n) => {
      let t = c(i).stats;
      return row(
        [
          label(i),
          laps(i).length,
          tint(num(t.best_lap_time), n ? W : G),
          n && t.best_lap_time != null ? sg(t.best_lap_time - best()) : "—",
          num(ideal(i)),
          num(speed(t.top_speed), 1),
        ],
        "selectCar(" + i + ")",
        page === 1 && a === i,
        cols[i],
      );
    }),
  );
}
function check(car, lap) {
  if (!laps(car)[lap].traced) return "";
  const index = selection.findIndex((item) =>
    settings.selection.same(item, { car, lap }),
  );
  return (
    '<input type="checkbox" aria-label="L' +
    laps(car)[lap].n +
    '" onclick="event.stopPropagation()" onchange="desk.toggleLap(' +
    car +
    "," +
    lap +
    ')" ' +
    (index < 0 ? "" : 'checked style="accent-color:' + co(index) + '"') +
    ">"
  );
}
function timing() {
  const minimum = best(),
    splits = d.cars.map((_, i) => sectorBests(i));
  const rows = d.cars.flatMap((r, i) => r.laps.map((l, j) => ({ i, j, l })));
  if (sorted) rows.sort((x, y) => x.l.total - y.l.total);
  return tab(
    ["", "Car", "Lap", "Time", "S1", "S2", "S3", "Gap"],
    rows.map(({ i, j, l }) =>
      row(
        [
          check(i, j),
          label(i),
          "L" + l.n + (l.est ? " ≈" : l.miss ? " *" : ""),
          "<b>" + num(l.total) + "</b>",
          ...[0, 1, 2].map((k) =>
            tint(num(l.sec?.[k]), l.sec?.[k] === splits[i][k] ? G : W),
          ),
          l.total === minimum ? tint("Best", G) : sg(l.total - minimum),
        ],
        (l.traced ? "singleLap(" : "showLap(") + i + "," + j + ")",
        false,
        cols[i],
        "lap" + i + "_" + j,
      ),
    ),
    "tight",
  );
}
const quickButton = () => {
  const total = comparable();
  if (total < 2) return "";
  return btn(
    d.cars.filter((r) => r.laps.some((l) => l.traced)).length > 1
      ? "Best per car"
      : total === 2
        ? "Both laps"
        : "Fastest three",
    "quickCompare()",
  );
};
// Lap and speed metrics for one car, in the order the summary shows them.
function carMetrics(i) {
  const times = laps(i).map((l) => l.total);
  const top = times.length ? Math.min(...times) : null;
  const length = Number.isFinite(d.length) && d.length > 0 ? d.length : null;
  return {
    laps: [
      ["Timed laps", times.length],
      ["Best lap", num(top), "s", i === order()[0] ? A : W],
      ["Average lap", num(c(i).average), "s"],
      ["Ideal lap", num(ideal(i)), "s", G],
      ["Consistency", num(c(i).consistency, 1), "%"],
    ],
    speed: [
      ["Peak speed", num(speed(c(i).peak), 1), unit],
      ["Average speed", num(speed(c(i).stats.average_speed), 1), unit],
      [
        "Best lap speed",
        num(speed(length && top && (length / top) * 3.6), 1),
        unit,
      ],
      ["Distance tracked", num(c(i).stats.measured_distance, 1), "m"],
      ["Peak G", num(c(i).maxG, 2), "g"],
    ],
    length,
  };
}
// One table for every case: the fastest car alone, or every car when
// expanded. Collapsing changes only the number of rows.
function summary() {
  const fastest = order()[0];
  const multi = d.cars.length > 1;
  const open = multi && summaryOpen;
  const rows = (open ? order() : [fastest]).map((i) => [i, carMetrics(i)]);
  const heads = rows[0][1];
  const toggle = multi
    ? '<button class="flat summaryToggle" onclick="desk.toggleSummary()" aria-expanded="' +
      open +
      '">' +
      (open
        ? "<span>Fastest car only</span> ▴"
        : "<span>All cars</span> · " + d.cars.length + " ▾") +
      "</button>"
    : "";
  const cell = ([, v, u = "", t = W]) =>
    '<td><strong style="color:' + t + '">' + v + "</strong><i>" + u + "</i></td>";
  return add(
    '<table class="summaryTable"><thead><tr><th class="groupLabel">' +
      (multi && !open ? "Fastest car" : "") +
      '</th><th colspan="5" class="groupLabel">Lap times</th>' +
      '<th colspan="5" class="groupLabel"><span>Speed and distance</span>' +
      '<span class="summaryTools">' +
      small("Lap length") +
      "<b>" +
      num(heads.length, 1) +
      "</b><i>m</i>" +
      toggle +
      "</span></th></tr><tr><th>Car</th>" +
      [...heads.laps, ...heads.speed].map(([l]) => "<th>" + l + "</th>").join("") +
      "</tr></thead><tbody>" +
      rows
        .map(
          ([i, r]) =>
            "<tr" +
            (open && i === fastest ? ' class="lead"' : "") +
            "><td>" +
            label(i) +
            "</td>" +
            [...r.laps, ...r.speed].map(cell).join("") +
            "</tr>",
        )
        .join("") +
      "</tbody></table>",
    "summaryBar",
  );
}
function report() {
  const single = d.cars.length === 1;
  context(
    "Run overview",
    carSelect() +
      quickButton() +
      (selection.length
        ? btn("Clear", "clear()") +
          btn(
            "<span>" +
              (selection.length === 1 ? "Analyze lap" : "Compare laps") +
              "</span> · " +
              selection.length,
            "go(3)",
            "action",
          )
        : ""),
  );
  const metrics = summary();
  // Compact rows for every car, then a live G circle for the selected car.
  const right = block(
    head("Current cars", "Speed") +
      add(
        d.cars
          .map(
            (r, i) =>
              '<div class="driver' +
              (i === a && d.cars.length > 1 ? " on" : "") +
              '"><b>' +
              label(i) +
              '</b><strong id="liveSpeed' +
              i +
              '"></strong><span id="liveLap' +
              i +
              '"></span><button class="flat" id="jump' +
              i +
              '">Analyze lap</button></div>',
          )
          .join(""),
        "drivers",
      ) +
      '<div class="liveG"><canvas id="liveG"></canvas><div class="gRead">' +
      small("Cornering") +
      '<strong id="gLat">—</strong><span id="gTurn"></span>' +
      small("Braking / acceleration") +
      '<strong id="gLong">—</strong><span id="gPhase"></span>' +
      "</div></div>",
  );
  // Without a measured racing line, only the overhead view can be drawn.
  if (!d.path) trackLayer = 1;
  const layer = d.path
    ? switcher(
        ["All lines", "Bird’s eye view", "Acceleration"],
        "setLayer",
        trackLayer,
      )
    : "Bird’s eye view";
  const legend =
    trackLayer === 1
      ? speedLegend()
      : trackLayer === 2
        ? chip(settings.trends.decel.color) +
          "Slowing　 " +
          chip(settings.trends.steady.color) +
          "Steady　 " +
          chip(settings.trends.accel.color) +
          "Acceleration"
        : "Dashed lines show tracking gaps";
  const media = add(
    block(
      head("Recorded video", btn("Expand", "zoom(&quot;cam&quot;)")) +
        canvas("cam"),
    ) +
      block(
        head(layer) +
          (trackLayer === 1 ? canvas("bird") : canvas("map")) +
          add(legend, "legend"),
      ) +
      right,
    "media overviewMedia",
  );
  const times = block(
    head("Lap times", btn(sorted ? "Lap order" : "Sort by time", "sort()")) +
      add(timing(), "block") +
      add("Personal best sector　 ·　 * Gaps　 ·　 ≈ Estimated") +
      (comparable() < allLaps().length
        ? add("Laps with — have no distance data and cannot be compared.")
        : ""),
  );
  const rankings = block(
    head("Classification", "Ranked by best lap") + add(standings(), "block"),
  );
  const trends = block(
    head("Lap progression", "Time in seconds") + canvas("pacegraph"),
  );
  main(
    "1fr",
    "auto",
    metrics +
      media +
      '<div id="transport"></div>' +
      add(
        add(times + rankings, "column") +
          add(trends + block(breakdown()), "column"),
        "overviewTables",
      ),
  );
  player();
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
function laplist() {
  return d.cars
    .map((r, i) =>
      r.laps
        .map((l, j) => {
          const slot = selection.findIndex((k) => k.car === i && k.lap === j);
          return (
            '<div class="rowpick ' +
            (slot === 0 ? "sel" : "") +
            (l.traced ? "" : 'off" title="No distance data') +
            '" style="--c:' +
            (slot < 0 ? cols[i] : co(slot)) +
            '">' +
            check(i, j) +
            btn(
              "<span>" +
                (slot >= 0 ? chip(co(slot)) : "") +
                r.name +
                " L" +
                l.n +
                (l.est ? " ≈" : l.miss ? " *" : "") +
                "</span><strong>" +
                num(l.total) +
                "</strong>",
              (l.traced ? "focusLap(" : "showLap(") + i + "," + j + ")",
              "pick",
            ) +
            "</div>"
          );
        })
        .join(""),
    )
    .join("");
}
function splits() {
  const many = selection.length > 1;
  return add(
    [0, 1, 2, 3]
      .map((j) => {
        const value = (i) => (j === 3 ? race(i).total : race(i).sec[j]);
        const delta = many ? value(0) - value(1) : 0;
        return (
          '<button id="part' +
          j +
          '" onclick="desk.part(' +
          j +
          ')"><b>' +
          (j === 3 ? "Whole lap" : "S" + (j + 1) + " ↗") +
          "</b>" +
          (many
            ? tint(sg(delta) + " s", tone(delta)) + tint(num(value(1)), co(1))
            : "") +
          tint(num(value(0)), co(0)) +
          "</button>"
        );
      })
      .join(""),
    "parts",
  );
}
function compare() {
  const many = selection.length > 1;
  const refs = many
    ? small("Reference") +
      '<select aria-label="Reference lap" onchange="desk.chooseRef(+this.value)">' +
      selection
        .map(
          (_, i) =>
            '<option value="' +
            i +
            '" ' +
            (i === 1 ? "selected" : "") +
            ">" +
            who(i) +
            " · " +
            num(race(i).total) +
            "</option>",
        )
        .join("") +
      "</select>"
    : "";
  context(
    many ? "Compare laps" : "Selected lap",
    quickButton() +
      (many
        ? btn(
            "Focus only",
            "singleLap(" + selection[0].car + "," + selection[0].lap + ",true)",
          ) + refs
        : ""),
  );
  const turns = d.turns
    .map((t, i) => btn(esc(t.name), "turn(" + i + ")"))
    .join("");
  const left = add(
    block(
      head("Select lap", selection.length + " / " + comparable()) +
        add(laplist(), "block"),
    ) +
      (turns ? block(head("Jump to corner") + add(turns, "turns")) : "") +
      block(head("G meter") + canvas("meter")),
    "lapRail",
  );
  function cameraView(i) {
    const id = i ? "focusB" : "focusA";
    return block(
      head(
        i ? "Reference" : "Focus lap",
        btn("Expand", "zoom(&quot;" + id + "&quot;)"),
      ) + videoPanel(id, who(i), co(i)),
    );
  }
  const media = add(
    (many ? cameraView(1) : "") +
      cameraView(0) +
      block(
        head("Racing lines", '<span id="where"></span>') +
          canvas("map", "interact"),
      ),
    many ? "media pair" : "media solo",
  );
  const keys = selectedChannels();
  const toggles = [
    [4, "Speed"],
    [0, "Time gap"],
    [5, "Acceleration"],
    [7, "Lat G"],
    [6, "Long G"],
  ]
    .filter(([k]) => many || k !== 0)
    .map(([k, name]) =>
      btn(name, "channel(" + k + ")", keys.includes(k) ? "flat on" : "flat"),
    )
    .join("");
  const data = band([
    ["Distance", "—", "m", W, "dist"],
    ["Speed", "—", unit, co(0), "speed"],
    ["Acceleration", "—", "m/s²", W, "acc"],
    ["Lateral", "—", "g", W, "lat"],
    ["Longitudinal", "—", "g", W, "long"],
    ...(many ? [["Time gap", "—", "s", W, "gap"]] : []),
  ]);
  const graph = block(
    head("Distance traces", add(toggles, "tools")) +
      '<div class="traces" style="--rows:' +
      keys.length +
      '">' +
      canvas("chart", "interact") +
      "</div>",
  );
  main(
    "",
    "",
    left +
      add(
        media + '<div id="transport"></div>' + splits() + data + graph,
        "lapBody",
      ),
  );
  player();
  pointer("map", (x, y, el) => {
    const pts = el.points.map(([u, v]) => Math.hypot(u - x, v - y));
    seek(pts.indexOf(Math.min(...pts)));
  });
}
function breakdown() {
  const lap = fstTraced(a);
  const title = label(a) + "　<span>Sector potential</span>";
  if (lap < 0)
    return (
      head(title) +
      add(laps(a).length ? "No distance data" : "No complete laps", "detail")
    );
  const pb = laps(a)[lap],
    fast = sectorBests(a),
    spread = Math.max(...laps(a).map((l) => l.total)) - pb.total;
  return (
    head(
      title,
      "Compared with best lap " + pb.n,
    ) +
    '<div class="sectors">' +
    tab(
      ["Sector", "Best lap", "Fastest split", "From", "Potential"],
      fast.map((t, j) => {
        let k = laps(a).findIndex((l) => l.sec?.[j] === t),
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
  selection = [
    { car: a, lap: fstTraced(a) },
    { car: a, lap: k },
  ];
  go(3);
  part(j);
}
const raceBest = (i) => laps(i)[fst(i)];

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
