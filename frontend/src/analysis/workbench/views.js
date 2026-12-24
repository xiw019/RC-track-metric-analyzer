import { same } from "./selection.ts";
import { trends } from "../../replay/speedColors.ts";
import {
  small,
  chip,
  btn,
  block,
  head,
  canvas,
  band,
  split,
  tab,
  row,
  switcher,
  add,
  action,
} from "./markup.js";
import { num, sg } from "./measurements.js";

export function createViews(desk) {
  const { state } = desk;
  const allLaps = () => state.data.cars.flatMap((r) => r.laps),
    best = () => Math.min(...allLaps().map((l) => l.total)),
    order = () =>
      state.data.cars
        .map((_, i) => i)
        .sort(
          (i, j) =>
            desk.carAt(i).stats.best_lap_time -
            desk.carAt(j).stats.best_lap_time,
        ),
    ideal = (i) => sectorBests(i).reduce((s, t) => s + t, 0);
  const sectorBests = (i) =>
    [0, 1, 2].map((k) => Math.min(...desk.lapsFor(i).map((l) => l.sec[k])));
  function standings() {
    return tab(
      ["Car", "Laps", "Best lap", "Gap", "Ideal", "Max " + state.unit],
      order().map((i, n) => {
        let t = desk.carAt(i).stats;
        return row(
          [
            desk.label(i),
            desk.lapsFor(i).length,
            desk.tint(num(t.best_lap_time), n ? desk.W : desk.G),
            n ? sg(t.best_lap_time - best()) : "—",
            num(ideal(i)),
            num(desk.speed(t.top_speed), 1),
          ],
          ["selectCar", i],
          state.page === 1 && state.activeCar === i,
          desk.cols[i],
        );
      }),
    );
  }
  function check(car, lap) {
    const index = state.selection.findIndex((item) => same(item, { car, lap }));
    return (
      '<input type="checkbox" aria-label="L' +
      desk.lapsFor(car)[lap].n +
      '" ' +
      action(["toggleLap", car, lap]) +
      " " +
      (index < 0 ? "" : 'checked style="accent-color:' + desk.co(index) + '"') +
      ">"
    );
  }
  function timing() {
    const minimum = best(),
      splits = state.data.cars.map((_, i) => sectorBests(i));
    const rows = state.data.cars.flatMap((r, i) =>
      r.laps.map((l, j) => ({ i, j, l })),
    );
    if (state.sorted) rows.sort((x, y) => x.l.total - y.l.total);
    return tab(
      ["", "Car", "Lap", "Time", "S1", "S2", "S3", "Gap"],
      rows.map(({ i, j, l }) =>
        row(
          [
            check(i, j),
            desk.label(i),
            "L" + l.n + (l.est ? " ≈" : l.miss ? " *" : ""),
            "<b>" + num(l.total) + "</b>",
            ...l.sec.map((t, k) =>
              desk.tint(num(t), t === splits[i][k] ? desk.G : desk.W),
            ),
            l.total === minimum
              ? desk.tint("Best", desk.G)
              : sg(l.total - minimum),
          ],
          ["singleLap", i, j],
          false,
          desk.cols[i],
          "lap" + i + "_" + j,
        ),
      ),
      "tight",
    );
  }
  const quickButton = () =>
    btn(
      state.data.cars.length > 1
        ? "Best per car"
        : desk.lapsFor(0).length === 2
          ? "Both laps"
          : "Fastest three",
      "quickCompare",
    );
  // Lap and speed metrics for one car, in the order the summary shows them.
  function carMetrics(i) {
    const times = desk.lapsFor(i).map((l) => l.total);
    const top = times.length ? Math.min(...times) : null;
    const length =
      Number.isFinite(state.data.length) && state.data.length > 0
        ? state.data.length
        : null;
    return {
      laps: [
        ["Timed laps", times.length],
        ["Best lap", num(top), "s", i === order()[0] ? desk.A : desk.W],
        ["Average lap", num(desk.carAt(i).average), "s"],
        ["Ideal lap", num(ideal(i)), "s", desk.G],
        ["Consistency", num(desk.carAt(i).consistency, 1), "%"],
      ],
      speed: [
        ["Peak speed", num(desk.speed(desk.carAt(i).peak), 1), state.unit],
        [
          "Average speed",
          num(desk.speed(desk.carAt(i).stats.average_speed), 1),
          state.unit,
        ],
        [
          "Best lap speed",
          num(desk.speed(length && top && (length / top) * 3.6), 1),
          state.unit,
        ],
        [
          "Distance tracked",
          num(desk.carAt(i).stats.measured_distance, 1),
          "m",
        ],
        ["Peak G", num(desk.carAt(i).maxG, 2), "g"],
      ],
      length,
    };
  }
  // One table for every case: the fastest car alone, or every car when
  // expanded. Collapsing changes only the number of rows.
  function summary() {
    const fastest = order()[0];
    const multi = state.data.cars.length > 1;
    const open = multi && state.summaryOpen;
    const rows = (open ? order() : [fastest]).map((i) => [i, carMetrics(i)]);
    const heads = rows[0][1];
    const toggle = multi
      ? '<button class="flat summaryToggle" data-action="toggleSummary" aria-expanded="' +
        open +
        '">' +
        (open
          ? "<span>Fastest car only</span> ▴"
          : "<span>All cars</span> · " + state.data.cars.length + " ▾") +
        "</button>"
      : "";
    const cell = ([, v, u = "", t = desk.W]) =>
      '<td><strong style="color:' +
      t +
      '">' +
      v +
      "</strong><i>" +
      u +
      "</i></td>";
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
        [...heads.laps, ...heads.speed]
          .map(([l]) => "<th>" + l + "</th>")
          .join("") +
        "</tr></thead><tbody>" +
        rows
          .map(
            ([i, r]) =>
              "<tr" +
              (open && i === fastest ? ' class="lead"' : "") +
              "><td>" +
              desk.label(i) +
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
    desk.context(
      "Run overview",
      desk.carSelect() +
        quickButton() +
        (state.selection.length
          ? btn("Clear", "clear") +
            btn(
              "<span>" +
                (state.selection.length === 1
                  ? "Analyze lap"
                  : "Compare laps") +
                "</span> · " +
                state.selection.length,
              ["go", 3],
              "action",
            )
          : ""),
    );
    const metrics = summary();
    // Compact rows for every car, then a live G circle for the selected car.
    const right = block(
      head("Current cars", "Speed") +
        add(
          state.data.cars
            .map(
              (_, i) =>
                '<div class="driver' +
                (i === state.activeCar && state.data.cars.length > 1
                  ? " on"
                  : "") +
                '"><b>' +
                desk.label(i) +
                '</b><strong id="liveSpeed' +
                i +
                '"></strong><span id="liveLap' +
                i +
                '"></span><button class="flat" data-action="singleLap" id="jump' +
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
    const layer = switcher(
      ["All lines", "Bird’s eye view", "Acceleration"],
      "setLayer",
      state.trackLayer,
    );
    const legend =
      state.trackLayer === 1
        ? desk.speedLegend()
        : state.trackLayer === 2
          ? chip(trends.decel.color) +
            "Slowing　 " +
            chip(trends.steady.color) +
            "Steady　 " +
            chip(trends.accel.color) +
            "Acceleration"
          : "Dashed lines show tracking gaps";
    const media = add(
      block(
        head("Recorded video", btn("Expand", ["zoom", "cam"])) + canvas("cam"),
      ) +
        block(
          head(layer) +
            (state.trackLayer === 1 ? canvas("bird") : canvas("map")) +
            add(legend, "legend"),
        ) +
        right,
      "media overviewMedia",
    );
    const times = block(
      head(
        "Lap times",
        btn(state.sorted ? "Lap order" : "Sort by time", "sort"),
      ) +
        add(timing(), "block") +
        add("Personal best sector　 ·　 * Gaps　 ·　 ≈ Estimated"),
    );
    const rankings = block(
      head("Classification", "Ranked by best lap") + add(standings(), "block"),
    );
    const lapTimes = block(
      head("Lap progression", "Time in seconds") + canvas("pacegraph"),
    );
    desk.main(
      "1fr",
      "auto",
      metrics +
        media +
        '<div id="transport"></div>' +
        add(
          add(times + rankings, "column") +
            add(lapTimes + block(breakdown()), "column"),
          "overviewTables",
        ),
    );
    desk.player();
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
    return state.data.cars
      .map((r, i) =>
        r.laps
          .map((l, j) => {
            const slot = state.selection.findIndex(
              (k) => k.car === i && k.lap === j,
            );
            return (
              '<div class="rowpick ' +
              (slot === 0 ? "sel" : "") +
              '" style="--c:' +
              (slot < 0 ? desk.cols[i] : desk.co(slot)) +
              '">' +
              check(i, j) +
              btn(
                "<span>" +
                  (slot >= 0 ? chip(desk.co(slot)) : "") +
                  r.name +
                  " L" +
                  l.n +
                  (l.est ? " ≈" : l.miss ? " *" : "") +
                  "</span><strong>" +
                  num(l.total) +
                  "</strong>",
                ["focusLap", i, j],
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
    const many = state.selection.length > 1;
    return add(
      [0, 1, 2, 3]
        .map((j) => {
          const value = (i) =>
            j === 3 ? desk.selectedLap(i).total : desk.selectedLap(i).sec[j];
          const delta = many ? value(0) - value(1) : 0;
          return (
            '<button id="part' +
            j +
            '" ' +
            action(["part", j]) +
            "><b>" +
            (j === 3 ? "Whole lap" : "S" + (j + 1) + " ↗") +
            "</b>" +
            (many
              ? desk.tint(sg(delta) + " s", desk.tone(delta)) +
                desk.tint(num(value(1)), desk.co(1))
              : "") +
            desk.tint(num(value(0)), desk.co(0)) +
            "</button>"
          );
        })
        .join(""),
      "parts",
    );
  }
  function compare() {
    const many = state.selection.length > 1;
    const refs = many
      ? small("Reference") +
        '<select aria-label="Reference lap" data-action="chooseRef">' +
        state.selection
          .map(
            (_, i) =>
              '<option value="' +
              i +
              '" ' +
              (i === 1 ? "selected" : "") +
              ">" +
              desk.lapName(i) +
              " · " +
              num(desk.selectedLap(i).total) +
              "</option>",
          )
          .join("") +
        "</select>"
      : "";
    desk.context(
      many ? "Compare laps" : "Selected lap",
      quickButton() +
        (many
          ? btn("Focus only", [
              "singleLap",
              state.selection[0].car,
              state.selection[0].lap,
              true,
            ]) + refs
          : ""),
    );
    const turns = state.data.turns
      .map((t, i) => btn(desk.esc(t.name), ["turn", i]))
      .join("");
    const left = add(
      block(
        head("Select lap", state.selection.length + " / " + allLaps().length) +
          add(laplist(), "block"),
      ) +
        (turns ? block(head("Jump to corner") + add(turns, "turns")) : "") +
        block(head("G meter") + canvas("meter")),
      "lapRail",
    );
    function cameraView(i) {
      const id = i ? "focusB" : "focusA";
      return block(
        head(i ? "Reference" : "Focus lap", btn("Expand", ["zoom", id])) +
          videoPanel(id, desk.lapName(i), desk.co(i)),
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
    const keys = desk.selectedChannels();
    const toggles = [
      [4, "Speed"],
      [0, "Time gap"],
      [5, "Acceleration"],
      [7, "Lat G"],
      [6, "Long G"],
    ]
      .filter(([k]) => many || k !== 0)
      .map(([k, name]) =>
        btn(name, ["channel", k], keys.includes(k) ? "flat on" : "flat"),
      )
      .join("");
    const data = band([
      ["Distance", "—", "m", desk.W, "dist"],
      ["Speed", "—", state.unit, desk.co(0), "speed"],
      ["Acceleration", "—", "m/s²", desk.W, "acc"],
      ["Lateral", "—", "g", desk.W, "lat"],
      ["Longitudinal", "—", "g", desk.W, "long"],
      ...(many ? [["Time gap", "—", "s", desk.W, "gap"]] : []),
    ]);
    const graph = block(
      head("Distance traces", add(toggles, "tools")) +
        '<div class="traces" style="--rows:' +
        keys.length +
        '">' +
        canvas("chart", "interact") +
        "</div>",
    );
    desk.main(
      "",
      "",
      left +
        add(
          media + '<div id="transport"></div>' + splits() + data + graph,
          "lapBody",
        ),
    );
    desk.player();
    desk.pointer("map", (x, y, el) => {
      const pts = el.points.map(([u, v]) => Math.hypot(u - x, v - y));
      desk.seek(pts.indexOf(Math.min(...pts)));
    });
  }
  function breakdown() {
    const pb = raceBest(state.activeCar),
      fast = sectorBests(state.activeCar),
      spread =
        Math.max(...desk.lapsFor(state.activeCar).map((l) => l.total)) -
        pb.total;
    return (
      head(
        desk.label(state.activeCar) + "　<span>Sector potential</span>",
        "Compared with best lap " + pb.n,
      ) +
      '<div class="sectors">' +
      tab(
        ["Sector", "Best lap", "Fastest split", "From", "Potential"],
        fast.map((t, j) => {
          let k = desk
              .lapsFor(state.activeCar)
              .findIndex((l) => l.sec[j] === t),
            z = pb.sec[j] - t;
          return row(
            [
              "S" + (j + 1),
              num(pb.sec[j]),
              num(t),
              "L" + desk.lapsFor(state.activeCar)[k].n,
              z > 0.0005 ? desk.tint(num(z), desk.A) : "—",
            ],
            z > 0.0005 ? ["inspect", j, k] : "",
          );
        }),
        "tight",
      ) +
      "</div>" +
      band([
        ["Best lap", num(pb.total), "s"],
        ["Ideal lap", num(ideal(state.activeCar)), "s"],
        ["Potential", num(pb.total - ideal(state.activeCar)), "s", desk.A],
        [
          desk.carAt(state.activeCar).consistency == null
            ? "Lap range"
            : "Consistency",
          desk.carAt(state.activeCar).consistency == null
            ? desk.lapsFor(state.activeCar).length > 1
              ? num(spread)
              : "—"
            : num(desk.carAt(state.activeCar).consistency, 1),
          desk.carAt(state.activeCar).consistency == null ? "s" : "%",
        ],
      ])
    );
  }
  function inspect(j, k) {
    state.selection = [
      { car: state.activeCar, lap: desk.fastestIndex(state.activeCar) },
      { car: state.activeCar, lap: k },
    ];
    desk.go(3);
    desk.part(j);
  }
  const raceBest = (i) => desk.lapsFor(i)[desk.fastestIndex(i)];

  function cameraPanels() {
    return split("1fr " + (state.data.cars.length > 3 ? "31%" : "23%"), "1fr", [
      block(head("Camera", "Fading trail　 /　 0.8 s") + canvas("cam")),
      block(
        head("Car focus") +
          split(
            state.data.cars.length > 3 ? "1fr 1fr" : "1fr",
            "repeat(" +
              Math.ceil(
                state.data.cars.length / (state.data.cars.length > 3 ? 2 : 1),
              ) +
              ",1fr)",
            state.data.cars.map((r, i) =>
              videoPanel("focus" + i, r.name, desk.cols[i]),
            ),
            "flex:1",
          ),
      ),
    ]);
  }

  return { allLaps, report, compare, inspect, raceBest, cameraPanels };
}
