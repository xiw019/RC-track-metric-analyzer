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
  const lapLabel = (lap) => "L" + lap.n + (lap.est ? " ≈" : lap.miss ? " *" : "");
  function standings({ order, ideal, minimum }) {
    return tab(
      ["Car", "Laps", "Best lap", "Gap", "Ideal", "Max " + state.unit],
      order.map((i, n) => {
        let t = desk.carAt(i).stats;
        return row(
          [
            desk.label(i),
            desk.lapsFor(i).length,
            desk.tint(num(t.best_lap_time), n ? desk.W : desk.G),
            n ? sg(t.best_lap_time - minimum) : "—",
            num(ideal[i]),
            num(desk.speed(t.top_speed), 1),
          ],
          ["selectCar", i],
          state.activeCar === i,
          desk.cols[i],
        );
      }),
    );
  }
  const slotFor = (car, lap) => state.selection.findIndex((item) => same(item, { car, lap }));
  function check(car, lap, index = slotFor(car, lap)) {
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
  function timing({ rows, minimum, splits }) {
    if (state.sorted) rows.sort((x, y) => x.l.total - y.l.total);
    return tab(
      ["", "Car", "Lap", "Time", "S1", "S2", "S3", "Gap"],
      rows.map(({ i, j, l }) =>
        row(
          [
            check(i, j),
            desk.label(i),
            lapLabel(l),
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
  function carMetrics(i, { order, ideal }) {
    const car = desk.carAt(i);
    const top = desk.raceBest(i).total;
    const length = state.data.length;
    return {
      laps: [
        ["Timed laps", car.laps.length],
        ["Best lap", num(top), "s", i === order[0] ? desk.A : desk.W],
        ["Average lap", num(car.average), "s"],
        ["Ideal lap", num(ideal[i]), "s", desk.G],
        ["Consistency", num(car.consistency, 1), "%"],
      ],
      speed: [
        ["Peak speed", num(desk.speed(car.peak), 1), state.unit],
        [
          "Average speed",
          num(desk.speed(car.stats.average_speed), 1),
          state.unit,
        ],
        [
          "Best lap speed",
          num(desk.speed((length / top) * 3.6), 1),
          state.unit,
        ],
        [
          "Distance tracked",
          num(car.stats.measured_distance, 1),
          "m",
        ],
        ["Peak G", num(car.maxG, 2), "g"],
      ],
      length,
    };
  }
  // One table for every case: the fastest car alone, or every car when
  // expanded. Collapsing changes only the number of rows.
  function summary(stats) {
    const fastest = stats.order[0];
    const multi = state.data.cars.length > 1;
    const open = multi && state.summaryOpen;
    const rows = (open ? stats.order : [fastest]).map((i) => [i, carMetrics(i, stats)]);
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
    // Derive rankings and sector minima once for all tables in this report.
    const { cars } = state.data;
    const splits = cars.map(({ laps }) =>
      [0, 1, 2].map((k) => Math.min(...laps.map((l) => l.sec[k]))),
    );
    const stats = {
      rows: desk.lapRows(),
      splits,
      ideal: splits.map((times) => times.reduce((sum, t) => sum + t, 0)),
      order: cars.map((_, i) => i).sort((i, j) =>
        cars[i].stats.best_lap_time - cars[j].stats.best_lap_time,
      ),
      minimum: Math.min(...cars.map((_, i) => desk.raceBest(i).total)),
    };
    const metrics = summary(stats);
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
        add(timing(stats), "block") +
        add("Personal best sector　 ·　 * Gaps　 ·　 ≈ Estimated"),
    );
    const rankings = block(
      head("Classification", "Ranked by best lap") + add(standings(stats), "block"),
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
            add(lapTimes + block(breakdown(stats)), "column"),
          "overviewTables",
        ),
    );
    desk.player();
  }
  function videoPanel(id, name, color) {
    return (
      '<figure><canvas id="' +
      id +
      '"></canvas><span class="tag" style="color:' +
      color +
      '">' +
      name +
      '</span><span class="readout" id="r' +
      id +
      '"></span></figure>'
    );
  }
  function laplist(rows) {
    return rows.map(({ i, j, l }) => {
      const slot = slotFor(i, j);
      const color = slot < 0 ? desk.cols[i] : desk.co(slot);
      const label = (slot < 0 ? "" : chip(color)) + desk.carAt(i).name + " " + lapLabel(l);
      const pick = btn(
        "<span>" + label + "</span><strong>" + num(l.total) + "</strong>",
        ["focusLap", i, j],
        "pick",
      );
      const selected = slot === 0 ? "sel" : "";
      return '<div class="rowpick ' + selected + '" style="--c:' + color + '">' +
        check(i, j, slot) + pick + "</div>";
    }).join("");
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
    const laps = desk.lapRows();
    const left = add(
      block(
        head("Select lap", state.selection.length + " / " + laps.length) +
          add(laplist(laps), "block"),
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
  function breakdown({ splits, ideal }) {
    const i = state.activeCar;
    const pb = desk.raceBest(i);
    const { laps, consistency } = desk.carAt(i);
    const spread = consistency == null && laps.length > 1
      ? num(Math.max(...laps.map((l) => l.total)) - pb.total)
      : "—";
    return (
      head(
        desk.label(state.activeCar) + "　<span>Sector potential</span>",
        "Compared with best lap " + pb.n,
      ) +
      '<div class="sectors">' +
      tab(
        ["Sector", "Best lap", "Fastest split", "From", "Potential"],
        splits[i].map((t, j) => {
          const k = laps.findIndex((l) => l.sec[j] === t),
            z = pb.sec[j] - t;
          return row(
            [
              "S" + (j + 1),
              num(pb.sec[j]),
              num(t),
              "L" + laps[k].n,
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
        ["Ideal lap", num(ideal[i]), "s"],
        ["Potential", num(pb.total - ideal[i]), "s", desk.A],
        consistency == null
          ? ["Lap range", spread, "s"]
          : ["Consistency", num(consistency, 1), "%"],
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

  function cameraPanels() {
    const { cars } = state.data;
    const wide = cars.length > 3;
    const rows = Math.ceil(cars.length / (wide ? 2 : 1));
    return split(wide ? "1fr 31%" : "1fr 23%", "1fr", [
      block(head("Camera", "Fading trail　 /　 0.8 s") + canvas("cam")),
      block(
        head("Car focus") +
          split(
            wide ? "1fr 1fr" : "1fr",
            "repeat(" + rows + ",1fr)",
            cars.map((r, i) =>
              videoPanel("focus" + i, r.name, desk.cols[i]),
            ),
            "flex:1",
          ),
      ),
    ]);
  }

  return { report, compare, inspect, cameraPanels };
}
