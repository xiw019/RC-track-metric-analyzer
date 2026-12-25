import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import "./tsx.mjs";

const { default: TrackMetrics } = await import("../src/analysis/TrackMetrics.tsx");
const { vehicleRows } = await import("../src/analysis/metrics.ts");
const { fetchLap, liveLapPath } = await import("../src/library/recording.ts");

const columns = {
  Cars: ["Car", "Laps", "Last lap", "Best lap", "Average lap", "Consistency", "Ideal lap", "Peak speed",
    "Average speed", "Distance tracked", "Peak G", "Observed"],
  "Lap times": ["Select", "Car", "Lap", "Time", "S1", "S2", "S3", "Gap", "Missed frames"],
  Now: ["Car", "Current lap", "Elapsed", "Speed", "Acceleration", "Long G", "Lat G", "Combined G"],
};
const missing = { laps: 0, last: null, best: null, average: null, consistency: null, ideal: null, peak_speed: null,
  average_speed: null, distance: null, peak_g: null, observed: null };

// One response per kind of source, with the fields that this source can measure.
function response(source, open, values, lapValues) {
  const car = { ...missing, laps: 2, last: 9, best: 8, average: 8.5, ...values,
    id: "white", label: "White", vehicle_id: "w", vehicle: 1, review: false, on_track: open || null };
  const other = { ...missing, id: "new", label: null, vehicle_id: "n", vehicle: 2, review: false, on_track: open || null };
  const lap = (number, duration, start) => ({ id: "white/" + number, car: "white", number, duration, start,
    estimated: number === 2, missed: null, sectors: null, ...lapValues });
  return { session_id: "s", run_id: "r", source, open, finish: { placed: true, default: false }, lap_length: null,
    cars: [car, other], vehicles: [car, other].map((row) => ({ ...row, cars: [row.id] })),
    laps: [lap(1, 8, 1), lap(2, 9, 9)] };
}
const recorded = response("camera", false, { consistency: 91.2, ideal: 7.75, peak_speed: 32.18688, average_speed: 16.09344,
  distance: 123.4, peak_g: 1.234, observed: 0.985 }, { sectors: [2.5, 2.25, 3.25], missed: 4 });
const openLive = response("live", true);
const finishedLive = response("live", false);
const reading = { car: "white", lap: 3, elapsed: 1.25, speed: null, accel: null, g_long: null, g_lat: null, g_total: null };
const moving = { ...reading, speed: 16.09344, accel: -2.5, g_long: -0.25, g_lat: 0.5, g_total: 0.56 };

function html(metrics, props) {
  return renderToStaticMarkup(createElement(TrackMetrics, {
    metrics, rows: vehicleRows(metrics), unit: "km/h", selected: new Map(), openLap() {}, ...props,
  }));
}
const text = (markup) => markup.replace(/<[^>]+>/g, "").trim();
function table(markup, title) {
  const body = markup.split(`<section aria-label="${title}">`)[1].split("</section>")[0];
  const cells = (row, tag) => [...row.matchAll(new RegExp(`<${tag}[^>]*>(.*?)</${tag}>`, "g"))].map((m) => m[1]);
  return {
    head: cells(body.split("</thead>")[0], "th").map((cell) => text(cell.replace(/<small>.*<\/small>/, ""))),
    rows: body.split("<tbody>")[1].split("</tr>").slice(0, -1).map((row) => cells(row, "td").map(text)),
  };
}

test("A recorded, an open Live and a finished Live Run show the same columns", () => {
  for (const [metrics, now] of [[recorded, [moving]], [openLive, [reading]], [finishedLive, undefined]]) {
    const page = html(metrics, { now });
    for (const [title, names] of Object.entries(columns)) {
      const { head, rows } = table(page, title);
      assert.deepEqual(head, names, title);
      assert.ok(rows.length === 2 && rows.every((row) => row.length === names.length), title);
    }
  }
});

test("Every value is the value of the server in the chosen unit", () => {
  const page = html(recorded, { now: [moving] });
  assert.deepEqual(table(page, "Cars").rows[0],
    ["White", "2", "9.000", "8.000", "8.500", "91.2", "7.750", "32.2", "16.1", "123.4", "1.23", "98.5"]);
  assert.deepEqual(table(page, "Lap times").rows, [
    ["", "White", "1", "8.000", "2.500", "2.250", "3.250", "Best", "4"],
    ["", "White", "2", "≈ 9.000", "2.500", "2.250", "3.250", "+1.000", "4"],
  ]);
  assert.match(page, /role="img" aria-label="Estimated crossing"/);
  assert.deepEqual(table(page, "Now").rows[0], ["White", "3", "1.250", "16.1", "-2.50", "-0.25", "0.50", "0.56"]);
  const mph = html(recorded, { now: [moving], unit: "mph" });
  assert.deepEqual(table(mph, "Cars").rows[0].slice(7, 9), ["20.0", "10.0"]);
  assert.equal(table(mph, "Now").rows[0][3], "10.0");
});

test("A null value shows a dash and never removes its column", () => {
  const page = html(finishedLive);
  assert.deepEqual(table(page, "Cars").rows, [
    ["White", "2", "9.000", "8.000", "8.500", "—", "—", "—", "—", "—", "—", "—"],
    ["Car 2", "0", ...Array(10).fill("—")],
  ]);
  assert.deepEqual(table(page, "Lap times").rows[0], ["", "White", "1", "8.000", "—", "—", "—", "Best", "—"]);
  for (const row of table(page, "Now").rows) assert.deepEqual(row.slice(1), Array(7).fill("—"));
  assert.doesNotMatch(page, /NaN|undefined|null/);
});

test("The gap follows the reference lap of the driver, else the fastest lap", () => {
  const gaps = (props) => table(html(recorded, props), "Lap times").rows.map((row) => row[7]);
  assert.deepEqual(gaps(), ["Best", "+1.000"]);
  assert.deepEqual(gaps({ reference: "white/2" }), ["−1.000", "Reference"]);
});

test("The panel names an automatic line and offers the editor only where one exists", () => {
  const chosen = { ...recorded, finish: { placed: true, default: true } };
  const note = /Finish line chosen automatically at the entry of the longest straight\./;
  assert.match(html(chosen, { placeLine() {} }), note);
  assert.match(html(chosen, { placeLine() {} }), /Place the line/);
  assert.doesNotMatch(html(chosen), /Place the line/);
  assert.doesNotMatch(html(recorded, { placeLine() {} }), /chosen automatically|Place the line/);
  assert.match(html({ ...recorded, finish: { placed: false, default: false } }), /No finish line is set/);
});

test("A Run that is still timed says that Studio will choose its line", () => {
  const waiting = { ...finishedLive, open: true, finish: { placed: false, default: false } };
  assert.match(html(waiting), /Studio chooses a finish line once a car completes a circuit\./);
  assert.doesNotMatch(html(waiting), /No finish line is set/);
  assert.match(html({ ...waiting, open: false }), /No finish line is set/);
});

test("Tracks and Stints of one vehicle share a row, and each lap keeps its own address", () => {
  const cars = ["camera/a/5", "camera/a/9"].map((id) => ({ ...missing, id, label: "Copper", vehicle_id: "copper", vehicle: 3,
    review: true, on_track: false }));
  const lap = (car, start) => ({ id: car + "/1", car, number: 1, duration: 3, start, estimated: false, missed: 0, sectors: null });
  const joined = { ...recorded, cars, vehicles: [{ ...missing, laps: 2, average: 3, vehicle_id: "copper", cars: cars.map((c) => c.id) }],
    laps: [lap("camera/a/5", 10), lap("camera/a/9", 1)] };
  const [row] = vehicleRows(joined);
  assert.equal(row.average, 3);
  assert.deepEqual(row.runLaps.map((item) => [item.ordinal, item.id]), [[1, "camera/a/9/1"], [2, "camera/a/5/1"]]);
  assert.deepEqual(row.flags, []);
  assert.deepEqual(vehicleRows({ ...joined, source: "live", open: true })[0].flags, ["Off track", "Check identity"]);
  assert.deepEqual(vehicleRows({ ...joined, source: "live" })[0].flags, ["Check identity"]);
  assert.equal(liveLapPath({ sessionId: "s", runId: "r", linkId: "live" }, { id: "stint/2" }), "/practice/s/runs/r/laps/stint/2");
});

test("A recorded trace is read by its original track and lap from the pinned generation", async (t) => {
  const pins = { "X-RC-Tracks": "tracks", "X-RC-Setup": "setup" };
  const trace = { points: [[0, 1, 2, 3, true]], view: "camera", width: 160, height: 90 };
  t.mock.method(globalThis, "fetch", async (path, { headers }) => {
    assert.equal(path, "/api/activities/s/runs/r/sources/camera/laps/9/4");
    assert.deepEqual(headers, pins);
    return Response.json(trace, { headers: pins });
  });
  const lap = { id: "camera/a/9/4", car: "camera/a/9", number: 4, ordinal: 7 };
  const { signal } = new AbortController();
  assert.deepEqual(await fetchLap({ sessionId: "s", runId: "r", linkId: "camera" }, lap, "tracks.setup", signal), trace);
});

test("A span without a lap time shows as incomplete and never as the best lap", () => {
  const metrics = structuredClone(recorded);
  metrics.laps[0].duration = null;
  const [row] = vehicleRows(metrics);
  assert.deepEqual([row.runLaps.map((lap) => lap.ordinal), row.incomplete.map((lap) => lap.ordinal)], [[2], [1]]);
  const { rows } = table(html(metrics, { toggleLap() {} }), "Lap times");
  assert.deepEqual(rows[0], ["", "White", "1", "Incomplete", "—", "—", "—", "—", "4"]);
  assert.equal(rows[1][7], "Best");
});
