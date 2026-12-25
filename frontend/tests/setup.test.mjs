import test from "node:test";
import assert from "node:assert/strict";
import { cropForCar, placeCar, placeSelection, selectionTarget } from "../src/analysis/selection.ts";
import { completedLimits, editorSource, fetchMetrics, tracksVersion, withoutLimits } from "../src/library/recording.ts";
import { openRecording } from "../src/library/openRecording.ts";
import { captureDraft, restoreDraft } from "../src/library/drafts.ts";

const green = { id: 1, name: "Green", bbox: [20, 20, 20, 10] };
const red = { id: 2, name: "Red", bbox: [96, 70, 18, 12] };
const video = { id: "practice", width: 128, height: 90, frames: 300 };
const cal = { points: [], finish: [], width: 0.5, height: 0.5 };
const snapshot = (data, version = "first") => ({ data, version });
const initial = {
  cars: [],
  active: 0,
  start: 0,
  end: 299,
  correcting: false,
  tiles: true,
  mode: "select",
  returnTo: "select",
  cal,
};

test("Lens uploads let the browser choose the multipart boundary", async (t) => {
  const source = editorSource({ id: "camera", name: "Oval", sessionId: "s", runId: "r" });
  const body = new FormData();
  body.append("file", new Blob(["clip"]), "lens.mp4");
  t.mock.method(globalThis, "fetch", async (url, init) => {
    assert.equal(url, "/api/videos/camera/lens");
    assert.equal(init.body, body);
    assert.equal(new Headers(init.headers).has("Content-Type"), false);
    assert.equal(init.headers["X-RC-Setup"], "first");
    return Response.json({}, { headers: { ...init.headers, "X-RC-Setup": "second" } });
  });
  const saved = await source.saveSetup(snapshot(cal), "/lens", { method: "POST", body });
  assert.equal(saved.version, "second");
});

test("Every editor read and write verifies the selected Session, Run and link", async (t) => {
  const source = editorSource({ id: "camera", name: "Oval", sessionId: "s", runId: "r" });
  const headers = { "X-RC-Session": "s", "X-RC-Run": "r", "X-RC-Source": "camera" };
  let reply = { ...headers, "X-RC-Tracks": "original", "X-RC-Setup": "first" };
  const paths = [];
  t.mock.method(globalThis, "fetch", async (url, init) => {
    assert.deepEqual(init.headers, {
      ...headers,
      ...((init.body || url.endsWith("/results")) && { "X-RC-Setup": "first" }),
      ...(init.body && { "Content-Type": "application/json" }),
    });
    if (url.endsWith("/timing")) assert.equal(init.body, "{}");
    paths.push(url);
    return Response.json({ id: "camera", source_start: 0, video: { id: "camera" } }, { headers: reply });
  });
  const { setup } = await source.metadata();
  await source.report(setup);
  await source.saveSetup(setup, "/timing", { method: "PUT", body: {} });
  assert.deepEqual(paths, ["/videos/camera", "/videos/camera/results", "/videos/camera/timing"].map((s) => "/api" + s));
  for (const field of Object.keys(headers)) {
    reply = { ...headers, [field]: "different" };
    await assert.rejects(source.report(snapshot(cal)), /does not match/);
    await assert.rejects(source.metadata(), /unavailable/);
  }
  reply = {};
  await assert.rejects(source.request("/calibration/inspect"), /unavailable/);
});

test("Projection previews accept only the displayed setup and discard late responses", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  let reply = "first";
  const paths = [];
  t.mock.method(globalThis, "fetch", async (url, { headers }) => {
    paths.push(url);
    assert.equal(headers["X-RC-Setup"], "first");
    return Response.json({ planeKey: "oval" }, { headers: { ...headers, "X-RC-Setup": reply } });
  });
  for (const path of ["/limits?detect=true", "/overhead"]) {
    reply = "first";
    assert.equal((await source.projection(snapshot(cal), path)).planeKey, "oval");
    assert.equal(paths.at(-1), "/api/videos/practice" + path);
    reply = "peer";
    await assert.rejects(source.projection(snapshot(cal), path), /Calibration changed/);
    const controller = new AbortController();
    const pending = source.projection(snapshot(cal), path, controller.signal);
    controller.abort();
    await assert.rejects(pending, { name: "AbortError" });
  }
});

test("Each edit uses its displayed report version after another read or a successful rename", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const report = { video, start_frame: 0, end_frame: 299, cars: [green] };
  const edits = [];
  let version = "original";
  t.mock.method(globalThis, "fetch", async (url, init) => {
    const headers = { ...init.headers, "X-RC-Tracks": version };
    if (init.method) {
      edits.push([init.method, url.split("/").at(-1), init.headers["X-RC-Tracks"], init.headers["X-RC-Setup"]]);
      return Response.json({ id: 1 }, { headers });
    }
    return Response.json(report, { headers });
  });
  const before = await source.report(snapshot(cal));
  assert.deepEqual(JSON.parse(JSON.stringify(before)), report);
  assert.equal((await source.refresh(before, snapshot(cal)))[tracksVersion], "original");
  const draft = captureDraft(video, before, snapshot(cal), { ...initial, cars: [red] });
  version = "other";
  const after = await source.report(snapshot(cal));
  assert.equal(await source.refresh(before, snapshot(cal)), "changed");
  assert.equal(restoreDraft(draft, video, after, snapshot(cal)), undefined);
  assert.deepEqual(restoreDraft(draft, video, before, snapshot(cal)).cars, [red]);
  await source.track(before, snapshot(cal), "/track", { keep_prefix: true });
  await source.track(after, snapshot(cal, "second"), "/recover", {});
  version = "renamed";
  const next = await source.rename(before, 1, "Blue");
  assert.equal(next, "renamed");
  await source.track({ ...before, [tracksVersion]: next }, snapshot(cal), "/track", {});
  await source.track(null, snapshot(cal, "new"), "/track", {});
  assert.deepEqual(edits, [
    ["POST", "track", "original", "first"], ["POST", "recover", "other", "second"],
    ["PATCH", "1", "original", undefined], ["POST", "track", "renamed", "first"], ["POST", "track", "none", "new"],
  ]);
});

test("A conflict during measurement requires reopening while a transient read remains retryable", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { video, [tracksVersion]: "before" };
  let headers = { "X-RC-Conflict": "tracks" };
  let status = 409;
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({ detail: "Localized server message" }, { status, headers }));
  assert.equal(await source.refresh(current, snapshot(cal)), "changed");
  status = 503;
  assert.equal(await source.refresh(current, snapshot(cal)), null);
  status = 409;
  headers = {};
  assert.equal(await source.refresh(current, snapshot(cal)), null);
});

test("Missing or invalid track versions cannot authorize edits or silently refresh a report", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { video, [tracksVersion]: "initial" };
  let writes = 0;
  let reply;
  t.mock.method(globalThis, "fetch", async (_, init) => {
    if (init.method) writes++;
    const headers = { ...init.headers };
    delete headers["X-RC-Tracks"];
    if (reply) headers["X-RC-Tracks"] = reply;
    return Response.json({ video }, { headers });
  });
  const invalid = /Reopen this Run/;
  for (const version of [undefined, "none"]) {
    reply = version;
    await assert.rejects(source.report(snapshot(cal)), invalid);
    assert.equal(await source.refresh(current, snapshot(cal)), null);
    const report = { video, [tracksVersion]: version };
    await assert.rejects(source.rename(report, 1, "Blue"), invalid);
    await assert.rejects(source.track(report, snapshot(cal), "/track", {}), invalid);
    await assert.rejects(source.track(null, snapshot(cal), "/recover", {}), invalid);
    const missing = { data: cal, version };
    await assert.rejects(source.track(null, missing, "/track", {}), /Calibration changed/);
    await assert.rejects(source.track(current, missing, "/recover", {}), /Calibration changed/);
  }
  assert.equal(writes, 0);
  await assert.rejects(source.rename(current, 1, "Blue"), invalid);
  assert.equal(writes, 1);
  const controller = new AbortController();
  reply = "initial";
  const pending = source.report(snapshot(cal), controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

test("Opening reads a matching setup and report pair with at most one restart", async (t) => {
  const source = { sessionId: "s", runId: "r", id: video.id };
  const read = () => openRecording({ source, sources: [source] }, new Map(), new AbortController().signal);
  const requests = [];
  let version = 0;
  let conflicts = 1;
  t.mock.method(globalThis, "fetch", async (url, { headers }) => {
    requests.push(url);
    version++;
    if (conflicts-- > 0)
      return Response.json({}, { status: 409, headers: { "X-RC-Conflict": "setup" } });
    return Response.json({
      video: { ...video, tracked: true, source_start: 0, calibration: { ...cal, width: version } },
      result: { video, cars: [], start_frame: version },
    }, { headers: { ...headers, "X-RC-Setup": String(version), "X-RC-Tracks": "tracks" } });
  });
  const endpoint = "/api/videos/" + video.id + "/editor";
  const opened = await read();
  assert.equal(opened.setup.version, "2");
  assert.equal(opened.video.calibration.width, 2);
  assert.equal(opened.result.start_frame, 2);
  assert.deepEqual(requests, [endpoint, endpoint]);
  requests.length = 0;
  conflicts = 2;
  await assert.rejects(read(), /Calibration changed/);
  assert.deepEqual(requests, [endpoint, endpoint]);
});

test("An opening restart respects cancellation and never retries unrelated errors", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  let reads = 0;
  let status = 503;
  let kind = "setup";
  const controller = new AbortController();
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url.endsWith("/editor"));
    reads++;
    if (status === 409 && kind === "setup") controller.abort();
    return Response.json({ detail: "Read failed" }, { status, headers: { "X-RC-Conflict": kind } });
  });
  await assert.rejects(source.open(controller.signal), /Read failed/);
  status = 409;
  kind = "tracks";
  await assert.rejects(source.open(controller.signal), /Read failed/);
  kind = "setup";
  await assert.rejects(source.open(controller.signal), { name: "AbortError" });
  assert.equal(reads, 3);
});

test("Remeasurement and job completion pin only their own accepted setup", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { video, [tracksVersion]: "old" };
  let reply = "new";
  const sent = [];
  t.mock.method(globalThis, "fetch", async (_, { headers }) => {
    sent.push(headers["X-RC-Setup"]);
    if (reply === "conflict") return Response.json({}, { status: 409, headers: { "X-RC-Conflict": "setup" } });
    const response = { ...headers, "X-RC-Tracks": "old" };
    if (reply) response["X-RC-Setup"] = reply;
    else delete response["X-RC-Setup"];
    return Response.json({ video }, { headers: response });
  });
  const latest = snapshot(cal, "new");
  assert.equal((await source.refresh(current, latest))[tracksVersion], "old");
  for (reply of ["wrong", "", "conflict"]) {
    assert.equal(await source.refresh(current, latest), "setup");
    assert.equal(await source.refresh({ video_id: video.id }, latest), "setup");
  }
  assert.deepEqual(sent, Array(7).fill("new"));
});

test("A scan and each pick require the displayed setup and owner before accepting a suggestion", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const setup = snapshot(cal);
  const { signal } = new AbortController();
  const requests = [];
  let response = {};
  t.mock.method(globalThis, "fetch", async (url, init) => {
    requests.push([url, init.method, init.headers["X-RC-Setup"]]);
    const headers = { ...init.headers, ...response };
    if (init.method === "HEAD") {
      assert.equal(init.cache, "no-store");
      return new Response(null, { headers, status: 204 });
    }
    return Response.json({ candidates: [green] }, { headers });
  });
  const scan = () => source.findCars(setup, new URLSearchParams("frame=10"), signal);
  const pick = () => source.checkSetup(setup, signal);
  assert.deepEqual(await scan(), [green]);
  await pick();
  assert.deepEqual(requests, [
    ["/api/videos/practice/find?frame=10", "POST", "first"],
    ["/api/videos/practice/setup", "HEAD", "first"],
  ]);
  for (const read of [scan, pick]) {
    response = { "X-RC-Setup": "another" };
    await assert.rejects(read(), /Calibration changed/);
    response = { "X-RC-Run": "another" };
    await assert.rejects(read(), /unavailable/);
  }
  setup.version = "";
  await assert.rejects(scan(), /Calibration changed/);
  await assert.rejects(pick(), /Calibration changed/);
  assert.equal(requests.length, 6);
});

test("A draft follows a renamed Run but cannot move with a reassigned link", async (t) => {
  const choice = { sessionId: "s", runId: "r", id: video.id, name: "Warmup" };
  const metadata = { ...video, source_start: 0, source_end: 299, calibration: cal, tracked: false };
  let version = "first";
  t.mock.method(globalThis, "fetch", async (_, init) =>
    Response.json({ video: metadata, result: null }, { headers: { ...init.headers, "X-RC-Setup": version, "X-RC-Tracks": "none" } }));
  const draft = captureDraft(metadata, null, snapshot(cal), { ...initial, cars: [green] });
  const drafts = new Map([[editorSource(choice).key, draft]]);
  const open = (changes) => openRecording(
    { source: { ...choice, ...changes }, sources: [choice] }, drafts, new AbortController().signal,
  );
  assert.deepEqual((await open({ name: "Practice" })).draft.cars, [green]);
  assert.equal((await open({ sessionId: "other" })).draft, undefined);
  assert.equal((await open({ runId: "other" })).draft, undefined);
  assert.equal((await open({ runId: "other" })).draftRejected, false);
  version = "updated";
  const reopened = await open({});
  assert.equal(reopened.draft, undefined);
  assert.equal(reopened.draftRejected, true);
});

test("A saved report belongs to the requested Session, Run and source", async (t) => {
  const owner = { sessionId: "s", runId: "r", linkId: "camera" };
  const report = { session_id: "s", run_id: "r", source: "camera", cars: [], vehicles: [], laps: [] };
  let payload = report;
  t.mock.method(globalThis, "fetch", async (path, init) => {
    assert.equal(path, "/api/activities/s/runs/r/metrics?source=camera");
    assert.equal(init.method ?? "GET", "GET");
    return Response.json(payload, { headers: { "X-RC-Setup": "setup", "X-RC-Tracks": "tracks" } });
  });
  assert.deepEqual(await fetchMetrics(owner), { data: report, revision: "tracks.setup" });
  for (const invalid of [
    { session_id: "other" }, { run_id: "other" }, { source: "other" }, { laps: null },
  ]) {
    payload = { ...report, ...invalid };
    await assert.rejects(fetchMetrics(owner), /does not match this Run source/);
  }
  const controller = new AbortController();
  const pending = fetchMetrics(owner, undefined, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

test("A click centres the box and keeps all four edges inside the frame", () => {
  const pick = (x, y, size = video) =>
    placeSelection({ video: size, cars: [], sameFrame: true, x, y }).cars[0].bbox;
  assert.deepEqual(pick(64, 45), [44, 31, 40, 28]);
  assert.deepEqual(pick(0, 0), [0, 0, 40, 28]);
  assert.deepEqual(pick(127, 89), [88, 62, 40, 28]);
  assert.deepEqual(pick(5, 4, { width: 12, height: 8 }), [0, 0, 12, 8]);
});

test("A redraw keeps the target size and identity while a suggestion adds a car", () => {
  const pick = { video, cars: [red], sameFrame: true, redraw: red, x: 35, y: 20 };
  assert.deepEqual(placeSelection(pick), { cars: [{ ...red, bbox: [26, 14, 18, 12] }], active: 2 });
  const box = green.bbox;
  assert.deepEqual(placeSelection({ ...pick, box }).cars, [{ ...red, bbox: box }]);
  assert.deepEqual(placeSelection({ ...pick, box, detected: true }), {
    cars: [{ ...green, name: "Car 01" }, red], active: 1,
  });
});

test("A correction keeps the first identity only on the original frame", () => {
  const pick = { video, cars: [], sameFrame: true, prior: red, x: 50, y: 40 };
  const bbox = [30, 26, 40, 28];
  assert.deepEqual(placeSelection(pick), { cars: [{ ...red, bbox, reportId: red.id }], active: 2 });
  assert.deepEqual(placeSelection({ ...pick, sameFrame: false, cars: [red], redraw: red }), {
    cars: [{ id: 1, name: "Car 01", bbox }], active: 1,
  });
});

test("Drawing more cars preserves existing detections, names and saved boxes", () => {
  const second = placeCar([green], red.bbox);
  assert.deepEqual(second.cars, [green, { ...red, name: "Car 02" }]);
  assert.equal(second.active, 2);
  const third = placeCar([green, red], [66, 22, 19, 11]);
  assert.deepEqual(third.cars.slice(0, 2), [green, red]);
  assert.equal(third.active, 3);
});

test("A slightly different box for the same car focuses it without a duplicate", () => {
  const cars = [green, red];
  const box = [93, 69, 28, 18];
  assert.equal(selectionTarget(cars, box), red);
  assert.equal(selectionTarget([green], red.bbox), undefined);
  assert.deepEqual(placeCar(cars, box), { cars, active: 2 });
  assert.equal(placeCar(cars, [110, 70, 18, 12]).cars.length, 3);
});

test("Only explicit redraw changes a box and it cannot replace another car", () => {
  const box = [80, 52, 17, 15];
  const next = placeCar([green, red], box, red.id);
  assert.deepEqual(next.cars, [green, { ...red, bbox: box }]);
  assert.equal(next.active, 2);
  assert.ok(placeCar([green, red], green.bbox, red.id).error);
  assert.ok(placeCar([green], box, red.id).error);
});

test("The sixth car can be redrawn and a removed slot can be reused", () => {
  let cars = [];
  for (let i = 0; i < 6; i++)
    cars = placeCar(cars, [20 * i, 15, 16, 8]).cars;
  const box = [10, 40, 16, 8];
  assert.ok(placeCar(cars, box).error);
  assert.equal(placeCar(cars, box, 6).cars.length, 6);
  assert.equal(placeCar(cars, cars[3].bbox).active, 4);
  const added = placeCar(cars.filter((c) => c.id !== 2), box);
  assert.deepEqual(added.cars.map((c) => c.id), [1, 2, 3, 4, 5, 6]);
  assert.equal(added.active, 2);
});

test("Resuming a correction keeps the first name without reusing it for subsequent cars", () => {
  const corrected = placeCar([], red.bbox, undefined, green);
  assert.deepEqual(corrected.cars, [{ ...green, bbox: red.bbox, reportId: green.id }]);
  assert.equal(placeCar(corrected.cars, green.bbox, undefined, green).active, 2);
});

test("Car thumbnails stay within the frame even at a corner", () => {
  for (const box of [
    [0, 0, 40, 12],
    [120, 72, 8, 18],
    [0, 0, 128, 90],
  ]) {
    const [x, y, w, h] = cropForCar(box, 128, 90).split(" ").map(Number);
    assert.ok(x >= 0 && x + w <= 128 && y >= 0 && y + h <= 90);
    assert.equal(w, 2 * h);
    assert.ok(x <= box[0] + box[2] / 2 && x + w >= box[0] + box[2] / 2);
    assert.ok(y <= box[1] + box[3] / 2 && y + h >= box[1] + box[3] / 2);
  }
});

test("An untouched setup and a completed analysis need no draft", () => {
  assert.equal(captureDraft(video, null, snapshot(cal), initial), undefined);
  const result = {
    start_frame: 60,
    end_frame: 90,
    cars: [{ ...green, samples: [{}] }],
  };
  const setup = { ...initial, start: 60, end: 90, cars: [{ ...green, reportId: green.id }], active: 1 };
  assert.equal(captureDraft(video, result, snapshot(cal), setup), undefined);
  const draft = captureDraft(video, result, snapshot(cal), { ...setup, end: 110 });
  assert.equal(restoreDraft(draft, video, result, snapshot(cal)).frame, 60);
  assert.equal(JSON.stringify(draft).includes("samples"), false);
  assert.equal(
    restoreDraft(draft, video, { ...result, cars: [red] }, snapshot(cal)),
    undefined,
  );
});

const clip = { ...video, source_start: 40, source_end: 190 };
const clipSetup = { ...initial, start: 40, end: 190 };

test("Opening a Run at its linked clip bounds leaves no draft", () => {
  assert.equal(captureDraft(clip, null, snapshot(cal), clipSetup), undefined);
});

test("An explicit whole recording range differs from the clip defaults", () => {
  const draft = captureDraft(clip, null, snapshot(cal), initial);
  assert.ok(draft);
  assert.deepEqual([draft.start, draft.end], [0, 299]);
});

test("Legacy results use the clip end and retain cleared or correcting selections", () => {
  const result = { start_frame: 65, cars: [green] };
  const setup = { ...clipSetup, start: 65, cars: [{ ...green, reportId: green.id }] };
  const capture = (changes) =>
    captureDraft(clip, result, snapshot(cal), { ...setup, ...changes });
  assert.deepEqual(capture({ cars: [] })?.cars, []);
  assert.equal(capture({ correcting: true })?.correcting, true);
  assert.equal(capture({}), undefined);
});

test("Changing either clip boundary invalidates an unfinished selection", () => {
  const draft = captureDraft(clip, null, snapshot(cal), { ...clipSetup, cars: [green] });
  assert.deepEqual(restoreDraft(draft, clip, null, snapshot(cal)).cars, [green]);
  for (const change of [{ source_start: 41 }, { source_end: 189 }]) {
    assert.equal(restoreDraft(draft, { ...clip, ...change }, null, snapshot(cal)), undefined);
  }
});

test("Changing a box or replacing its report link retains the draft", () => {
  const result = { start_frame: 0, end_frame: 299, cars: [green] };
  const capture = (car) =>
    captureDraft(video, result, snapshot(cal), { ...initial, cars: [car] });
  const renamed = { ...green, reportId: green.id, name: "Mint" };
  const moved = { ...green, reportId: green.id, bbox: [21, 20, 20, 10] };
  for (const car of [renamed, moved, green]) {
    assert.deepEqual(restoreDraft(capture(car), video, result, snapshot(cal)).cars, [car]);
  }
  const same = { bbox: [...green.bbox], name: green.name, id: green.id, reportId: green.id };
  assert.equal(capture(same), undefined);
});

test("Unfinished timing and car inputs belong to one recording and scale", () => {
  const pending = { ...cal, finish: [[50, 30]], finish_reference: 0 };
  const setup = {
    ...initial,
    mode: "finish",
    cal: pending,
    cars: [green, red],
    active: 2,
    start: 54,
  };
  const draft = captureDraft(video, null, snapshot(cal), setup);
  const restored = restoreDraft(draft, video, null, snapshot(cal));
  assert.equal(restored.frame, 0);
  assert.equal(restored.start, 54);
  assert.deepEqual(restored.cars, [green, red]);
  assert.equal(restored.active, 2);
  assert.deepEqual(restored.cal.finish, pending.finish);
  assert.equal(
    restoreDraft(draft, { ...video, id: "other" }, null, snapshot(cal)),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, video, null, snapshot({ ...cal, width: 3 })),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, { ...video, lens: { rms: 1 } }, null, snapshot(cal)),
    undefined,
  );
});

const mapped = {
  ...cal,
  points: [[0, 0], [90, 0], [90, 70], [0, 70]],
  reference: 0,
  use_grid: false,
  drive_mask: null,
  limits_checked: false,
};
const outline = { outer: [[0, 0], [80, 0], [80, 60]], holes: [] };
const checked = { ...mapped, limits_checked: true, drive_mask: outline };
const cleared = { ...checked, drive_mask: null };

test("Setup saves use the accepted snapshot even after another read or a delayed check", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const metadata = { ...video, source_start: 0, calibration: mapped };
  const writes = [];
  let version = "before";
  let finishCheck;
  t.mock.method(globalThis, "fetch", async (url, init) => {
    const headers = { ...init.headers, "X-RC-Setup": version };
    assert.equal(init.headers["X-RC-Tracks"], undefined);
    if (!init.method) return Response.json(metadata, { headers });
    writes.push([init.method, init.headers["X-RC-Setup"]]);
    if (url.endsWith("backfill-limits"))
      return new Promise(resolve => {
        finishCheck = () => resolve(Response.json(checked, { headers }));
      });
    return Response.json(init.method === "DELETE" ? null : cleared, { headers });
  });
  const before = await source.metadata();
  version = "outline";
  const pending = source.checkLimits(before.video, before.setup, new AbortController().signal);
  version = "manual";
  const saved = await source.saveSetup(before.setup, "/calibration", { method: "PUT" });
  finishCheck();
  assert.deepEqual(await pending, { data: checked, version: "outline" });
  assert.deepEqual(saved, { data: cleared, version: "manual" });
  version = "peer";
  assert.equal((await source.metadata()).setup.version, "peer");
  await source.saveSetup(saved, "/lens", { method: "DELETE" });
  assert.deepEqual(writes, [["POST", "before"], ["PUT", "before"], ["DELETE", "manual"]]);
});

test("Only a matching first outline can adopt the version from a skipped check", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { data: mapped, version: "before" };
  const original = { ...video, source_start: 0, calibration: mapped };
  let latest = { ...original, calibration: checked };
  t.mock.method(globalThis, "fetch", async (_, { method, headers }) => {
    if (method === "POST") {
      assert.equal(headers["X-RC-Setup"], current.version);
      const { "X-RC-Setup": ignored, ...owner } = headers;
      return Response.json(null, { headers: owner });
    }
    return Response.json(latest, { headers: { ...headers, "X-RC-Setup": "peer" } });
  });
  const check = () => source.checkLimits(original, current, new AbortController().signal);
  assert.deepEqual(await check(), { data: checked, version: "peer" });
  latest = { ...latest, calibration: { ...checked, finish: [[0, 0], [1, 1]] } };
  assert.equal(await check(), null);
  assert.equal(current.version, "before");
});

test("Missing setup versions cannot authorize writes or confirm a lens removal", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  let writes = 0;
  t.mock.method(globalThis, "fetch", async (_, { method, headers }) => {
    if (method) writes++;
    delete headers["X-RC-Setup"];
    return Response.json(method ? null : { ...video, source_start: 0 }, { headers });
  });
  const invalid = /Calibration changed/;
  await assert.rejects(source.metadata(), invalid);
  const remove = (version) => source.saveSetup({ data: cal, version }, "/lens", { method: "DELETE" });
  await assert.rejects(remove(undefined), invalid);
  await assert.rejects(remove("none"), invalid);
  assert.equal(writes, 0);
  await assert.rejects(remove("first"), invalid);
  assert.equal(writes, 1);
});

test("A lens change drops saved and draft limits without changing marks", () => {
  const draft = { ...checked, points: checked.points.slice(0, 2), finish: [[1, 9]] };
  assert.deepEqual(withoutLimits(draft), { ...draft, drive_mask: null, limits_checked: false });
  assert.deepEqual(withoutLimits(cleared), mapped);
  assert.equal(withoutLimits(cal), cal);
  assert.equal(draft.drive_mask, outline);
});

test("A skipped check can recover only the first outline on identical inputs", () => {
  const fresh = { ...video, calibration: checked };
  assert.equal(completedLimits(video, mapped, fresh), checked);
  assert.equal(completedLimits(video, mapped, { ...fresh, calibration: cleared }), cleared);
  assert.equal(completedLimits(video, cleared, fresh), null);
  assert.equal(completedLimits(video, checked, fresh), null);
  for (const change of [
    { id: "other" }, { lens: { rms: 1 } }, { frames: 290 }, { fps: 60 },
    { source_start: 1 }, { source_end: 50 }, { calibration: null },
    { calibration: mapped }, { calibration: { ...checked, width: 10 } },
    { calibration: { ...checked, finish: [[0, 0], [1, 1]] } },
  ]) assert.equal(completedLimits(video, mapped, { ...fresh, ...change }), null);
  assert.equal(completedLimits(video, { ...mapped, use_grid: true }, {
    ...fresh, grid: [4, 6], calibration: { ...checked, use_grid: true },
  }), null);
});

test("Republishing identical setup cannot rebase a draft, except for a first matching outline", () => {
  const draft = captureDraft(video, null, snapshot(mapped, "before"), { ...initial, cal: mapped, cars: [red] });
  assert.equal(restoreDraft(draft, video, null, snapshot(mapped, "peer")), undefined);
  const restored = restoreDraft(draft, video, null, snapshot(checked, "automatic"));
  assert.deepEqual(restored.cal, checked);
  assert.equal(restored.basis.version, "automatic");
  assert.equal(restoreDraft(restored, video, null, snapshot(checked, "peer")), undefined);
});

test("A completed limits check keeps car selections and pending finish marks", () => {
  const carsOnly = captureDraft(video, null, snapshot(mapped), {
    ...initial, cars: [green], cal: mapped,
  });
  assert.deepEqual(restoreDraft(carsOnly, video, null, snapshot(checked)).cal, checked);
  const pending = { ...mapped, finish: [[10, 20]], finish_reference: 12 };
  const draft = captureDraft(video, null, snapshot(mapped), {
    ...initial, cars: [green], cal: pending, mode: "finish",
  });
  for (const saved of [checked, cleared]) {
    const restored = restoreDraft(draft, video, null, snapshot(saved));
    assert.deepEqual(restored.cars, [green]);
    assert.equal(restored.frame, 12);
    assert.deepEqual(restored.cal, { ...saved, finish: pending.finish, finish_reference: 12 });
  }
  assert.deepEqual(draft.cal, pending);
});

test("New automatic limits stay off a changed projection, drawn outline or explicit clear", () => {
  const drawn = { ...mapped, drive_mask: { ...outline, outer: [...outline.outer, [0, 30]] } };
  for (const pending of [
    { ...mapped, width: 4 },
    { ...mapped, reference: 50 },
    { ...mapped, use_grid: true },
    { ...mapped, tile_points: [[0, 0, 0, 0]] },
    { ...mapped, points: mapped.points.slice(0, 3) },
    drawn,
    cleared,
  ]) {
    const draft = captureDraft(video, null, snapshot(mapped), { ...initial, cal: pending });
    assert.deepEqual(restoreDraft(draft, video, null, snapshot(checked)).cal, pending);
  }
});

test("Only the first limits check can change a draft's saved calibration", () => {
  const capture = (saved) => captureDraft(video, null, snapshot(saved), {
    ...initial, cal: saved, cars: [green],
  });
  const draft = capture(mapped);
  for (const saved of [
    { ...checked, width: 4 },
    { ...checked, finish: [[0, 0], [6, 8]] },
    { ...checked, finish_reference: 40 },
    { ...checked, limits_checked: false },
  ]) assert.equal(restoreDraft(draft, video, null, snapshot(saved)), undefined);
  assert.equal(restoreDraft(draft, { ...video, lens: { rms: 1 } }, null, snapshot(checked)), undefined);
  assert.equal(restoreDraft(capture(cleared), video, null, snapshot(checked)), undefined);
  assert.equal(restoreDraft(capture(checked), video, null, snapshot(cleared)), undefined);
  const drawn = { ...checked, limits_checked: false };
  assert.equal(restoreDraft(capture(drawn), video, null, snapshot(checked)), undefined);
});
