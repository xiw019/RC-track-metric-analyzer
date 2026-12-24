import test from "node:test";
import assert from "node:assert/strict";
import { trackPending, unfinishedJob } from "../src/analysis/trackingJob.ts";
import { openRecording, updateReport } from "../src/library/openRecording.ts";

const first = { id: "front", runId: "one", sessionId: "s", name: "Warmup" };
const second = { ...first, id: "side" };
const sources = [first, second];

test("Only the open editor owns the current report, even after reopening the same link", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, { headers }) => {
    const id = headers["X-RC-Source"];
    assert.equal(url, "/api/videos/" + id + "/editor");
    const data = {
      video: { id, tracked: true, source_start: 0 },
      result: { video: { id }, cars: [{ samples: [1, 2] }] },
    };
    return Response.json(data, {
      headers: { ...headers, "X-RC-Setup": "map", "X-RC-Tracks": "first" },
    });
  });
  const open = (source) => openRecording({ source, sources }, new Map(), new AbortController().signal);
  const editor = await open(first);
  const next = { video: { id: first.id }, cars: [{ samples: [3, 4] }] };
  const updated = updateReport(editor, editor.source, ({ setup, revision }) => ({
    setup, revision: revision + 1, result: next, stale: null,
  }));
  assert.equal(updated.result, next);
  assert.equal(updated.revision, 1);
  assert.equal(updated.sources, sources);
  assert.equal(updated.setup, editor.setup);
  assert.equal(updated.source, editor.source);
  assert.equal(updateReport(updated, editor.source, (prior) => prior), updated);

  for (const other of [undefined, await open(second), await open(first)]) {
    assert.equal(updateReport(other, editor.source, () => assert.fail("old report delivered")), other);
  }
});

test("A restart reads only the last pending job for this source and never replays it", async (t) => {
  const local = new Map();
  const prior = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
    getItem: (key) => local.get(key), setItem: (key, value) => local.set(key, value),
    removeItem: (key) => local.delete(key),
  }});
  t.after(() => {
    if (prior) Object.defineProperty(globalThis, "localStorage", prior);
    else delete globalThis.localStorage;
  });
  const signal = new AbortController().signal;
  const receipt = { id: "job-2", video_id: "camera", status: "error", interrupted: true };
  let reads = 0;
  const source = { id: "camera", key: "run-a/camera", request: async (path, options) => {
    assert.equal(path, "/last-job");
    assert.equal(options.method, undefined);
    reads++;
    return receipt;
  }};
  trackPending(source.key, "job-1");
  trackPending(source.key, receipt.id);
  trackPending(source.key, "job-1", true);
  assert.equal(await unfinishedJob({ ...source, key: "run-b/camera" }, signal), undefined);
  assert.equal(await unfinishedJob(source, signal), receipt);
  trackPending(source.key, receipt.id, true);
  assert.equal(await unfinishedJob(source, signal), undefined);
  assert.equal(reads, 1);
});

test("Camera takeover during a slow read leaves drafts and the current page untouched", async (t) => {
  const controller = new AbortController();
  const drafts = new Map([["other", { start: 7 }]]);
  t.mock.method(globalThis, "fetch", async (_, { headers }) => {
    controller.abort();
    return Response.json({ video: { id: first.id, tracked: false, source_start: 0 }, result: null }, {
      headers: { ...headers, "X-RC-Setup": "map" },
    });
  });
  await assert.rejects(openRecording({ source: first, sources }, drafts, controller.signal),
    { name: "AbortError" });
  assert.deepEqual([...drafts], [["other", { start: 7 }]]);
});
