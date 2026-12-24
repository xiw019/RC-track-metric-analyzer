import test from "node:test";
import assert from "node:assert/strict";
import { openRecording, updateReport } from "../src/library/openRecording.ts";

const first = { id: "front", runId: "one", sessionId: "s", name: "Warmup" };
const second = { ...first, id: "side" };
const sources = [first, second];

test("Only the open editor owns the current report, even after reopening the same link", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, { headers }) => {
    const id = headers["X-RC-Source"];
    const data = url.endsWith("/results")
      ? { video: { id }, cars: [{ samples: [1, 2] }] }
      : { id, tracked: true, source_start: 0 };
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

test("Camera takeover during a slow read leaves drafts and the current page untouched", async (t) => {
  const controller = new AbortController();
  const drafts = new Map([["other", { start: 7 }]]);
  t.mock.method(globalThis, "fetch", async (_, { headers }) => {
    controller.abort();
    return Response.json({ id: first.id, tracked: false, source_start: 0 }, {
      headers: { ...headers, "X-RC-Setup": "map" },
    });
  });
  await assert.rejects(openRecording({ source: first, sources }, drafts, controller.signal),
    { name: "AbortError" });
  assert.deepEqual([...drafts], [["other", { start: 7 }]]);
});
