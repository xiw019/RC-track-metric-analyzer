import test from "node:test";
import assert from "node:assert/strict";
import { editorSource, fetchSavedSummary, tracksVersion } from "../src/library/recording.ts";

const source = editorSource({ sessionId: "s", runId: "r", id: "link" });
const owner = { "X-RC-Session": "s", "X-RC-Run": "r", "X-RC-Source": "link" };

test("Offline review pins the selected tracks and setup and refuses a missing or changed echo", async (t) => {
  const choice = { sessionId: "s", runId: "r", linkId: "link" };
  const result = { link_id: "link", cars: [], assigned: {} };
  const pins = { "X-RC-Tracks": "foo", "X-RC-Setup": "bar" };
  let headers = pins;
  t.mock.method(globalThis, "fetch", async (_, init) => {
    assert.deepEqual(init.headers, pins);
    return Response.json({ session_id: "s", run_id: "r", ...result }, { headers });
  });
  const read = () => fetchSavedSummary(choice, undefined, "foo.bar");
  assert.equal((await read()).tracks, "foo");
  for (headers of [{ ...pins, "X-RC-Tracks": "Foo" }, { ...pins, "X-RC-Setup": "baR" }, {}])
    await assert.rejects(read(), /changed/);
  for (const revision of ["", "foo.", ".bar", "foo.bar.baz"])
    await assert.rejects(fetchSavedSummary(choice, undefined, revision), /does not match/);
});

test("Downloads use the displayed report after a newer read and after a rename", async (t) => {
  let version = "first";
  const sent = [];
  t.mock.method(globalThis, "fetch", async (url, init) => {
    if (url.endsWith("/results"))
      return Response.json({ video: { id: "link" } }, { headers: { ...init.headers, "X-RC-Tracks": version } });
    sent.push([url, init.headers]);
    return new Response("file", { headers: init.headers });
  });
  const displayed = await source.report({ version: "a" });
  version = "second";
  await source.report({ version: "b" });
  const csv = await source.download(displayed, "csv");
  assert.equal(await csv.text(), "file");
  await source.download({ ...displayed, [tracksVersion]: "renamed" }, "json");
  assert.deepEqual(sent, [
    ["/api/videos/link/export/csv", { ...owner, "X-RC-Setup": "a", "X-RC-Tracks": "first" }],
    ["/api/videos/link/export/json", { ...owner, "X-RC-Setup": "a", "X-RC-Tracks": "renamed" }],
  ]);
});

test("Downloads reject changed response versions and mismatched Run identity", async (t) => {
  let change = {};
  t.mock.method(globalThis, "fetch", async (_, init) =>
    Response.json({ video: { id: "link" } }, { headers: { ...init.headers, "X-RC-Tracks": "first", ...change } }));
  const displayed = await source.report({ version: "a" });
  for (const field of ["X-RC-Setup", "X-RC-Tracks", ...Object.keys(owner)]) {
    change = { [field]: "other" };
    await assert.rejects(source.download(displayed, "csv"), /changed|unavailable/);
  }
});
