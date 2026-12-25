import { createRef, useMemo, useState, type RefObject } from "react";
import { cameraName, clipRange, type ReplaySource } from "../../activity/model";
import { editorSource, liveLapPath, type ReportOwner } from "../../library/recording";
import { LapPlayer, SavedLap, Unavailable, type LapPosition } from "../../live/LapVideo";
import { useResource } from "../../useResource";
import type { RunLap } from "../metrics";
import "./runReplay.css";

type Props = { owner: ReportOwner; lap: RunLap; sources: ReplaySource[] };

// A source offset converts its media time to Run time. Never assume that
// independently imported cameras started together.
function shift({ linkId }: ReportOwner, origin: ReplaySource | undefined, camera: ReplaySource) {
  if (linkId === "live") return;
  if (linkId === camera.id || origin?.asset_id === camera.asset_id) return 0;
  if (origin?.offset_s != null && camera.offset_s != null) return origin.offset_s - camera.offset_s;
}

function Camera({ owner, camera, lap, delta, position }: {
  owner: ReportOwner;
  camera: ReplaySource;
  lap: RunLap;
  delta?: number;
  position: RefObject<LapPosition | null>;
}) {
  const { sessionId, runId } = owner;
  const { id, name } = camera;
  const { data, error, retry } = useResource((signal) =>
    editorSource({ sessionId, runId, id, name }).metadata(signal));
  if (error) return <Unavailable retry={retry} />;
  if (!data) return <p role="status">Loading camera view…</p>;

  const { video } = data;
  const { fps } = video;
  const { first, last } = clipRange(video);
  const left = Math.max(first, camera.start_frame ?? 0) / fps;
  const right = (Math.min(last, camera.end_frame ?? last) + 1) / fps;
  const aligned = delta != null;
  const from = aligned ? lap.start + delta : left;
  const until = aligned ? lap.start + lap.duration + delta : right;
  const start = Math.max(from, left), end = Math.min(until, right);
  if (start >= end) return <p role="status">This lap is outside the linked range.</p>;
  return <>
    <p role="status">{aligned ? "Synchronized to this lap" : "Independent preview. This camera is not synchronized."}</p>
    <LapPlayer key={aligned ? lap.id : id} path={`/videos/${id}`} fps={fps} retry={retry}
      independent={!aligned} position={aligned ? position : undefined}
      data={{ complete: start === from && end === until, parts: [{ source: "preview", start, end, offset: start - from }] }} />
  </>;
}

export default function RunReplay({ owner, lap, sources }: Props) {
  const [selected, select] = useState("");
  const position = useMemo(() => createRef<LapPosition>(), [lap.id]);
  const live = owner.linkId === "live";
  if (!live && !sources.length) return null;
  const camera = sources.find((item) => item.id === selected);
  const origin = sources.find((item) => item.id === owner.linkId);
  return (
    <section className="runReplay lapVideo">
      <label>
        <span>Replay camera</span>
        <select value={selected} onChange={(e) => select(e.target.value)}>
          <option value="">No video</option>
          {live && <option value="live">Live recording</option>}
          {sources.map((item, index) => (
            <option key={item.id} value={item.id} translate="no">{cameraName(item, index)}</option>
          ))}
        </select>
      </label>
      {selected === "live" && live && <SavedLap path={liveLapPath(owner, lap) + "/video"} />}
      {camera && <Camera key={camera.id} owner={owner} camera={camera} lap={lap}
        delta={shift(owner, origin, camera)} position={position} />}
    </section>
  );
}
