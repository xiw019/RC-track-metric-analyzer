import { createRef, useEffect, useMemo, useState, type RefObject } from "react";
import { clipRange, recordingName, type Source } from "../../activity/model";
import { editorSource } from "../../library/recording";
import { LapPlayer, SavedLap, Unavailable, type LapPosition } from "../../live/LapVideo";
import type { Video } from "../../types";
import type { Lap, RunSource } from "./runData";
import "./runReplay.css";

type Props = { source: RunSource; lap: Lap; sources: Source[] };
type Owner = { sessionId: string; runId: string };

// A source offset converts its media time to Run time. Never assume that
// independently imported cameras started together.
function shift(lap: Lap, origin: Source | undefined, camera: Source) {
  if ("path" in lap) return;
  if (lap.replay.key === camera.id || origin?.asset_id === camera.asset_id) return 0;
  if (origin?.offset_s != null && camera.offset_s != null) return origin.offset_s - camera.offset_s;
}

function Camera({ owner, camera, lap, delta, position }: {
  owner: Owner;
  camera: Source;
  lap: Lap;
  delta?: number;
  position: RefObject<LapPosition | null>;
}) {
  const { sessionId, runId } = owner;
  const { id, name } = camera;
  const [attempt, reload] = useState(0);
  const [video, setVideo] = useState<Video | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    editorSource({ sessionId, runId, id, name }).metadata(signal).then(
      (data) => { if (!signal.aborted) setVideo(data.video); },
      () => { if (!signal.aborted) setVideo(null); },
    );
    return () => controller.abort();
  }, [sessionId, runId, id, name, attempt]);
  function retry() {
    setVideo(undefined);
    reload((n) => n + 1);
  }
  if (video === undefined) return <p role="status">Loading camera view…</p>;
  if (!video) return <Unavailable retry={retry} />;

  const { fps } = video;
  const { first, last } = clipRange(video);
  const left = Math.max(first, camera.start_frame ?? 0) / fps;
  const right = (Math.min(last, camera.end_frame ?? last) + 1) / fps;
  const aligned = delta != null && "start" in lap;
  const from = aligned ? lap.start + delta : left;
  const until = aligned ? lap.end + delta : right;
  const start = Math.max(from, left), end = Math.min(until, right);
  if (start >= end) return <p role="status">This lap is outside the linked range.</p>;
  return <>
    <p role="status">{aligned ? "Synchronized to this lap" : "Independent preview. This camera is not synchronized."}</p>
    <LapPlayer key={aligned ? lap.id : id} path={`/videos/${id}`} fps={fps} retry={retry}
      independent={!aligned} position={aligned ? position : undefined}
      data={{ complete: start === from && end === until, parts: [{ source: "preview", start, end, offset: start - from }] }} />
  </>;
}

export default function RunReplay({ source, lap, sources }: Props) {
  const [selected, select] = useState("");
  const position = useMemo(() => createRef<LapPosition>(), [lap.id]);
  const owner = source.kind === "timing" ? source : source.replay?.owner;
  const live = "path" in lap;
  if (!owner || (!live && !sources.length)) return null;
  const camera = sources.find((item) => item.id === selected);
  const origin = live ? undefined : sources.find((item) => item.id === lap.replay.key);
  return (
    <section className="runReplay lapVideo">
      <label>
        <span>Replay camera</span>
        <select value={selected} onChange={(e) => select(e.target.value)}>
          <option value="">No video</option>
          {live && <option value="live">Live recording</option>}
          {sources.map((item, i) => (
            <option key={item.id} value={item.id} translate="no">{i + 1} · {recordingName(item.name)}</option>
          ))}
        </select>
      </label>
      {selected === "live" && live && <SavedLap path={lap.path + "/video"} />}
      {camera && (camera.available
        ? <Camera key={camera.id} owner={owner} camera={camera} lap={lap}
            delta={shift(lap, origin, camera)} position={position} />
        : <p role="status">Video unavailable</p>)}
    </section>
  );
}
