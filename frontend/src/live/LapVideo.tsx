import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { api } from "../api";
import { runPath } from "../activity/model";
import { usePlaybackClock } from "../replay/usePlaybackClock";

type Part = { source: string; start: number; end: number; offset: number };
type Manifest = { parts: Part[]; complete: boolean };

// The practice writer resamples camera timestamps onto a regular 30 Hz clock.
const fps = 30;
const firstFrame = (part: Part) => Math.floor(part.start * fps + 1e-6);

function Player({
  path,
  data,
  retry,
}: {
  path: string;
  data: Manifest;
  retry: () => void;
}) {
  const { parts, complete } = data;
  const el = useRef<HTMLVideoElement>(null);
  const [index, setIndex] = useState(0);
  const part = parts[index];
  const attach = useCallback(
    (video: HTMLVideoElement) => {
      el.current = video;
      video.src = "/api" + path + "/" + part.source;
      return () => {
        // Release even an unfinished range request before selecting another lap.
        el.current = null;
        video.removeAttribute("src");
        video.load();
      };
    },
    [path, part.source],
  );
  const playFrom = firstFrame(part);
  const playUntil = Math.max(playFrom, Math.ceil(part.end * fps - 1e-6) - 1);
  const [frame, setFrame] = useState(playFrom);
  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [failed, fail] = useState(false);
  const elapsed = (part.offset + (frame - playFrom) / fps).toFixed(2) + " s";
  const select = useCallback(
    (i: number) => {
      if (i !== index) setReady(false);
      setIndex(i);
      setFrame(firstFrame(parts[i]));
      setPlaying(true);
    },
    [parts, index],
  );
  const finish = useCallback(() => {
    if (complete && index + 1 < parts.length) select(index + 1);
    else setPlaying(false);
  }, [complete, index, parts, select]);
  usePlaybackClock({
    el,
    preview: ready && !failed,
    rate: 1,
    frame,
    playing,
    fps,
    playFrom,
    playUntil,
    limited: true,
    loop: false,
    loaded: -1,
    fallback: false,
    setFallback: fail,
    setFrame,
    setPlaying,
    onLimit: finish,
  });
  if (failed) return <Unavailable retry={retry} />;
  function toggle() {
    if (!playing && frame >= playUntil) select(complete ? 0 : index);
    else setPlaying(!playing);
  }
  return (
    <>
      {!complete && (
        <p role="status" className="dashWarning">
          Only part of this lap is available.
        </p>
      )}
      {parts.length > 1 && (
        <div className="vlBar">
          <span>Choose part</span>
          {parts.map(({ source, offset }, i) => (
            <button
              key={source}
              aria-pressed={index === i}
              onClick={() => select(i)}
            >
              <span>Part</span> {i + 1} · {offset.toFixed(2)} s
            </button>
          ))}
        </div>
      )}
      {!ready && <p role="status">Loading lap video…</p>}
      <video
        key={part.source}
        ref={attach}
        muted
        playsInline
        aria-label="Lap video"
        onLoadedMetadata={() => setReady(true)}
        onError={() => fail(true)}
        onEnded={finish}
      />
      <div className="vlBar">
        <button onClick={toggle}>{playing ? "Pause" : "Play"}</button>
        <input
          type="range"
          aria-label="Elapsed time in lap"
          aria-valuetext={elapsed}
          min={playFrom}
          max={playUntil}
          value={frame}
          onChange={(e) => {
            setPlaying(false);
            setFrame(Number(e.target.value));
          }}
        />
        <span>{elapsed}</span>
      </div>
    </>
  );
}

function Unavailable({ retry }: { retry: () => void }) {
  return (
    <div className="vlBar">
      <span role="alert">Video unavailable</span>
      <button onClick={retry}>Retry</button>
    </div>
  );
}

function LapPlayback({ path, retry }: { path: string; retry: () => void }) {
  const [data, setData] = useState<Manifest | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void api<Manifest>(path, { signal, cache: "no-store" }).then(
      (result) => {
        if (!signal.aborted) setData(result);
      },
      () => {
        if (!signal.aborted) setData(null);
      },
    );
    return () => controller.abort();
  }, [path]);
  if (data === undefined) return <p role="status">Loading lap video…</p>;
  if (!data) return <Unavailable retry={retry} />;
  if (!data.parts.length)
    return <p role="status">No saved video for this lap.</p>;
  return <Player path={path} data={data} retry={retry} />;
}

export function lapVideoPath(
  session: string,
  run: string,
  stint: string,
  number: number,
) {
  return `${runPath(session, run)}/laps/${stint}/${number}/video`;
}

export function SavedLap({ path }: { path: string }) {
  const [attempt, reload] = useState(0);
  return (
    <LapPlayback
      key={path + "/" + attempt}
      path={path}
      retry={() => reload((n) => n + 1)}
    />
  );
}

export default function LapVideo({
  path,
  close,
  children,
}: {
  path: string;
  close: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    return () => modal.close();
  }, []);
  return (
    <dialog
      className="guide lapVideo"
      aria-labelledby="lapVideoTitle"
      ref={dialog}
      onClose={(event) => {
        if (!event.currentTarget.open) close();
      }}
    >
      <header>
        <h2 id="lapVideoTitle">{children}</h2>
        <button onClick={() => dialog.current?.close()}>Close</button>
      </header>
      <SavedLap path={path} />
    </dialog>
  );
}
