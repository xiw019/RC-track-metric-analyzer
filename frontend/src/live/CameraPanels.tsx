import { seconds } from "../lapStats";
import { useState, type ReactNode } from "react";
import { Copy, Radio, ScanSearch, Square } from "lucide-react";
import {
  cameraLabel,
  frameWarning,
  identifyingCount,
  isPreview,
  setupHint,
  type Status,
  type TimingIssue,
} from "./cameraState";

type BarProps = {
  status: Status;
  live: boolean;
  busy: boolean;
  marking: boolean;
  stale: boolean;
  children?: ReactNode;
  record: (id: string) => void;
  stop: (save: boolean) => void;
};

type TimingProps = Pick<BarProps, "status" | "busy" | "stop">;

function EndTiming({ status, busy, stop }: TimingProps) {
  let label =
    !status.timing_failed && status.tracking ? "End automatic timing" : "Close";
  if (status.run_id) label = "End run";
  return (
    <button className="cta" disabled={busy} onClick={() => stop(true)}>
      <Square size={14} /> {label}
    </button>
  );
}

export function UnlinkedClips({ names }: { names?: string[] }) {
  if (!names?.length) return null;
  return (
    <details className="banner warn">
      <summary>
        Some earlier clips could not be linked. Check the video folder.
      </summary>
      <ul>
        {names.map((name) => (
          <li key={name} translate="no">
            {name}
          </li>
        ))}
      </ul>
    </details>
  );
}

const timingMessages: Record<TimingIssue, string> = {
  interrupted:
    "Timing stopped. Recent laps may be missing. Check storage before restarting.",
  storage_full:
    "Timing stopped. Storage is full. Recent laps may be missing. Free up space before restarting.",
  unconfirmed: "Camera closed. Check the run data to see what was saved.",
};

export function TimingFailure({
  released,
  issue,
  detail,
  back,
  ...props
}: TimingProps & {
  released: boolean;
  issue: TimingIssue;
  detail?: string;
  back: () => void;
}) {
  return (
    <section className="liveCamera" aria-label="Live camera">
      <div className="liveBar">
        <p className="liveWarn" role="alert">
          <span>{timingMessages[issue]}</span>
          {detail && <> <span>{detail}</span></>}
        </p>
        {!released && <EndTiming {...props} />}
        {released && !props.status.run_id && (
          <button onClick={back}>Back to runs</button>
        )}
      </div>
      <UnlinkedClips names={props.status.unlinked_clips} />
    </section>
  );
}

function CaptureActions({
  status,
  live,
  busy,
  marking,
  record,
  stop,
}: BarProps) {
  const previewId = status.preview_id;
  const scanning = status.track?.state === "scanning";
  if (previewId)
    return (
      <>
        <button disabled={busy} onClick={() => stop(false)}>
          Close
        </button>
        <button
          className="cta"
          disabled={busy || !live || marking || scanning}
          onClick={() => record(previewId)}
        >
          Start recording
        </button>
      </>
    );
  if (status.automatic)
    return <EndTiming status={status} busy={busy} stop={stop} />;
  return (
    <>
      <button disabled={busy} onClick={() => stop(false)}>
        Discard
      </button>
      <button
        className="cta"
        disabled={busy || !status.can_save}
        onClick={() => stop(true)}
      >
        <Square size={14} /> Stop and save run
      </button>
    </>
  );
}

export function CameraBar(props: BarProps) {
  const { status, stale } = props;
  const live = props.live && !stale;
  const identifying = live ? identifyingCount(status) : 0;
  const warning = live && frameWarning(status);
  let state = "waiting";
  if (live && !warning) state = isPreview(status) ? "preview" : "live";
  return (
    <div className="liveBar">
      <div className="liveSource">
        <span className={"liveState " + state} role="status">
          <Radio size={16} />
          {(!identifying || status.cars.length > 0) && (
            <b>{stale ? "Status unavailable" : cameraLabel(status, live)}</b>
          )}
          {identifying > 0 && (
            <b className="liveIdentifying">
              <span>Identifying cars</span> ({identifying})
            </b>
          )}
        </span>
        {status.device && (
          <small translate="no" className="cameraName" title={status.device}>
            {status.device}
          </small>
        )}
      </div>
      {live && (
        <small>
          {!status.automatic && (
            <>
              <span>{Math.round(status.fps ?? 0)}</span> fps ·{" "}
            </>
          )}
          <time>{seconds(status.seconds, 0)}</time> s
        </small>
      )}
      {status.run_id && (
        <b>{status.scope === "all" ? "All cars" : "Selected cars only"}</b>
      )}
      {live && status.automatic && (
        <small translate="no">
          {status.engine && status.engine + " · "}
          {status.processed_fps ?? "—"} fps
        </small>
      )}
      {warning && (
        <small className="liveWarn" role="status">
          {warning}
        </small>
      )}
      {live && status.behind > 1 && (
        <small className="liveWarn">
          <span>Catching up</span> <b>{seconds(status.behind, 1)}</b> s
        </small>
      )}
      <div className="push" />
      {props.children}
      <CaptureActions {...props} />
    </div>
  );
}

export function CameraGuide({
  status,
  busy,
  reuseFinish,
  setReuseFinish,
  detectTrack,
  chooseCar,
}: {
  status: Status;
  busy: boolean;
  reuseFinish: boolean;
  setReuseFinish: (reuse: boolean) => void;
  detectTrack: () => void;
  chooseCar: (token: string) => void;
}) {
  const { track, choices = [] } = status;
  const scanning = track?.state === "scanning";
  const metric = track?.state === "ready";
  const canDetect = !status.tracking && !scanning;
  let selectionHint = status.cars.length
    ? "Timing selected cars only."
    : "Waiting for moving cars…";
  if (choices.length) selectionHint = "Click a car to start timing it.";
  return (
    <div className="liveGuide">
      {status.run_id && !track && !status.tracking && (
        <strong>
          Secure the camera and keep the whole track in view. Start detection
          when ready.
        </strong>
      )}
      {status.run_id && status.tracking && status.scope === "all" && (
        <strong>
          {status.cars.length || identifyingCount(status)
            ? "Automatic timing saves as you drive."
            : "Waiting for moving cars…"}
        </strong>
      )}
      {canDetect && (
        <button
          className={metric ? "" : "cta"}
          disabled={busy}
          onClick={detectTrack}
        >
          <ScanSearch size={17} />
          {track ? "Detect track again" : "Start track detection"}
        </button>
      )}
      {status.has_saved_finish && canDetect && (
        <label className="actCheck">
          <input
            type="checkbox"
            checked={reuseFinish}
            disabled={busy}
            onChange={(event) => setReuseFinish(event.target.checked)}
          />{" "}
          Reuse saved finish if the view matches
        </label>
      )}
      {scanning && (
        <span role="status">Detecting track… Keep the camera still.</span>
      )}
      {track?.state === "lost" && (
        <span className="liveWarn" role="alert">
          Track lost or changed. Timing stopped. Detect again or mark the track
          manually.
        </span>
      )}
      {track?.state === "missing" && (
        <span className="liveWarn" role="status">
          No reliable tile grid found. Adjust the camera or mark the track
          manually.
        </span>
      )}
      {metric && !status.tracking && (
        <span role="status">{setupHint(status)}</span>
      )}
      {status.selected_only && status.tracking && (
        <>
          <strong role="status">{selectionHint}</strong>
          {choices.map(({ token }, i) => (
            <button
              key={token}
              disabled={busy}
              onClick={() => chooseCar(token)}
            >
              <span>Time car</span>
              <span translate="no">{i + 1}</span>
            </button>
          ))}
        </>
      )}
    </div>
  );
}

export function CameraConnection({ status }: { status: Status }) {
  const [copied, setCopied] = useState("");
  if (status.retrying_camera) return null;
  if (status.device) {
    let hint = "Waiting for the first frame…";
    if (!status.automatic && status.error) {
      if (status.can_save) hint = "Save the video before leaving.";
      else hint = status.preview_id ? "Close and choose a camera again." : "Discard this attempt and choose a camera again.";
    }
    return (
      <div className="liveConnect" role="status">
        {hint}
      </div>
    );
  }
  const address = (host: string) => `rtmp://${host}:${status.port}/live`;
  const copy = (text: string) =>
    void navigator.clipboard
      ?.writeText(text)
      .then(() => setCopied(text))
      .catch(() => undefined);
  const hosts = status.addresses.length ? status.addresses : ["—"];
  const copyRow = (text: string) => (
    <dd key={text}>
      <code translate="no">{text}</code>
      <button onClick={() => copy(text)}>
        <Copy size={14} />
        {copied === text ? "Copied" : "Copy"}
      </button>
    </dd>
  );
  return (
    <div className="liveConnect">
      <h2>Connect a phone</h2>
      <ol>
        <li>Connect the phone and this computer to the same Wi-Fi.</li>
        <li>
          Open an RTMP camera app on the iPhone or Android phone and enter this
          address and key.
        </li>
        <li>
          Choose 1080p at 60 fps. Lock focus and exposure. Mount the phone
          sideways and start streaming.
        </li>
      </ol>
      <dl>
        <dt>Full address, for apps with one URL field</dt>
        {hosts.map((host) => copyRow(address(host) + "/" + status.key))}
        <dt>Server address</dt>
        {hosts.map((host) => copyRow(address(host)))}
        <dt>Stream key</dt>
        {copyRow(status.key)}
      </dl>
      {status.refused > 0 && (
        <p className="liveWarn" role="status">
          A connection used the wrong stream key. Check the key in the camera
          app.
        </p>
      )}
      {!status.automatic && status.recordings > 0 && (
        <p role="status">
          The phone disconnected. Its video so far is kept. Stream again to
          continue, or stop to save it.
        </p>
      )}
    </div>
  );
}
