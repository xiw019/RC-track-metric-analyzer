import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useExclusive } from "../useExclusive";
import CameraTools from "./CameraTools";
import { tr } from "../locale/Language";
import { api } from "../api";
import RunWorkbench from "../analysis/workbench/RunWorkbench";
import { TrackMatch } from "../activity/TrackMatch";
import CameraPicker from "./CameraPicker";
import LiveMetric from "./LiveMetric";
import TrackNotice from "../TrackNotice";
import { useCameraSession, type CameraProps } from "./useCameraSession";
import CameraOverlay from "./CameraOverlay";
import "./live.css";
import {
  awaitsDetection,
  colors,
  trackState,
  type Point,
  type Status,
  type CameraDraft,
  type Mode,
} from "./cameraState";
import {
  CameraBar,
  CameraConnection,
  CameraGuide,
  TimingFailure,
  UnlinkedClips,
} from "./CameraPanels";
import CameraBoard from "./CameraBoard";
import { useCaptureView } from "./useCaptureView";
import { useCameraPreview } from "./useCameraPreview";

/** Live video for one open session: a manual recording, or marks and automatic timing. */
export default function LiveCamera(props: CameraProps) {
  const { session, done } = props;
  const { busy, exclusive } = useExclusive();
  const {
    status,
    setStatus,
    headers,
    retrying,
    checking,
    record,
    ended,
    finishCapture,
    issue,
    live,
    back,
  } = useCameraSession(props, busy);
  const [reuseFinish, setReuseFinish] = useState(true);
  const [error, setError] = useState("");
  const [draft, setDraft] = useState<CameraDraft>();
  const mode = draft?.mode;
  const { panel, controls } = useCaptureView(
    status,
    retrying,
    !!issue || !!ended,
    busy || !!mode,
  );
  const previewId = status?.preview_id;
  const { picture, pause, ready } = useCameraPreview(
    live && !panel && !busy,
    status?.capture_id,
    previewId,
  );
  const visible = live && ready && !status?.retrying_camera;
  const track = status?.track;
  const metric = track?.state === "ready" ? track : undefined;
  const choices = status?.choices ?? [];

  useEffect(() => {
    if (track?.state === "lost") enter();
  }, [track?.state]);

  // The driver's line measures the laps of the default line again. Read them from the start.
  const [remeasured, setRemeasured] = useState(0);
  const wasDefault = useRef(false);
  useEffect(() => {
    if (wasDefault.current && !status?.finish_default) setRemeasured((n) => n + 1);
    wasDefault.current = !!status?.finish_default;
  }, [status?.finish_default]);

  useLayoutEffect(() => {
    if (status) enter();
  }, [status?.capture_id, status?.run_id, previewId]);

  function open(
    device?: string,
    automatic?: string,
    scope?: string,
    name?: string,
  ) {
    enter();
    updateCamera("/start", {
      activity_id: session.id,
      device_id: device,
      preview: !!device && !automatic,
      automatic,
      scope,
      name,
    });
  }

  function updateCamera(
    path: string,
    body?: object,
    method = "POST",
    onSuccess?: () => void,
  ) {
    void act(async () => {
      const next = await api<Status>("/live" + path, {
        method,
        headers,
        body,
      });
      setStatus(next);
      onSuccess?.();
    });
  }

  async function act(job: () => Promise<void>) {
    setError("");
    try {
      await exclusive(job);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  function enter(next?: Mode) {
    setError("");
    setDraft(next && { mode: next, points: [] });
  }

  function viewPath(path: "/track" | "/marks", query: URLSearchParams) {
    return query.size ? path + "?" + query : path;
  }

  function saveMarks(marks: { area: Point[]; finish: Point[] }) {
    const query = new URLSearchParams();
    if (metric) query.set("track_id", metric.id);
    if (status?.run_id && marks.area.length >= 3 && marks.finish.length === 2)
      query.set("begin", "true");
    updateCamera(viewPath("/marks", query), marks, "PUT", enter);
  }

  function detectTrack() {
    enter();
    const query = new URLSearchParams();
    if (!reuseFinish) query.set("reuse_finish", "false");
    updateCamera(viewPath("/track", query));
  }

  // Recognition starts by itself, once per camera view, when the picture is usable.
  const scanned = useRef<string>(undefined);
  const unscanned = !!status && visible && !busy && !mode && awaitsDetection(status);
  useEffect(() => {
    if (!unscanned || scanned.current === status.capture_id) return;
    scanned.current = status.capture_id;
    detectTrack();
  }, [unscanned, status?.capture_id]);

  function chooseCar(token: string) {
    if (busy || mode) return;
    void act(async () => {
      await api(`/live/choose/${token}`, { method: "POST", headers });
    });
  }

  function startRecording(previewId: string) {
    pause();
    void act(() => record(previewId));
  }

  function stop(save: boolean) {
    if (
      !save &&
      !previewId &&
      !window.confirm(tr("Discard this recording?"))
    )
      return;
    // The server can retire the frame source before the save response arrives.
    pause();
    void act(() => finishCapture(save));
  }

  if (status === null)
    return (
      <section className="liveCamera" aria-label="Live camera">
        {error && (
          <p role="alert" className="liveWarn">
            {error}
          </p>
        )}
        <CameraPicker busy={busy} start={open} close={() => done()} />
      </section>
    );

  if (!status || checking)
    return (
      <section className="liveCamera" aria-label="Live camera">
        <p role="status">
          {retrying ? "Camera service unavailable. Retrying…" : "Working…"}
        </p>
        {!checking && <button onClick={() => done()}>Close</button>}
      </section>
    );

  const warning = error || (!status.retrying_camera && status.error);
  const capture = issue ? (
    <TimingFailure
      status={status}
      busy={busy}
      stop={stop}
      released={!!ended}
      issue={issue}
      detail={issue === "unconfirmed" ? error : undefined}
      back={back}
    />
  ) : (
    <section className="liveCamera" aria-label="Live camera" tabIndex={-1}>
      <CameraBar
        status={status}
        live={previewId ? visible : live && !status.retrying_camera}
        busy={busy}
        stale={retrying}
        record={startRecording}
        stop={stop}
      >
        {controls}
      </CameraBar>
      {retrying && <p role="status">Camera service unavailable. Retrying…</p>}
      {status.photo_limit_reached && (
        <p role="status" className="liveWarn">
          Photo limit reached. New car photos are not being saved.
        </p>
      )}
      <UnlinkedClips names={status.unlinked_clips} />
      {warning && (
        <p className="banner warn" role="alert">
          {warning}
        </p>
      )}
      {!panel &&
        status.run_id &&
        live &&
        metric &&
        !metric.reviewed &&
        !status.tracking &&
        !mode && (
          <TrackMatch
            key={status.capture_id + "/" + metric.id + "/" + status.area.length}
            url={"/live/matches/" + metric.id}
            live={headers}
            disabled={busy}
          />
        )}
      {!panel && status.automatic && visible && !mode && (
        <>
          <TrackNotice
            // A bare view after the automatic request means that request failed.
            state={unscanned && scanned.current === status.capture_id ? "missing" : trackState(status)}
            source={status.capture_id + "/" + track?.state}
            setUp={status.tracking || busy ? undefined : () => enter("area")}
            retry={status.tracking || busy || track?.state === "scanning" ? undefined : detectTrack}
          />
          <CameraGuide
            status={status}
            busy={busy}
            reuseFinish={reuseFinish}
            setReuseFinish={setReuseFinish}
            chooseCar={chooseCar}
          />
        </>
      )}
      {panel ?? (
        <div className={metric ? "liveGrid mapped" : "liveGrid"}>
          <div className="liveStage">
            {live && (
              <div className="livePicture" hidden={!visible}>
                <canvas
                  ref={picture}
                  width={status.width}
                  height={status.height}
                  role="img"
                  aria-label={status.device ? "Windows camera" : "Phone camera"}
                />
                {status.automatic && visible && (
                  <CameraOverlay
                    key={mode ?? "watch"}
                    status={status}
                    busy={busy}
                    draft={draft}
                    setDraft={setDraft}
                    saveMarks={saveMarks}
                    chooseCar={chooseCar}
                  />
                )}
              </div>
            )}
            {!visible && <CameraConnection status={status} />}
            {visible && status.automatic && (
              <CameraTools
                status={status}
                busy={busy}
                draft={draft}
                enter={enter}
                arm={() => updateCamera("/arm")}
                saveArea={(area) => saveMarks({ area, finish: status.finish })}
              />
            )}
          </div>
          <div className="liveBoard">
            {metric && visible && (
              <LiveMetric
                track={metric}
                choices={choices}
                choose={chooseCar}
                cars={status.cars.map(({ id }, i) => ({
                  id,
                  color: colors[i % colors.length],
                }))}
              />
            )}
            <CameraBoard status={status} />
          </div>
        </div>
      )}
    </section>
  );
  if (!status.run_id) return capture;
  return (
    <RunWorkbench
      key={remeasured}
      owner={{ sessionId: session.id, runId: status.run_id, linkId: "live" }}
      title={status.run_name ?? session.name}
      focusCapture={!!panel}
      setup={
        !ended &&
        !issue &&
        !metric &&
        !status.tracking &&
        track?.state !== "lost"
      }
      live={!ended && !issue}
      now={ended || issue ? undefined : status.now}
      readOnly={!ended || !!issue}
      back={ended ? back : undefined}
    >
      {(!ended || issue) && capture}
    </RunWorkbench>
  );
}
