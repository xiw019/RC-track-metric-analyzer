import { useEffect, useLayoutEffect, useState } from "react";
import CameraTools from "./CameraTools";
import { tr } from "../locale/Language";
import { api } from "../api";
import RunWorkbench from "../analysis/workbench/RunWorkbench";
import { TrackMatch } from "../activity/TrackMatch";
import CameraPicker from "./CameraPicker";
import LiveMetric from "./LiveMetric";
import { useCameraSession, type CameraProps } from "./useCameraSession";
import CameraOverlay from "./CameraOverlay";
import "./live.css";
import {
  colors,
  pickCar,
  type CarPick,
  type Box,
  type Point,
  type Status,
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

/** Live video, marks and provisional lap times for one open session. */
export default function LiveCamera(props: CameraProps) {
  const { session, done } = props;
  const [busy, setBusy] = useState(false);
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
  const [mode, setMode] = useState<Mode>();
  const [points, setPoints] = useState<Point[]>([]);
  const [found, setFound] = useState<Box[]>([]);
  const [picks, setPicks] = useState<CarPick[]>([]);
  const { panel, controls } = useCaptureView(
    status,
    retrying,
    !!issue || !!ended,
    busy || !!mode,
  );
  const previewId = status?.preview_id;
  const { picture, shown, pause, ready } = useCameraPreview(
    live && !panel && !busy && mode !== "cars",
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
    body?: unknown,
    method = "POST",
    onSuccess?: () => void,
  ) {
    void act(async () => {
      const next = await api<Status>("/live" + path, {
        method,
        headers,
        body: JSON.stringify(body),
      });
      setStatus(next);
      onSuccess?.();
    });
  }

  async function act(job: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await job();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function enter(next?: Mode) {
    setMode(next);
    setPoints([]);
    setPicks([]);
    setFound([]);
    setError("");
    if (next === "cars") {
      // Hold this picture. Tracking starts here and catches up with the camera.
      pause();
      const { connection, frame } = shown.current;
      void act(async () =>
        setFound(
          await api<Box[]>(
            `/live/find?connection=${connection}&frame=${frame}`,
            { headers },
          ),
        ),
      );
    }
  }

  function viewPath(path: "/track" | "/marks", query: URLSearchParams) {
    if (previewId) query.set("preview_id", previewId);
    return query.size ? path + "?" + query : path;
  }

  function saveMarks(marks: { area: Point[]; finish: Point[] }) {
    const query = new URLSearchParams();
    if (metric) query.set("track_id", metric.id);
    if (status?.run_id && marks.area.length >= 3 && marks.finish.length === 2)
      query.set("begin", "true");
    updateCamera(viewPath("/marks", query), marks, "PUT", enter);
  }

  function startTiming() {
    updateCamera("/cars", { ...shown.current, cars: picks }, "POST", enter);
  }

  function detectTrack() {
    enter();
    const query = new URLSearchParams();
    if (!reuseFinish) query.set("reuse_finish", "false");
    updateCamera(viewPath("/track", query));
  }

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

  function choose(bbox: Box) {
    setPicks((prev) => {
      const same = prev.filter((pick) => pick.bbox.join() !== bbox.join());
      if (same.length < prev.length) return same;
      if (prev.length >= 6) return prev;
      return [...prev, pickCar(bbox, status?.roster, prev)];
    });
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
        marking={!!mode}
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
      {!panel && visible && !mode && (
        <CameraGuide
          status={status}
          busy={busy}
          reuseFinish={reuseFinish}
          setReuseFinish={setReuseFinish}
          detectTrack={detectTrack}
          chooseCar={chooseCar}
        />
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
                {visible && (
                  <CameraOverlay
                    key={mode ?? "watch"}
                    status={status}
                    busy={busy}
                    mode={mode}
                    points={points}
                    found={found}
                    picks={picks}
                    setPoints={setPoints}
                    saveMarks={saveMarks}
                    choose={choose}
                    chooseCar={chooseCar}
                  />
                )}
              </div>
            )}
            {visible ? (
              <CameraTools
                status={status}
                busy={busy}
                mode={mode}
                enter={enter}
                points={points}
                picks={picks}
                arm={() => updateCamera("/arm?selected_only=true")}
                saveArea={() =>
                  saveMarks({ area: points, finish: status.finish })
                }
                startTiming={startTiming}
              />
            ) : (
              <CameraConnection status={status} />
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
            <CameraBoard
              status={status}
              picks={mode === "cars" ? picks : []}
              setPicks={setPicks}
            />
          </div>
        </div>
      )}
    </section>
  );
  if (!status.run_id) return capture;
  return (
    <RunWorkbench
      source={{ kind: "timing", sessionId: session.id, runId: status.run_id }}
      title={status.run_name ?? session.name}
      focusCapture={!!panel}
      setup={
        !ended &&
        !issue &&
        !metric &&
        !status.tracking &&
        track?.state !== "lost"
      }
      cars={ended || issue ? undefined : status.cars}
      readOnly={!ended || !!issue}
      back={ended ? back : undefined}
    >
      {(!ended || issue) && capture}
    </RunWorkbench>
  );
}
