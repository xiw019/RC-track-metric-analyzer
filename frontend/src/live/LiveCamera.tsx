import { useEffect, useState } from "react";
import { Flag, Radio, ScanSearch, Spline } from "lucide-react";
import { tr } from "../locale/Language";
import { api } from "../api";
import type { Activity } from "../activity/model";
import RunWorkbench from "../analysis/workbench/RunWorkbench";
import { TrackMatch } from "../activity/TrackMatch";
import CameraPicker from "./CameraPicker";
import LiveMetric from "./LiveMetric";
import { cameraRead } from "./cameraRead";
import CameraOverlay from "./CameraOverlay";
import "./live.css";
import {
  cameraHint,
  colors,
  pickCar,
  type CarPick,
  type Box,
  type Point,
  type Status,
  type Mode,
} from "./cameraState";
import { CameraBar, CameraConnection, CameraGuide } from "./CameraPanels";
import CameraBoard from "./CameraBoard";
import { useCameraPreview } from "./useCameraPreview";

type Props = {
  session: Activity;
  rejoin: (id: string) => void;
  /** Called with the changed session once its recordings are saved. */
  done: (session?: Activity) => void;
};

/** Live video, marks and provisional lap times for one open session. */
export default function LiveCamera({ session, rejoin, done }: Props) {
  const [ended, setEnded] = useState<Activity>();
  const [status, setStatus] = useState<Status | null>();
  const [reuseFinish, setReuseFinish] = useState(true);
  const [retrying, setRetrying] = useState(false);
  const [error, setError] = useState("");
  const [mode, setMode] = useState<Mode>();
  const [points, setPoints] = useState<Point[]>([]);
  const [found, setFound] = useState<Box[]>([]);
  const [picks, setPicks] = useState<CarPick[]>([]);
  const [busy, setBusy] = useState(false);
  const live = !ended && status?.state === "live";
  const { picture, shown, pause } = useCameraPreview(
    live && !busy && mode !== "cars",
  );
  const track = status?.track;
  const scanning = track?.state === "scanning";
  const metric = track?.state === "ready" ? track : undefined;
  const choices = status?.choices ?? [];

  useEffect(() => {
    if (track?.state === "lost") enter();
  }, [track?.state]);

  // Rejoin only the active Session. Opening the picker never starts capture.
  const active = !!status;
  useEffect(() => {
    if (busy || ended) return;
    return cameraRead<Status | { state: "off" }>(
      "/live",
      (next) => {
        setRetrying(false);
        if (next.state === "off") {
          setStatus(null);
          return;
        }
        if (next.activity_id !== session.id) {
          rejoin(next.activity_id);
          return;
        }
        setStatus(next);
        return active;
      },
      () => setRetrying(true),
    );
  }, [session.id, active, busy, rejoin, ended]);

  function open(
    device?: string,
    automatic?: string,
    scope?: string,
    name?: string,
  ) {
    shown.current = { connection: 0, frame: -1 };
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
          ),
        ),
      );
    }
  }

  function saveMarks(marks: { area: Point[]; finish: Point[] }) {
    const query = new URLSearchParams();
    if (metric) query.set("track_id", metric.id);
    if (status?.run_id && marks.area.length >= 3 && marks.finish.length === 2)
      query.set("begin", "true");
    updateCamera(
      "/marks" + (query.size ? "?" + query : ""),
      marks,
      "PUT",
      enter,
    );
  }

  function startTiming() {
    updateCamera("/cars", { ...shown.current, cars: picks }, "POST", enter);
  }

  function detectTrack() {
    enter();
    updateCamera("/track" + (reuseFinish ? "" : "?reuse_finish=false"));
  }

  function chooseCar(token: string) {
    if (busy || mode) return;
    void act(async () => {
      await api(`/live/choose/${token}`, { method: "POST" });
    });
  }

  function record(previewId: string) {
    pause();
    updateCamera("/record", { preview_id: previewId });
  }

  function stop(save: boolean) {
    if (
      !save &&
      status?.can_save &&
      !window.confirm(tr("Discard this recording?"))
    )
      return;
    // The server can retire the frame source before the save response arrives.
    pause();
    void act(async () => {
      const result = await api<{ session: Activity }>("/live/stop", {
        method: "POST",
        body: JSON.stringify({ save }),
      });
      if (status?.run_id) setEnded(result.session);
      else done(result.session);
    });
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

  if (!status)
    return (
      <section className="liveCamera" aria-label="Live camera">
        <p role="status">
          {retrying ? "Camera service unavailable. Retrying…" : "Working…"}
        </p>
        <button onClick={() => done()}>Close</button>
      </section>
    );

  const previewId = status.preview_id;
  const hint = cameraHint(status, mode);
  const marksLocked =
    busy || scanning || !!(status.automatic && status.tracking);
  const canArm =
    !previewId &&
    status.automatic &&
    !status.run_id &&
    !status.tracking &&
    !mode;
  const capture = (
    <section className="liveCamera" aria-label="Live camera">
      <CameraBar
        status={status}
        live={live}
        busy={busy}
        marking={!!mode}
        record={record}
        stop={stop}
      />
      {retrying && <p role="status">Camera service unavailable. Retrying…</p>}
      {status.photo_limit_reached && (
        <p role="status" className="liveWarn">
          Photo limit reached. New car photos are not being saved.
        </p>
      )}
      {!!status.unlinked_clips?.length && (
        <details className="banner warn">
          <summary>
            Some earlier clips could not be linked. Check the video folder.
          </summary>
          <ul>
            {status.unlinked_clips.map((name) => (
              <li key={name} translate="no">
                {name}
              </li>
            ))}
          </ul>
        </details>
      )}
      {(error || status.error) && (
        <p className="banner warn" role="alert">
          {error || status.error}
        </p>
      )}
      {status.run_id &&
        live &&
        metric &&
        !metric.reviewed &&
        !status.tracking &&
        !mode && (
          <TrackMatch
            key={metric.id + "/" + status.area.length}
            url={"/live/matches/" + metric.id}
            live
            disabled={busy}
          />
        )}
      {live && !mode && (
        <CameraGuide
          status={status}
          busy={busy}
          reuseFinish={reuseFinish}
          setReuseFinish={setReuseFinish}
          detectTrack={detectTrack}
          chooseCar={chooseCar}
        />
      )}
      <div className={metric ? "liveGrid mapped" : "liveGrid"}>
        <div className="liveStage">
          {live ? (
            <>
              <div className="livePicture">
                <canvas
                  ref={picture}
                  width={status.width}
                  height={status.height}
                  role="img"
                  aria-label={status.device ? "Windows camera" : "Phone camera"}
                />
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
              </div>
              <div className="liveTools">
                <button
                  disabled={marksLocked}
                  className={metric && !status.area.length ? "cta" : ""}
                  aria-pressed={mode === "area"}
                  onClick={() => enter(mode === "area" ? undefined : "area")}
                >
                  <Spline size={16} /> Track area
                </button>
                <button
                  disabled={marksLocked}
                  className={
                    metric && status.area.length && !status.finish.length
                      ? "cta"
                      : ""
                  }
                  aria-pressed={mode === "finish"}
                  onClick={() =>
                    enter(mode === "finish" ? undefined : "finish")
                  }
                >
                  <Flag size={16} /> Finish line
                </button>
                {canArm && (
                  <button
                    className="cta"
                    disabled={
                      busy ||
                      scanning ||
                      status.area.length < 3 ||
                      status.finish.length !== 2
                    }
                    onClick={() => updateCamera("/arm?selected_only=true")}
                  >
                    <Radio size={16} /> Find cars
                  </button>
                )}
                {!previewId && !status.automatic && (
                  <button
                    disabled={busy || scanning || status.finish.length !== 2}
                    aria-pressed={mode === "cars"}
                    onClick={() => enter(mode === "cars" ? undefined : "cars")}
                  >
                    <ScanSearch size={16} /> Select cars
                  </button>
                )}
                {mode === "area" && (
                  <button
                    className="cta"
                    disabled={busy || points.length < 3}
                    onClick={() =>
                      saveMarks({ area: points, finish: status.finish })
                    }
                  >
                    Save area
                  </button>
                )}
                {mode === "cars" && (
                  <button
                    className="cta"
                    disabled={busy || !picks.length || picks.some((p) => !p.id)}
                    onClick={startTiming}
                  >
                    Start timing
                  </button>
                )}
                {hint && <small>{hint}</small>}
              </div>
            </>
          ) : (
            <CameraConnection status={status} />
          )}
        </div>
        <div className="liveBoard">
          {metric && live && (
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
    </section>
  );
  if (!status.run_id) return capture;
  return (
    <RunWorkbench
      base={`/practice/${session.id}/runs/${status.run_id}`}
      title={status.run_name ?? session.name}
      setup={!ended && !metric && !status.tracking && track?.state !== "lost"}
      cars={ended ? undefined : status.cars}
      back={ended ? () => done(ended) : undefined}
    >
      {!ended && capture}
    </RunWorkbench>
  );
}
