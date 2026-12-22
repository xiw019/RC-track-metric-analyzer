import { useEffect, useRef, useState, type PointerEvent } from "react";
import { Copy, Flag, Radio, ScanSearch, Spline, Square } from "lucide-react";
import { tr } from "../locale/Language";
import { api } from "../api";
import type { Activity } from "../activity/model";
import RunWorkbench from "../analysis/workbench/RunWorkbench";
import { TrackMatch } from "../activity/TrackMatch";
import CameraPicker from "./CameraPicker";
import LiveMetric, { Candidate, type Choice, type Track } from "./LiveMetric";
import { cameraRead } from "./cameraRead";
import "./live.css";

type Point = [number, number];
type Box = [number, number, number, number];
type Lap = { number: number; time: number; estimated: boolean };
type LiveCar = {
  id: number;
  name: string;
  laps: Lap[];
  count?: number;
  review?: boolean;
  reverse?: boolean;
  best: number | null;
  current: number | null;
  position: { bbox: Box; observed: boolean } | null;
};
const phases = {
  connecting: "Connecting camera…",
  preview: "Live preview",
  scanning: "Calibrating track…",
  missing: "Manual setup",
  area: "Track area",
  finish: "Finish setup",
  warming: "Preparing car detection…",
  waiting: "Ready for cars",
  timing: "Timing",
  obscured: "View obstructed",
  lost: "Track lost",
  reconnecting: "Reconnecting camera…",
  interrupted: "Timing interrupted",
  finalizing: "Saving Run…",
};

type Status = {
  phase?: keyof typeof phases;
  has_timed?: boolean;
  state: "waiting" | "live";
  activity_id: string;
  capture_id: string;
  setup_warning?: string;
  device: string | null;
  preview_id?: string;
  has_saved_finish?: boolean;
  can_save: boolean;
  automatic?: boolean;
  run_id?: string;
  run_name?: string;
  scope?: "all" | "selected";
  engine?: string;
  processed_fps?: number;
  delay?: number;
  selected_only?: boolean;
  selection?: "pending" | "accepted" | "expired";
  choices?: Choice[];
  track?: Track;
  storage?: string;
  recording_video?: boolean;
  addresses: string[];
  port: number;
  key: string;
  refused: number;
  width: number;
  height: number;
  fps: number | null;
  seconds: number;
  area: Point[];
  finish: Point[];
  cars: LiveCar[];
  tracking: boolean;
  behind: number;
  error: string;
  recordings: number;
};
function captureLabel(status: Status, saving: boolean) {
  if (saving) return phases.finalizing;
  if (status.phase) return phases[status.phase];
  if (status.state !== "live") {
    if (!status.device) return "Waiting for the phone";
    return status.error ? "Camera stopped" : "Opening camera…";
  }
  if (
    status.preview_id ||
    (status.automatic && !status.tracking && !status.error)
  )
    return "Live preview";
  if (!status.automatic) return "Recording video";
  if (!status.selected_only) return "Live";
  return status.cars.length ? "Timing" : "Finding cars";
}

type Mode = "area" | "finish" | "cars";
type Pick = { name: string; bbox: Box };

const colors = [
  "#62dfa2",
  "#ff796d",
  "#e59ed5",
  "#8ce2ea",
  "#ffcb65",
  "#ceacff",
];
type FrameBox = [id: number, observed: boolean, ...bounds: Box];
function drawBoxes(ctx: CanvasRenderingContext2D, boxes: FrameBox[]) {
  if (!boxes.length) return;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.font = "bold 17px sans-serif";
  boxes.forEach(([id, observed, x, y, w, h], i) => {
    ctx.strokeStyle = ctx.fillStyle = colors[i % colors.length];
    ctx.setLineDash(observed ? [] : [4, 4]);
    ctx.strokeRect(x - 4, y - 4, w + 8, h + 8);
    ctx.fillText("Car " + id, x, Math.max(18, y - 10));
  });
  ctx.restore();
}

const seconds = (value?: number | null, digits = 3) =>
  value == null ? "—" : value.toFixed(digits);
const path = (points: Point[]) => points.map((p) => p.join(",")).join(" ");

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
  const [reviewing, setReviewing] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [error, setError] = useState("");
  const [mode, setMode] = useState<Mode>();
  const [points, setPoints] = useState<Point[]>([]);
  const [found, setFound] = useState<Box[]>([]);
  const [picks, setPicks] = useState<Pick[]>([]);
  const [drag, setDrag] = useState<[Point, Point]>();
  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [copied, setCopied] = useState("");
  const picture = useRef<HTMLCanvasElement>(null);
  const preview = useRef<AbortController | null>(null);
  const shown = useRef({ connection: 0, frame: -1 });
  const frozen = useRef(false);
  frozen.current = mode === "cars";
  const live = !ended && status?.state === "live";
  const captureId = status?.capture_id;
  const track = status?.track;
  const obscured = status?.phase === "obscured";
  const warming = status?.phase === "warming";
  const scanning = track?.state === "scanning";
  const metric = track?.state === "ready" ? track : undefined;
  const choices = status?.choices ?? [];

  useEffect(() => {
    if (track?.state === "lost") enter();
  }, [track?.state]);

  function command<T>(path: string, init?: RequestInit) {
    if (!captureId) throw new Error("The live camera is off.");
    return api<T>(path, { ...init, headers: { "X-Live-Capture": captureId } });
  }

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
        if (captureId && next.capture_id !== captureId) {
          shown.current = { connection: 0, frame: -1 };
          setReuseFinish(true);
          enter();
        }
        setStatus(next);
        return active;
      },
      () => setRetrying(true),
    );
  }, [session.id, active, captureId, busy, rejoin, ended]);

  function open(
    device?: string,
    automatic?: string,
    scope?: string,
    name?: string,
  ) {
    void act(async () => {
      shown.current = { connection: 0, frame: -1 };
      enter();
      setStatus(
        await api<Status>("/live/start", {
          method: "POST",
          body: JSON.stringify({
            activity_id: session.id,
            guarded: true,
            device_id: device,
            preview: !!device && !automatic,
            automatic,
            scope,
            name,
          }),
        }),
      );
    });
  }

  // Ask for the next picture only after showing the last one. A slow window
  // then skips frames and never falls behind the camera.
  useEffect(() => {
    if (!live || busy || !captureId) return;
    const controller = new AbortController();
    preview.current = controller;
    (async () => {
      while (!controller.signal.aborted) {
        if (frozen.current) {
          await new Promise((r) => setTimeout(r, 100));
          continue;
        }
        const request = new AbortController();
        const cancel = () => request.abort();
        controller.signal.addEventListener("abort", cancel);
        const timeout = window.setTimeout(cancel, 4000);
        try {
          const { connection, frame } = shown.current;
          const reply = await fetch(
            `/api/live/frame?connection=${connection}&after=${frame}`,
            {
              signal: request.signal,
              headers: { "X-Live-Capture": captureId },
            },
          );
          if (reply.status !== 200) {
            await new Promise((r) => setTimeout(r, 200));
            continue;
          }
          const data = await reply.blob();
          // Replacing an image source shows a blank frame in WebKit, the engine
          // of the Mac app. A canvas keeps the old picture until it is drawn over.
          const next = await createImageBitmap(data);
          const canvas = picture.current;
          if (controller.signal.aborted || frozen.current || !canvas) {
            next.close();
            continue;
          }
          const ctx = canvas.getContext("2d")!;
          ctx.drawImage(next, 0, 0, canvas.width, canvas.height);
          next.close();
          const boxes = reply.headers.get("X-Timed-Cars");
          if (boxes) drawBoxes(ctx, JSON.parse(boxes));
          shown.current = {
            connection: Number(reply.headers.get("X-Connection")),
            frame: Number(reply.headers.get("X-Frame")),
          };
        } catch {
          if (!controller.signal.aborted)
            await new Promise((r) => setTimeout(r, 300));
        } finally {
          window.clearTimeout(timeout);
          controller.signal.removeEventListener("abort", cancel);
        }
      }
    })();
    return () => {
      controller.abort();
      preview.current = null;
    };
  }, [live, busy, captureId]);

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
    setDrag(undefined);
    setError("");
    if (next === "cars") {
      // Hold this picture. Tracking starts here and catches up with the camera.
      frozen.current = true;
      const { connection, frame } = shown.current;
      void act(async () =>
        setFound(
          await command<Box[]>(
            `/live/find?connection=${connection}&frame=${frame}`,
          ),
        ),
      );
    }
  }

  function saveMarks(
    marks: { area: Point[]; finish: Point[] },
    overhead = false,
  ) {
    const query = new URLSearchParams();
    if (metric) query.set("track_id", metric.id);
    if (overhead) query.set("finish_space", "overhead");
    if (status?.run_id && marks.area.length >= 3 && marks.finish.length === 2)
      query.set("begin", "true");
    void act(async () => {
      setStatus(
        await command<Status>("/live/marks" + (query.size ? "?" + query : ""), {
          method: "PUT",
          body: JSON.stringify(marks),
        }),
      );
      enter();
    });
  }

  function startTiming() {
    void act(async () => {
      const { connection, frame } = shown.current;
      setStatus(
        await command<Status>("/live/cars", {
          method: "POST",
          body: JSON.stringify({
            connection,
            frame,
            cars: picks.map((pick, i) => ({ id: i + 1, ...pick })),
          }),
        }),
      );
      enter();
    });
  }

  function detectTrack() {
    void act(async () => {
      enter();
      const query = reuseFinish ? "" : "?reuse_finish=false";
      setStatus(
        await command<Status>("/live/track" + query, { method: "POST" }),
      );
    });
  }

  function chooseCar(token: string) {
    if (busy || mode) return;
    void act(async () => {
      await command(`/live/choose/${token}`, { method: "POST" });
    });
  }

  function record(previewId: string) {
    preview.current?.abort();
    void act(async () => {
      setStatus(
        await command<Status>("/live/record", {
          method: "POST",
          body: JSON.stringify({ preview_id: previewId }),
        }),
      );
    });
  }

  function stop(save: boolean) {
    if (
      !save &&
      status?.can_save &&
      !window.confirm(tr("Discard this recording?"))
    )
      return;
    // The server can retire the frame source before the save response arrives.
    preview.current?.abort();
    void act(async () => {
      setSaving(save);
      try {
        const result = await command<{ session: Activity }>("/live/stop", {
          method: "POST",
          body: JSON.stringify({ save }),
        });
        if (status?.run_id) setEnded(result.session);
        else done(result.session);
      } finally {
        setSaving(false);
      }
    });
  }

  function choose(bbox: Box) {
    setPicks((prev) => {
      const same = prev.filter((pick) => pick.bbox.join() !== bbox.join());
      if (same.length < prev.length) return same;
      if (prev.length >= 6) return prev;
      const old = status?.cars[prev.length]?.name;
      return [...prev, { name: old ?? "Car " + (prev.length + 1), bbox }];
    });
  }

  function at(e: PointerEvent<SVGSVGElement>): Point {
    const box = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number, high: number) => Math.min(high, Math.max(0, v));
    return [
      clamp(((e.clientX - box.left) / box.width) * 1280, 1280),
      clamp(((e.clientY - box.top) / box.height) * 720, 720),
    ];
  }

  function down(e: PointerEvent<SVGSVGElement>) {
    if (!mode || busy || !status || (mode === "finish" && metric)) return;
    const point = at(e);
    if (mode === "cars") {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDrag([point, point]);
    } else if (mode === "area") setPoints([...points, point]);
    else if (!points.length) setPoints([point]);
    else saveMarks({ area: status.area, finish: [points[0], point] });
  }

  function up() {
    if (!drag) return;
    const [a, b] = drag;
    setDrag(undefined);
    const box: Box = [
      Math.min(a[0], b[0]),
      Math.min(a[1], b[1]),
      Math.abs(a[0] - b[0]),
      Math.abs(a[1] - b[1]),
    ];
    if (box[2] >= 6 && box[3] >= 6) return choose(box);
    // A click picks the nearest moving object.
    const near = found
      .map((bbox) => ({
        bbox,
        distance: Math.hypot(
          bbox[0] + bbox[2] / 2 - b[0],
          bbox[1] + bbox[3] / 2 - b[1],
        ),
      }))
      .sort((m, n) => m.distance - n.distance)[0];
    if (near && near.distance < Math.max(30, near.bbox[2], near.bbox[3]))
      choose(near.bbox);
  }

  const address = (host: string) => `rtmp://${host}:${status?.port}/live`;
  const copy = (text: string) =>
    void navigator.clipboard
      ?.writeText(text)
      .then(() => setCopied(text))
      .catch(() => undefined);
  const hosts = status?.addresses.length ? status.addresses : ["—"];
  const copyRow = (text: string) => (
    <dd key={text}>
      <code translate="no">{text}</code>
      <button onClick={() => copy(text)}>
        <Copy size={14} />
        {copied === text ? "Copied" : "Copy"}
      </button>
    </dd>
  );
  const hint =
    mode === "area"
      ? "Click around the outside of the track, then choose Save area."
      : mode === "finish"
        ? "Click both ends of the finish line."
        : mode === "cars"
          ? "Click each car to time, or drag a box around it."
          : track || status?.selected_only
            ? ""
            : status?.preview_id
              ? "Preview only. Start recording to save a run."
              : status && live && !status.finish.length
                ? "Mark the track area and the finish line first."
                : status?.automatic
                  ? status.tracking
                    ? "Automatic timing saves as you drive."
                    : "Confirm the track area and finish line before starting."
                  : status && live && !status.tracking
                    ? "Let the cars drive a lap, then choose Select cars."
                    : "";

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
  const previewOnly =
    !!previewId || (status.automatic && !status.tracking && !status.error);
  const capture = (
    <section className="liveCamera" aria-label="Live camera">
      <div className="liveBar">
        <span
          className={
            "liveState " + (previewOnly && live ? "preview" : status.state)
          }
        >
          <Radio size={16} />
          <b>
            {reviewing && !saving
              ? "Review track match"
              : captureLabel(status, saving)}
          </b>
        </span>
        {status.device && (
          <span translate="no" className="cameraName">
            {status.device}
          </span>
        )}
        {live && (
          <small>
            {!status.run_id && (
              <>
                <span>{Math.round(status.fps ?? 0)}</span> fps ·{" "}
              </>
            )}
            <time>{seconds(status.seconds, 0)}</time> s
          </small>
        )}
        {status.run_id && (
          <>
            <b>{status.scope === "all" ? "All cars" : "Selected cars only"}</b>
            {status.recording_video && <strong>Recording video</strong>}
            <small translate="no">
              {status.engine} · {status.processed_fps ?? "—"} fps
            </small>
            {(status.delay ?? 0) > 1 ? (
              <small className="liveWarn" role="status">
                Camera frames delayed
              </small>
            ) : (
              status.processed_fps != null &&
              status.processed_fps < 10 && (
                <small className="liveWarn" role="status">
                  Low frame rate. Timing may be inaccurate.
                </small>
              )
            )}
          </>
        )}
        {status.behind > 1 && (
          <small className="liveWarn">
            <span>Catching up</span> <b>{seconds(status.behind, 1)}</b> s
          </small>
        )}
        <div className="push" />
        {previewId ? (
          <>
            <button disabled={busy} onClick={() => stop(false)}>
              Close
            </button>
            <button
              className="cta"
              disabled={busy || !live || !!mode || scanning}
              onClick={() => record(previewId)}
            >
              Start recording
            </button>
          </>
        ) : status.automatic ? (
          <button className="cta" disabled={busy} onClick={() => stop(true)}>
            <Square size={14} />{" "}
            {status.run_id
              ? "End run"
              : status.tracking
                ? "End automatic timing"
                : "Close"}
          </button>
        ) : (
          <>
            <button disabled={busy} onClick={() => stop(false)}>
              {status.can_save || live ? "Discard" : "Close"}
            </button>
            <button
              className="cta"
              disabled={busy || !status.can_save}
              onClick={() => stop(true)}
            >
              <Square size={14} /> Stop and save run
            </button>
          </>
        )}
      </div>
      {retrying && <p role="status">Camera service unavailable. Retrying…</p>}
      {status.setup_warning && (
        <p className="banner warn" role="status">
          {status.setup_warning}
        </p>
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
        !status.finish.length &&
        !obscured &&
        reuseFinish &&
        !status.tracking &&
        !mode && (
          <TrackMatch
            key={metric.id + "/" + JSON.stringify(status.area)}
            url={"/live/matches/" + metric.id}
            captureId={status.capture_id}
            onReview={setReviewing}
            disabled={busy}
          />
        )}
      {live && !mode && (
        <div className="liveGuide">
          {status.phase === "preview" && (
            <strong>
              Secure the camera and keep the whole track in view. Start
              detection when ready.
            </strong>
          )}
          {obscured && (
            <strong role="status">
              View obstructed. Clear the camera view to resume timing.
            </strong>
          )}
          {warming && <strong role="status">Keep the camera still.</strong>}
          {status.run_id &&
            status.tracking &&
            !obscured &&
            !warming &&
            status.scope === "all" && (
              <strong>
                {status.cars.length
                  ? "Automatic timing saves as you drive."
                  : "Waiting for moving cars…"}
              </strong>
            )}
          {!status.tracking && !scanning && (
            <button
              className={metric ? "" : "cta"}
              disabled={busy}
              onClick={detectTrack}
            >
              <ScanSearch size={17} />
              {track ? "Detect track again" : "Start track detection"}
            </button>
          )}
          {status.has_saved_finish && !status.tracking && !scanning && (
            <label>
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
              Track lost or changed. Timing stopped. Detect again or mark the
              track manually.
            </span>
          )}
          {track?.state === "missing" && (
            <span className="liveWarn" role="status">
              No reliable tile grid found. Adjust the camera or mark the track
              manually.
            </span>
          )}
          {metric && !reviewing && !obscured && !status.tracking && (
            <span role="status">
              {!status.area.length
                ? "Grid found. Mark the track area in the camera picture."
                : !status.finish.length
                  ? "Check the outline and mark the finish line on the overhead map."
                  : previewId
                    ? "Start recording when ready."
                    : status.automatic
                      ? "Check the marks, then find cars."
                      : "Select cars to start timing."}
            </span>
          )}
          {status.selected_only && status.tracking && !obscured && !warming && (
            <>
              {status.selection === "expired" && (
                <span role="alert" className="liveWarn">
                  Selection expired. Click the car again when it is visible.
                </span>
              )}
              <strong role="status">
                {status.selection === "pending"
                  ? "Confirming car…"
                  : choices.length
                    ? "Click a car to start timing it."
                    : status.cars.length
                      ? "Timing selected cars only."
                      : "Waiting for moving cars…"}
              </strong>
              {choices.map(({ token }, i) => (
                <button
                  key={token}
                  disabled={busy || status.selection === "pending"}
                  onClick={() => chooseCar(token)}
                >
                  <span>Time car</span>
                  <span translate="no">{i + 1}</span>
                </button>
              ))}
            </>
          )}
        </div>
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
                <svg
                  viewBox={`0 0 ${status.width} ${status.height}`}
                  className={mode ? "marking" : ""}
                  onPointerDown={down}
                  onPointerMove={(e) => {
                    if (drag) setDrag([drag[0], at(e)]);
                  }}
                  onPointerUp={up}
                >
                  <polygon
                    className="liveArea"
                    points={path(mode === "area" ? points : status.area)}
                  />
                  {!mode &&
                    choices.map((item, index) => (
                      <Candidate
                        key={item.token}
                        item={item}
                        index={index}
                        choose={chooseCar}
                      />
                    ))}
                  {mode !== "finish" && status.finish.length === 2 && (
                    <polyline
                      className="liveFinish"
                      points={path(status.finish)}
                    />
                  )}
                  {points.map(([x, y], i) => (
                    <circle key={i} cx={x} cy={y} r={5} className="livePoint" />
                  ))}
                  {mode === "cars" ? (
                    <>
                      {found.map(([x, y, w, h], i) => (
                        <rect
                          key={i}
                          className="liveFound"
                          x={x - 4}
                          y={y - 4}
                          width={w + 8}
                          height={h + 8}
                        />
                      ))}
                      {picks.map(({ bbox: [x, y, w, h] }, i) => (
                        <rect
                          key={i}
                          className="liveCar"
                          stroke={colors[i % colors.length]}
                          x={x - 4}
                          y={y - 4}
                          width={w + 8}
                          height={h + 8}
                        />
                      ))}
                      {drag && (
                        <rect
                          className="liveFound"
                          x={Math.min(drag[0][0], drag[1][0])}
                          y={Math.min(drag[0][1], drag[1][1])}
                          width={Math.abs(drag[0][0] - drag[1][0])}
                          height={Math.abs(drag[0][1] - drag[1][1])}
                        />
                      )}
                    </>
                  ) : status.run_id ? null : (
                    status.cars.map((car, i) => {
                      if (!car.position) return null;
                      const [x, y, w, h] = car.position.bbox;
                      return (
                        <g key={car.id}>
                          <rect
                            className={
                              "liveCar" +
                              (car.position.observed ? "" : " guessed")
                            }
                            stroke={colors[i % colors.length]}
                            x={x - 4}
                            y={y - 4}
                            width={w + 8}
                            height={h + 8}
                          />
                          <text
                            x={x}
                            y={y - 10}
                            fill={colors[i % colors.length]}
                            {...{ translate: "no" }}
                          >
                            {car.name}
                          </text>
                        </g>
                      );
                    })
                  )}
                </svg>
              </div>
              <div className="liveTools">
                <button
                  disabled={
                    busy ||
                    scanning ||
                    reviewing ||
                    (status.automatic && status.tracking)
                  }
                  className={metric && !status.area.length ? "cta" : ""}
                  aria-pressed={mode === "area"}
                  onClick={() => enter(mode === "area" ? undefined : "area")}
                >
                  <Spline size={16} /> Track area
                </button>
                {!metric && (
                  <button
                    disabled={
                      busy || scanning || (status.automatic && status.tracking)
                    }
                    aria-pressed={mode === "finish"}
                    onClick={() =>
                      enter(mode === "finish" ? undefined : "finish")
                    }
                  >
                    <Flag size={16} /> Finish line
                  </button>
                )}
                {previewId ? null : status.automatic ? (
                  !status.run_id &&
                  !status.tracking &&
                  !mode && (
                    <button
                      className="cta"
                      disabled={
                        busy ||
                        scanning ||
                        status.area.length < 3 ||
                        status.finish.length !== 2
                      }
                      onClick={() =>
                        void act(async () =>
                          setStatus(
                            await command<Status>(
                              "/live/arm?selected_only=true",
                              {
                                method: "POST",
                              },
                            ),
                          ),
                        )
                      }
                    >
                      <Radio size={16} /> Find cars
                    </button>
                  )
                ) : (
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
                    disabled={busy || !picks.length}
                    onClick={startTiming}
                  >
                    Start timing
                  </button>
                )}
                {hint && <small>{hint}</small>}
              </div>
            </>
          ) : status.device ? (
            <div className="liveConnect" role="status">
              {status.automatic
                ? "Waiting for the first frame…"
                : status.error
                  ? status.can_save
                    ? "Save the video before leaving."
                    : "Close and choose a camera again."
                  : "Waiting for the first frame…"}
            </div>
          ) : (
            <div className="liveConnect">
              <h2>Connect a phone</h2>
              <ol>
                <li>Connect the phone and this computer to the same Wi-Fi.</li>
                <li>
                  Open an RTMP camera app on the iPhone or Android phone and
                  enter this address and key.
                </li>
                <li>
                  Choose 1080p at 60 fps. Lock focus and exposure. Mount the
                  phone sideways and start streaming.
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
                  A connection used the wrong stream key. Check the key in the
                  camera app.
                </p>
              )}
              {!status.automatic && status.recordings > 0 && (
                <p role="status">
                  The phone disconnected. Its video so far is kept. Stream again
                  to continue, or stop to save it.
                </p>
              )}
            </div>
          )}
        </div>
        <div className="liveBoard">
          {metric && live && (
            <LiveMetric
              key={metric.id + "/" + (mode ?? "") + "/" + status.tracking}
              track={metric}
              busy={busy}
              setFinish={
                !mode &&
                !reviewing &&
                !obscured &&
                !status.tracking &&
                (!status.run_id || status.area.length >= 3)
                  ? (finish) => saveMarks({ area: status.area, finish }, true)
                  : undefined
              }
              choices={choices}
              choose={chooseCar}
              cars={status.cars.map(({ id }, i) => ({
                id,
                color: colors[i % colors.length],
              }))}
            />
          )}
          {status.automatic && (
            <b>
              {status.storage === "data"
                ? "Automatic · data only"
                : status.storage === "activity"
                  ? "Automatic · driving clips"
                  : "Automatic · continuous video"}
            </b>
          )}
          {status.run_id ? null : mode === "cars" && picks.length > 0 ? (
            picks.map((pick, i) => (
              <label key={i}>
                <i style={{ background: colors[i % colors.length] }} />
                <input
                  aria-label="Car name"
                  maxLength={40}
                  value={pick.name}
                  onChange={(e) =>
                    setPicks(
                      picks.map((p, j) =>
                        j === i ? { ...p, name: e.target.value } : p,
                      ),
                    )
                  }
                />
              </label>
            ))
          ) : status.cars.length ? (
            status.cars.map((car, i) => (
              <article key={car.id}>
                <h3>
                  <i style={{ background: colors[i % colors.length] }} />
                  <span translate="no">{car.name}</span>
                  <small>
                    <span>{car.count ?? car.laps.length}</span> laps
                  </small>
                </h3>
                {car.review && (
                  <small className="liveWarn">Check identity</small>
                )}
                <strong className="liveLast">
                  {seconds(car.laps.at(-1)?.time)}
                </strong>
                <dl>
                  <div>
                    <dt>Current lap</dt>
                    <dd>{seconds(car.current, 1)}</dd>
                  </div>
                  <div>
                    <dt>Best lap</dt>
                    <dd className="liveBest">{seconds(car.best)}</dd>
                  </div>
                </dl>
                <ol reversed>
                  {car.laps
                    .slice(-8)
                    .reverse()
                    .map((lap) => (
                      <li key={lap.number} value={lap.number}>
                        <span>{lap.number}</span>
                        <b className={lap.time === car.best ? "liveBest" : ""}>
                          {lap.estimated && "≈ "}
                          {seconds(lap.time)}
                        </b>
                      </li>
                    ))}
                </ol>
              </article>
            ))
          ) : track || status.selected_only ? null : (
            <p>
              {status.automatic
                ? status.tracking
                  ? "Waiting for cars…"
                  : "Confirm the track area and finish line before starting."
                : previewId
                  ? "You can check the camera angle and mark the track without recording."
                  : "Lap times appear here once cars are selected."}
            </p>
          )}
          <small>
            {previewId
              ? "Stop and save after at least two seconds of recording to create a run."
              : status.automatic
                ? "Practice timing is experimental. Check car identities after close passes."
                : "Live times are provisional. Track the saved run for final results."}
          </small>
        </div>
      </div>
    </section>
  );
  if (!status.run_id) return capture;
  return (
    <RunWorkbench
      key={status.run_id}
      base={`/practice/${session.id}/runs/${status.run_id}`}
      title={status.run_name ?? session.name}
      setup={!ended && !status.has_timed}
      paused={obscured || !status.tracking || !live || warming}
      cars={ended ? undefined : status.cars}
      back={ended ? () => done(ended) : undefined}
    >
      {!ended && capture}
    </RunWorkbench>
  );
}
