import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Upload,
  Crosshair,
  Ruler,
  Flag,
  Play,
  Pause,
  ChevronLeft,
  ChevronRight,
  Download,
  LogOut,
  Plus,
  Trash2,
  Undo2,
  Check,
  LoaderCircle,
  X,
  ArrowUpRight,
  Map,
  Film,
  Activity,
} from "lucide-react";
import "./style.css";
import type { Point, Car, Cal, Video, Result, Job, Library } from "../types";
import { api } from "../api";
import { SpeedChart, TrackMap } from "./Charts";
const colors = [
  "#b4f077",
  "#61ced8",
  "#f6b877",
  "#c5adff",
  "#f28bac",
  "#ffd96f",
];
const num = (n: number | null | undefined, d = 1) =>
  n == null ? "—" : n.toFixed(d);
function App() {
  const [user, setUser] = useState<string | null>(null),
    [authReady, setAuthReady] = useState(false);
  const [loginName, setLoginName] = useState(""),
    [password, setPassword] = useState("");
  const [library, setLibrary] = useState<Library>([]),
    [video, setVideo] = useState<Video | null>(null);
  const [frame, setFrame] = useState(0),
    [display, setDisplay] = useState<{ url: string; frame: number } | null>(
      null,
    ),
    [playing, setPlaying] = useState(false);
  const [tool, setTool] = useState<"select" | "scale" | "finish">("select");
  const [cars, setCars] = useState<Car[]>([]),
    [active, setActive] = useState(0),
    [selectionFrame, setSelectionFrame] = useState(0);
  const [boxW, setBoxW] = useState(40),
    [boxH, setBoxH] = useState(28);
  const [points, setPoints] = useState<Point[]>([]),
    [finish, setFinish] = useState<Point[]>([]),
    [width, setWidth] = useState(0.5),
    [height, setHeight] = useState(0.5),
    [dirty, setDirty] = useState(false);
  const [result, setResult] = useState<Result | null>(null),
    [job, setJob] = useState<Job | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [note, setNote] = useState("");
  const [view, setView] = useState<"speed" | "map" | "laps">("speed"),
    [lap, setLap] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null),
    selectionEpoch = useRef(0);
  const running = !!job && ["queued", "running"].includes(job.status),
    locked = busy || running;
  const focused = result?.cars.find((c) => c.id === active) || result?.cars[0];
  const shownFrame = display?.frame ?? frame,
    current = focused?.samples.find((s) => s.frame === shownFrame);
  const lapRange = focused?.laps.find((l) => l.lap_number === lap);
  const samples = (focused?.samples || []).filter(
    (s) =>
      !lapRange ||
      (s.frame >= lapRange.start_frame && s.frame <= lapRange.end_frame),
  );
  const refreshLibrary = () => api<Library>("/videos").then(setLibrary);
  async function action(fn: () => Promise<void>) {
    setError("");
    setBusy(true);
    try {
      await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    api<{ username: string }>("/me")
      .then((r) => setUser(r.username))
      .catch(() => {})
      .finally(() => setAuthReady(true));
  }, []);
  useEffect(() => {
    if (user) refreshLibrary().catch((e) => setError(e.message));
  }, [user]);
  useEffect(() => {
    if (!video) {
      setDisplay(null);
      return;
    }
    let cancelled = false;
    const url = `/api/videos/${video.id}/frames/${frame}`,
      image = new Image();
    image.onload = () => {
      if (!cancelled) setDisplay({ url, frame });
    };
    image.onerror = () => {
      if (!cancelled) {
        setError("Could not load this frame. Try a different recording.");
        setPlaying(false);
      }
    };
    image.src = url;
    return () => {
      cancelled = true;
    };
  }, [video?.id, frame]);
  useEffect(() => {
    if (!playing || !video || display?.frame !== frame) return;
    const timer = window.setTimeout(
      () =>
        setFrame((f) => {
          const next = f + Math.max(1, Math.round(video.fps / 10));
          if (next >= video.frames - 1) {
            setPlaying(false);
            return video.frames - 1;
          }
          return next;
        }),
      100,
    );
    return () => clearTimeout(timer);
  }, [playing, video, display?.frame, frame]);
  useEffect(() => {
    if (!running || !job) return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const updated = await api<Job>("/jobs/" + job.id);
        if (cancelled) return;
        if (updated.status === "done") {
          const value = await api<Result>(`/videos/${job.video_id}/results`);
          if (cancelled) return;
          setResult(value);
          setFrame(value.start_frame);
          setLap(0);
          setNote(
            "Tracking complete. Scrub the timeline to inspect identity and occlusions.",
          );
        }
        setJob(updated);
        if (updated.status === "error") setError(updated.message);
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
    }, 600);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [job?.id, running]);
  async function openVideo(id: string) {
    const epoch = ++selectionEpoch.current;
    setPlaying(false);
    setDisplay(null);
    const next = await api<Video>("/videos/" + id);
    if (epoch !== selectionEpoch.current) return;
    setVideo(next);
    setFrame(0);
    setCars([]);
    setActive(0);
    setResult(null);
    setJob(null);
    setLap(0);
    setSelectionFrame(0);
    setTool("select");
    setDirty(false);
    setNote("Click the centre of a car to select it.");
    setPoints(next.calibration?.points || []);
    setFinish(next.calibration?.finish || []);
    setWidth(next.calibration?.width ?? 0.5);
    setHeight(next.calibration?.height ?? 0.5);
    const response = await fetch(`/api/videos/${id}/results`);
    if (epoch !== selectionEpoch.current) return;
    if (response.ok) {
      const value: Result = await response.json();
      setResult(value);
      setActive(value.cars[0]?.id || 0);
      setNote(
        "Previous analysis restored. Select a car to run a new experiment.",
      );
    } else if (response.status !== 404)
      throw new Error("Could not restore previous analysis.");
    const activeJobs = await api<Job[]>("/jobs");
    if (epoch === selectionEpoch.current)
      setJob(activeJobs.find((j) => j.video_id === id) ?? null);
  }
  function onCanvas(e: React.MouseEvent<SVGSVGElement>) {
    if (!video || locked || playing || shownFrame !== frame) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.min(
        video.width - 1,
        Math.max(0, ((e.clientX - rect.left) / rect.width) * video.width),
      ),
      y = Math.min(
        video.height - 1,
        Math.max(0, ((e.clientY - rect.top) / rect.height) * video.height),
      );
    if (tool === "scale") {
      setPoints((p) => (p.length < 4 ? [...p, [x, y]] : [[x, y]]));
      setDirty(true);
      return;
    }
    if (tool === "finish") {
      setFinish((p) => (p.length < 2 ? [...p, [x, y]] : [[x, y]]));
      setDirty(true);
      return;
    }
    const existing = frame === selectionFrame ? cars : [],
      replacing = existing.find((c) => c.id === active);
    if (!replacing && existing.length >= 6) {
      setError("This workspace supports up to six selected cars.");
      return;
    }
    const id = replacing?.id ?? Math.max(0, ...existing.map((c) => c.id)) + 1,
      w = Math.min(boxW, video.width),
      h = Math.min(boxH, video.height);
    const car: Car = {
      id,
      name: replacing?.name ?? `Car ${String(id).padStart(2, "0")}`,
      bbox: [
        Math.min(Math.max(0, x - w / 2), video.width - w),
        Math.min(Math.max(0, y - h / 2), video.height - h),
        w,
        h,
      ],
    };
    setCars([...existing.filter((c) => c.id !== id), car]);
    setActive(id);
    setSelectionFrame(frame);
    setNote(
      `Selection on frame ${frame}. Adjust the box to fit the car before tracking.`,
    );
  }
  async function saveCal() {
    if (!video) return;
    const cal = await api<Cal>(`/videos/${video.id}/calibration`, {
      method: "PUT",
      body: JSON.stringify({ points, width, height, finish }),
    });
    setVideo({ ...video, calibration: cal });
    setDirty(false);
    setLap(0);
    if (result) setResult(await api<Result>(`/videos/${video.id}/results`));
    setNote("Calibration saved for this recording.");
  }
  function resizeBox(w: number, h: number) {
    setBoxW(w);
    setBoxH(h);
    if (!video) return;
    setCars((cs) =>
      cs.map((c) => {
        if (c.id !== active) return c;
        const nw = Math.min(w, video.width),
          nh = Math.min(h, video.height);
        return {
          ...c,
          bbox: [
            Math.min(
              Math.max(0, c.bbox[0] + c.bbox[2] / 2 - nw / 2),
              video.width - nw,
            ),
            Math.min(
              Math.max(0, c.bbox[1] + c.bbox[3] / 2 - nh / 2),
              video.height - nh,
            ),
            nw,
            nh,
          ],
        };
      }),
    );
  }
  const metric = (title: string, value: string, unit: string) => (
    <div className="metric">
      <span>{title}</span>
      <div>
        {value}
        <small>{unit}</small>
      </div>
    </div>
  );
  if (!authReady)
    return (
      <div className="loading">
        <LoaderCircle className="spin" /> Opening studio…
      </div>
    );
  if (!user)
    return (
      <div className="login">
        <div className="login-story">
          <div className="wordmark">
            RC<span>/</span> TRACK STUDIO
          </div>
          <div className="eyebrow">THE TRACK TELLS A STORY</div>
          <h1>
            Find your line.
            <br />
            <em>Make it faster.</em>
          </h1>
          <p>
            Turn a race recording into a clear view of your car’s path, pace and
            consistency.
          </p>
          <div className="track-art">
            <svg viewBox="0 0 600 230">
              <path d="M100 160 C-50 50 230 -10 300 100 S660 200 520 40 S420 250 200 180 S70 110 100 160Z" />
            </svg>
          </div>
          <span className="login-foot">
            A workspace built for small cars and big improvements.
          </span>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            action(async () => {
              const r = await api<{ username: string }>("/login", {
                method: "POST",
                body: JSON.stringify({ username: loginName, password }),
              });
              setPassword("");
              setUser(r.username);
            });
          }}
        >
          <span className="eyebrow">WELCOME BACK</span>
          <h2>Your next session.</h2>
          <p>Sign in with your existing Track Analyzer account.</p>
          <label>
            Username
            <input
              autoComplete="username"
              value={loginName}
              onChange={(e) => setLoginName(e.target.value)}
              required
            />
          </label>
          <label>
            Password
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </label>
          {error && (
            <div role="alert" className="error">
              {error}
            </div>
          )}
          <button className="primary" disabled={busy}>
            {busy ? <LoaderCircle className="spin" /> : <ArrowUpRight />}Open
            studio
          </button>
          <small>Your videos and analysis stay on this computer.</small>
        </form>
      </div>
    );
  return (
    <div className="studio">
      <aside className="sidebar">
        <div className="wordmark">
          RC<span>/</span>
          <div>
            TRACK
            <br />
            STUDIO
          </div>
        </div>
        <div className="eyebrow side-label">WORKSPACE</div>
        <button className="side-current">
          <Film size={17} /> Session analysis <span>01</span>
        </button>
        <div className="side-title">
          RECORDINGS{" "}
          <button
            title="Upload recording"
            disabled={locked}
            onClick={() => fileInput.current?.click()}
          >
            <Plus size={17} />
          </button>
        </div>
        <div className="recordings">
          {library.map((v) => (
            <button
              key={v.id}
              className={video?.id === v.id ? "recording active" : "recording"}
              disabled={locked}
              onClick={() => action(() => openVideo(v.id))}
            >
              <Film size={15} />
              <div>
                <strong>{v.name}</strong>
                <small>{num(v.size / 1024 ** 2)} MB</small>
              </div>
            </button>
          ))}
          {!library.length && (
            <p className="muted">Your recordings will appear here.</p>
          )}
        </div>
        <div className="side-title">
          SELECTED CARS{" "}
          <button
            title="Add a car"
            disabled={!video || locked}
            onClick={() => {
              setActive(0);
              setTool("select");
              setPlaying(false);
              setNote("Click another car on the same selection frame.");
              if (cars.length) setFrame(selectionFrame);
            }}
          >
            <Plus size={17} />
          </button>
        </div>
        <div className="cars">
          {(cars.length ? cars : result?.cars || []).map((c) => (
            <div
              key={c.id}
              className={`car ${active === c.id ? "active" : ""}`}
            >
              <button
                onClick={() => {
                  setActive(c.id);
                  setLap(0);
                  const b = c.bbox;
                  if (b) {
                    setBoxW(b[2]);
                    setBoxH(b[3]);
                  }
                }}
              >
                <i style={{ background: colors[(c.id - 1) % 6] }} />
                {c.name}
              </button>
              {cars.includes(c) && (
                <button
                  title={`Remove ${c.name}`}
                  disabled={locked}
                  onClick={() =>
                    setCars((cs) => cs.filter((x) => x.id !== c.id))
                  }
                >
                  <X size={13} />
                </button>
              )}
            </div>
          ))}
          {!cars.length && !result && (
            <p className="muted">Select a car in the video to begin.</p>
          )}
        </div>
        <div className="sidebar-bottom">
          <span className="local-dot" />
          LOCAL WORKSPACE
          <div className="account">
            <div className="avatar">{user[0].toUpperCase()}</div>
            <span>{user}</span>
            <button
              title="Sign out"
              disabled={locked}
              onClick={() =>
                action(async () => {
                  await api("/logout", { method: "POST" });
                  setUser(null);
                  setVideo(null);
                  setResult(null);
                  setCars([]);
                  setPlaying(false);
                })
              }
            >
              <LogOut size={16} />
            </button>
          </div>
        </div>
      </aside>
      <main>
        <header>
          <div>
            <div className="eyebrow">SESSION / ANALYSIS</div>
            <h1>{video ? video.name : "A better view of every lap."}</h1>
          </div>
          <button
            className="outline"
            disabled={locked}
            onClick={() => fileInput.current?.click()}
          >
            <Upload size={15} />
            Import video
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".mp4,.mov,.avi,.mkv,.webm"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file)
                action(async () => {
                  const body = new FormData();
                  body.append("file", file);
                  const uploaded = await api<Video>("/videos", {
                    method: "POST",
                    body,
                  });
                  await refreshLibrary();
                  await openVideo(uploaded.id);
                });
              e.target.value = "";
            }}
          />
        </header>
        {error && (
          <div role="alert" className="error banner">
            {error}
            <button title="Dismiss error" onClick={() => setError("")}>
              <X size={16} />
            </button>
          </div>
        )}
        <div className="mobile-controls">
          <select
            aria-label="Recording library"
            disabled={locked}
            value={video?.id || ""}
            onChange={(e) => {
              if (e.target.value) action(() => openVideo(e.target.value));
            }}
          >
            <option value="">Choose recording</option>
            {library.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name}
              </option>
            ))}
          </select>
          <select
            aria-label="Selected car"
            value={active}
            onChange={(e) => {
              setActive(+e.target.value);
              setLap(0);
            }}
          >
            <option value={0}>New car</option>
            {(cars.length ? cars : result?.cars || []).map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>
        <section className="metrics">
          {metric("RECORDING", video ? num(video.duration) : "—", "sec")}
          {metric("TOP SPEED", num(focused?.stats.top_speed), "km/h")}
          {metric("AVERAGE SPEED", num(focused?.stats.average_speed), "km/h")}
          {metric(
            "OBSERVED FRAMES",
            focused ? num(focused.stats.observed_fraction * 100, 0) : "—",
            "%",
          )}
        </section>
        <div className="editor">
          <section className="viewer">
            <div className="panel-head">
              <span>
                <span className="live-dot" />
                TRACK VIEW
              </span>
              <div>
                {video && (
                  <span className="badge">
                    {video.width} × {video.height} · {num(video.fps)} fps
                  </span>
                )}
                <span className="badge">
                  {current
                    ? current.observed
                      ? "Observed"
                      : current.state === "candidate"
                        ? "Confirming"
                        : "Predicted"
                    : "Selection"}
                </span>
              </div>
            </div>
            {video ? (
              <div className="canvas-wrap">
                <svg
                  role="img"
                  aria-label="Video canvas: click to select cars or reference points"
                  viewBox={`0 0 ${video.width} ${video.height}`}
                  style={{ aspectRatio: `${video.width}/${video.height}` }}
                  onClick={onCanvas}
                >
                  {display && (
                    <image
                      href={display.url}
                      width={video.width}
                      height={video.height}
                    />
                  )}
                  {result?.cars.map((c) => {
                    const s = c.samples.find((s) => s.frame === shownFrame);
                    const recent = c.samples.filter(
                      (s) => s.frame <= shownFrame && s.frame > shownFrame - 90,
                    );
                    return (
                      <g
                        key={c.id}
                        stroke={colors[(c.id - 1) % 6]}
                        fill="none"
                        strokeWidth={Math.max(2, video.width / 700)}
                      >
                        <polyline
                          opacity=".65"
                          points={recent.map((r) => `${r.x},${r.y}`).join(" ")}
                          strokeDasharray="5 3"
                        />
                        {s && (
                          <>
                            <rect
                              x={s.bbox[0]}
                              y={s.bbox[1]}
                              width={s.bbox[2]}
                              height={s.bbox[3]}
                              strokeDasharray={s.observed ? undefined : "6 4"}
                            />
                            <circle cx={s.x} cy={s.y} r={3} />
                            <text
                              x={s.x + 10}
                              y={s.y - 12}
                              stroke="none"
                              fill={colors[(c.id - 1) % 6]}
                              fontSize={Math.max(14, video.width / 80)}
                            >
                              {c.name} · {s.state}
                            </text>
                          </>
                        )}
                      </g>
                    );
                  })}
                  {shownFrame === selectionFrame &&
                    cars.map((c) => (
                      <g
                        key={c.id}
                        fill="none"
                        stroke={colors[(c.id - 1) % 6]}
                        strokeWidth={3}
                      >
                        <rect
                          x={c.bbox[0]}
                          y={c.bbox[1]}
                          width={c.bbox[2]}
                          height={c.bbox[3]}
                        />
                        <text
                          x={c.bbox[0]}
                          y={c.bbox[1] - 8}
                          fill={colors[(c.id - 1) % 6]}
                          stroke="none"
                          fontSize={Math.max(15, video.width / 75)}
                        >
                          {c.name}
                        </text>
                      </g>
                    ))}
                  <polyline
                    points={
                      points.map((p) => p.join(",")).join(" ") +
                      (points.length === 4 ? ` ${points[0].join(",")}` : "")
                    }
                    fill="none"
                    stroke="#61ced8"
                    strokeWidth={3}
                  />
                  {points.map((p, i) => (
                    <g key={i}>
                      <circle
                        cx={p[0]}
                        cy={p[1]}
                        r={Math.max(5, video.width / 250)}
                        fill="#61ced8"
                      />
                      <text
                        x={p[0] + 10}
                        y={p[1] - 10}
                        fill="#61ced8"
                        fontSize={Math.max(16, video.width / 70)}
                      >
                        {["TL", "TR", "BR", "BL"][i]}
                      </text>
                    </g>
                  ))}
                  <polyline
                    points={finish.map((p) => p.join(",")).join(" ")}
                    stroke="#f6b877"
                    strokeWidth={4}
                    fill="none"
                  />
                  {finish.map((p, i) => (
                    <circle key={i} cx={p[0]} cy={p[1]} r={7} fill="#f6b877" />
                  ))}
                </svg>
                {!display && (
                  <div className="frame-loading">
                    <LoaderCircle className="spin" />
                    Loading frame
                  </div>
                )}
              </div>
            ) : (
              <div className="empty-canvas">
                <div className="empty-icon">
                  <Crosshair size={36} />
                </div>
                <h2>It starts with a recording.</h2>
                <p>
                  Import a track video or choose one from your library.
                  <br />
                  Then click the car you want to follow.
                </p>
                <button
                  className="primary"
                  disabled={locked}
                  onClick={() => fileInput.current?.click()}
                >
                  <Plus size={16} />
                  Import your first video
                </button>
                <small>MP4, MOV, AVI, MKV, WebM · up to 512 MB</small>
              </div>
            )}
            <div className="timeline">
              <button
                title={playing ? "Pause" : "Play"}
                disabled={!video}
                onClick={() => {
                  if (video && frame >= video.frames - 1) setFrame(0);
                  setPlaying(!playing);
                }}
              >
                {playing ? <Pause size={17} /> : <Play size={17} />}
              </button>
              <button
                title="Previous frame"
                disabled={!video || frame === 0}
                onClick={() => {
                  setPlaying(false);
                  setFrame((f) => Math.max(0, f - 1));
                }}
              >
                <ChevronLeft size={16} />
              </button>
              <input
                aria-label="Frame timeline"
                type="range"
                min={0}
                max={video ? video.frames - 1 : 0}
                value={frame}
                disabled={!video}
                onChange={(e) => {
                  setPlaying(false);
                  setFrame(+e.target.value);
                }}
              />
              <button
                title="Next frame"
                disabled={!video || frame === (video?.frames ?? 1) - 1}
                onClick={() => {
                  setPlaying(false);
                  setFrame((f) => Math.min((video?.frames ?? 1) - 1, f + 1));
                }}
              >
                <ChevronRight size={16} />
              </button>
              <span>
                {num(video ? shownFrame / video.fps : 0, 2)} /{" "}
                {num(video?.duration ?? 0, 2)} s
              </span>
            </div>
            <div className="viewer-foot">
              <span>
                FRAME {shownFrame} {video && `/ ${video.frames - 1}`}
              </span>
              <span>
                Dashed box = estimated position · playback preview 10 fps
              </span>
            </div>
          </section>
          <aside className="tools">
            <div className="panel-head">SESSION TOOLS</div>
            <div className="tool-tabs">
              {(
                [
                  ["select", Crosshair, "Select car"],
                  ["scale", Ruler, "Scale"],
                  ["finish", Flag, "Finish"],
                ] as const
              ).map(([key, Icon, label]) => (
                <button
                  key={key}
                  className={tool === key ? "selected" : ""}
                  disabled={locked}
                  onClick={() => {
                    setTool(key);
                    setPlaying(false);
                  }}
                >
                  <Icon size={18} />
                  {label}
                </button>
              ))}
            </div>
            {tool === "select" ? (
              <>
                <span className="step-label">01 / CHOOSE YOUR CAR</span>
                <h3>Lock onto the action.</h3>
                <p>
                  Pause on a clear frame and click the centre of your car. Fit
                  the selection box around its body.
                </p>
                <label>
                  Box width <span>{num(boxW, 0)} px</span>
                  <input
                    type="range"
                    min={8}
                    max={250}
                    value={boxW}
                    disabled={locked}
                    onChange={(e) => resizeBox(+e.target.value, boxH)}
                  />
                </label>
                <label>
                  Box height <span>{num(boxH, 0)} px</span>
                  <input
                    type="range"
                    min={8}
                    max={160}
                    value={boxH}
                    disabled={locked}
                    onChange={(e) => resizeBox(boxW, +e.target.value)}
                  />
                </label>
                <button
                  className="text-button"
                  disabled={!cars.length || locked}
                  onClick={() => {
                    setCars([]);
                    setActive(0);
                  }}
                >
                  <Trash2 size={14} />
                  Clear selection
                </button>
                <div className="tool-note">
                  <Check size={15} />
                  <div>
                    Hybrid tracking
                    <small>
                      Local tracking with motion-based recovery. Similar cars
                      can still swap identity during crossings.
                    </small>
                  </div>
                </div>
              </>
            ) : (
              <>
                <span className="step-label">
                  {tool === "scale"
                    ? "02 / MEASURE THE TRACK"
                    : "03 / COUNT YOUR LAPS"}
                </span>
                <h3>
                  {tool === "scale"
                    ? "From pixels to pace."
                    : "Mark the finish."}
                </h3>
                <p>
                  {tool === "scale"
                    ? "Click a measured rectangle: top-left, top-right, bottom-right, bottom-left. Recalibrate when the camera moves."
                    : "Click two ends of the start/finish line. Lap timing uses measured trajectory segments; occluded crossings are excluded."}
                </p>
                <div className="point-count">
                  {tool === "scale" ? points.length : finish.length} /{" "}
                  {tool === "scale" ? 4 : 2} points selected
                </div>
                {tool === "scale" && (
                  <div className="dimensions">
                    <label>
                      Width (m)
                      <input
                        type="number"
                        min="0.01"
                        step="0.1"
                        value={width}
                        disabled={locked}
                        onChange={(e) => {
                          setWidth(+e.target.value);
                          setDirty(true);
                        }}
                      />
                    </label>
                    <label>
                      Height (m)
                      <input
                        type="number"
                        min="0.01"
                        step="0.1"
                        value={height}
                        disabled={locked}
                        onChange={(e) => {
                          setHeight(+e.target.value);
                          setDirty(true);
                        }}
                      />
                    </label>
                  </div>
                )}
                <button
                  className="text-button"
                  disabled={locked}
                  onClick={() => {
                    tool === "scale"
                      ? setPoints((p) => p.slice(0, -1))
                      : setFinish((p) => p.slice(0, -1));
                    setDirty(true);
                  }}
                >
                  <Undo2 size={14} />
                  Undo last point
                </button>
                <button
                  className="outline"
                  disabled={
                    locked ||
                    points.length !== 4 ||
                    finish.length === 1 ||
                    width <= 0 ||
                    height <= 0
                  }
                  onClick={() => action(saveCal)}
                >
                  <Check size={15} />
                  Save calibration
                </button>
                <small className="cal-status">
                  {dirty
                    ? "Unsaved changes"
                    : video?.calibration
                      ? "Saved for this recording"
                      : "No calibration yet"}
                </small>
              </>
            )}
            <div className="run-panel">
              {video && cars.length > 0 && (
                <small>
                  Tracking starts at frame {selectionFrame} ·{" "}
                  {video.frames - selectionFrame} frames remaining.
                </small>
              )}
              {video &&
                ((cars.length > 0 && selectionFrame >= video.frames - 1) ||
                  (focused && focused.samples.length < 2)) && (
                  <div className="error" role="status">
                    Only one frame is available. Move to an earlier frame and
                    click the car again, then run tracking.
                    <button
                      className="text-button"
                      disabled={locked}
                      onClick={() => {
                        setPlaying(false);
                        setFrame(0);
                        setTool("select");
                        setCars([]);
                        setActive(0);
                        setNote(
                          "Click the car on frame 0, then run tracking. Your calibration is saved.",
                        );
                      }}
                    >
                      Go to first frame
                    </button>
                  </div>
                )}

              <button
                className="primary"
                disabled={
                  !video ||
                  !cars.length ||
                  locked ||
                  selectionFrame >= video.frames - 1
                }
                onClick={() =>
                  action(async () => {
                    setPlaying(false);
                    setJob(
                      await api<Job>(`/videos/${video!.id}/track`, {
                        method: "POST",
                        body: JSON.stringify({ frame: selectionFrame, cars }),
                      }),
                    );
                    setNote("");
                  })
                }
              >
                {running ? (
                  <LoaderCircle className="spin" />
                ) : (
                  <Play size={16} />
                )}{" "}
                {running ? "Tracking…" : "Track selected cars"}
              </button>
              {job && (
                <>
                  <progress max={1} value={job.progress} />
                  <small role="status">{job.message}</small>
                  {running && (
                    <button
                      className="text-button"
                      onClick={() =>
                        action(async () => {
                          await api(`/jobs/${job.id}/cancel`, {
                            method: "POST",
                          });
                        })
                      }
                    >
                      Cancel tracking
                    </button>
                  )}
                </>
              )}
              {busy && !running && (
                <small role="status">
                  <LoaderCircle className="spin" size={12} /> Working…
                </small>
              )}
            </div>
          </aside>
        </div>
        <div className="session-note" role="status">
          {note || "Select a recording to begin."}
        </div>
        <section className="analysis">
          <div className="analysis-head">
            <div className="chart-tabs">
              {(
                [
                  ["speed", Activity, "Speed profile"],
                  ["map", Map, "Track map"],
                  ["laps", Flag, "Lap times"],
                ] as const
              ).map(([key, Icon, label]) => (
                <button
                  key={key}
                  className={view === key ? "selected" : ""}
                  onClick={() => setView(key)}
                >
                  <Icon size={15} />
                  {label}
                </button>
              ))}
            </div>
            <div className="analysis-actions">
              {focused?.laps.length ? (
                <select
                  aria-label="Lap filter"
                  value={lap}
                  onChange={(e) => {
                    const n = +e.target.value;
                    setLap(n);
                    setPlaying(false);
                    if (n)
                      setFrame(
                        focused.laps.find((l) => l.lap_number === n)!
                          .start_frame,
                      );
                  }}
                >
                  <option value={0}>All laps</option>
                  {focused.laps.map((l) => (
                    <option key={l.lap_number} value={l.lap_number}>
                      Lap {l.lap_number}
                    </option>
                  ))}
                </select>
              ) : null}
              {result && video && (
                <>
                  <a href={`/api/videos/${video.id}/export/csv`} download>
                    <Download size={14} /> CSV
                  </a>
                  <a href={`/api/videos/${video.id}/export/json`} download>
                    JSON
                  </a>
                </>
              )}
            </div>
          </div>
          {!result ? (
            <div className="empty-analysis">
              <Activity size={24} />
              <div>
                <strong>Your session, at a glance.</strong>
                <p>
                  Run tracking to explore the trajectory. Add a scale to unlock
                  speed estimates.
                </p>
              </div>
            </div>
          ) : view === "laps" ? (
            <div className="lap-content">
              {focused?.laps.length ? (
                <table>
                  <thead>
                    <tr>
                      <th>LAP</th>
                      <th>TIME</th>
                      <th>REPLAY</th>
                    </tr>
                  </thead>
                  <tbody>
                    {focused.laps.map((l) => (
                      <tr key={l.lap_number}>
                        <td>{String(l.lap_number).padStart(2, "0")}</td>
                        <td>{num(l.lap_time, 3)} s</td>
                        <td>
                          <button
                            onClick={() => {
                              setLap(l.lap_number);
                              setFrame(l.start_frame);
                              setPlaying(false);
                            }}
                          >
                            View lap <ArrowUpRight size={14} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p className="muted">
                  No complete measured laps yet. Save a finish line and verify
                  the car crosses it twice in the same direction.
                </p>
              )}
            </div>
          ) : view === "map" ? (
            <TrackMap samples={samples} />
          ) : (
            <SpeedChart
              samples={samples}
              frame={shownFrame}
              fps={video?.fps ?? 30}
              onSeek={(f) => {
                setFrame(f);
                setPlaying(false);
              }}
            />
          )}
          <div className="analysis-foot">
            <span>{focused?.name || "SESSION ANALYSIS"}</span>
            <span>
              {result?.calibration
                ? "Speed estimated from image centres on the calibrated plane. Predicted positions are excluded."
                : "Calibrate a measured rectangle to show speeds in km/h."}
            </span>
          </div>
        </section>
        <footer>
          RC TRACK STUDIO <span>Observe. Understand. Improve.</span>
        </footer>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
