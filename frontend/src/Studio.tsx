import SessionShelf from "./library/SessionShelf";
import { lazy, Suspense } from "react";
import { LanguageSwitch } from "./locale/Language";
import { useEffect, useState, useRef } from "react";
import {
  Upload,
  LogOut,
  Zap,
  LoaderCircle,
  X,
  BookOpen,
  ChevronRight,
  AlertCircle,
  Settings as Gear,
} from "lucide-react";
import { api } from "./api";
import Recordings from "./library/Recordings";
import { restoreDraft, type Draft } from "./library/drafts";
import type { Video, Result, Job, Library } from "./types";
import type { DeviceInfo } from "./analysis/EnginePanel";
import { enginePreferences, saveEnginePreferences } from "./analysis/engine";
import "./pit.css";
import Workspace from "./Workspace";
import { recordingCal, type Session } from "./library/recording";

import { QuickGuide, useGuide } from "./guide/QuickGuide";
import Settings from "./flow/Settings";
import { usePreferences } from "./flow/preferences";

const ActivityWorkspace = lazy(() => import("./activity/ActivityWorkspace"));
const welcomeArt = new URL("./guide/images/camera.webp", import.meta.url).href;

type User = { username: string; desktop: boolean; rf_detr: boolean };
const logo = (
  <div className="brand" aria-label="RC Track Studio">
    <svg width="40" height="31" viewBox="0 0 44 34" aria-hidden="true">
      <path
        fill="currentColor"
        d="M1 29 13 5h9L10 29zm13 0L26 5h9L23 29zm13 0 6-12h9l-6 12zM36 11l3-6h5l-3 6z"
      />
    </svg>
    <b>
      RC TRACK <span>STUDIO</span>
    </b>
  </div>
);
function uploadFile(f: File, progress: (n: number) => void) {
  return new Promise<Video>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/videos");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(e.loaded / e.total);
    };
    xhr.onerror = () =>
      reject(new Error("Connection lost. Check the local server."));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else
        reject(
          new Error(
            xhr.status === 422
              ? "Could not read this video. Try an H.264 MP4 file."
              : xhr.response?.detail || "Import failed. Try again.",
          ),
        );
    };
    const form = new FormData();
    form.append("file", f);
    xhr.send(form);
  });
}

export default function App() {
  const [shelf, setShelf] = useState<{ current?: Video }>();
  const [activities, setActivities] = useState(false);
  function showActivities() {
    if (pending.current || locked) return;
    setShelf(undefined);
    setActivities(true);
  }
  const [drafts] = useState(() => new Map<string, Draft>());
  const [user, setUser] = useState<User | null>(),
    [library, setLibrary] = useState<Library>([]),
    [session, setSession] = useState<Session>();
  const [error, setError] = useState(""),
    [loading, setLoading] = useState(false),
    [locked, setLock] = useState(false);
  const guide = useGuide();
  const prefs = usePreferences();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [appOptions, setAppOptions] = useState(enginePreferences);
  const [transfer, progress] = useState<number | null>(null),
    [drag, setDrag] = useState(false);
  const [device, setDevice] = useState<DeviceInfo | null>(null);
  const [probeError, setProbeError] = useState("");
  useEffect(() => {
    if (!user) return;
    let live = true;
    api<DeviceInfo>("/device")
      .then((info) => {
        if (live) {
          setDevice(info);
          setProbeError("");
        }
      })
      .catch(() => {
        if (live)
          setProbeError("Hardware check failed. CPU tracking is available.");
      });
    return () => {
      live = false;
    };
  }, [user]);
  const file = useRef<HTMLInputElement>(null);
  const disabled = locked || loading;
  const videos = async () => {
    const rows = await api<Library>("/videos");
    setLibrary(rows);
    return rows;
  };
  async function load(id: string, job?: Job, fresh = false, label?: string) {
    const video = await api<Video>("/videos/" + id);
    const result = video.tracked
      ? await api<Result>("/videos/" + id + "/results")
      : null;
    const draft = job
      ? undefined
      : restoreDraft(drafts.get(id), video, result, recordingCal(video));
    setSession({
      video: label ? { ...video, name: label } : video,
      result,
      job,
      draft,
      fresh: fresh || (video.source_start != null && !video.tracked),
    });
  }
  const pending = useRef(false);
  async function run(fn: () => Promise<void>) {
    if (pending.current) return;
    pending.current = true;
    setError("");
    setLoading(true);
    try {
      await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      pending.current = false;
      setLoading(false);
      progress(null);
    }
  }
  const init = async () => {
    const me = await api<User>("/me").catch(async (e) => {
      const health = await api<{ desktop: boolean }>("/health");
      if (health.desktop) throw e;
      return null;
    });
    setUser(me);
    if (!me) return;
    const [items, jobs] = await Promise.all([videos(), api<Job[]>("/jobs")]);
    const choice = jobs[0]?.video_id ?? items[0]?.id;
    if (choice) await load(choice, jobs[0]);
  };
  useEffect(() => {
    void run(init);
  }, []);
  const upload = (f?: File) => {
    if (!f || disabled || activities) return;
    if (!/\.(mp4|mov|avi|webm|mkv)$/i.test(f.name))
      return setError("Choose an MP4, MOV, AVI, MKV or WebM video.");
    if (!f.size || f.size > 512 * 1024 ** 2)
      return setError("Choose a nonempty video up to 512 MB.");
    progress(0);
    void run(async () => {
      const data = await uploadFile(f, progress);
      await videos();
      await load(data.id, undefined, true);
    });
  };
  const notice = error && (
    <div className="banner warn" role="alert">
      <AlertCircle size={17} />
      {error}
      <button aria-label="Dismiss" onClick={() => setError("")}>
        <X size={17} />
      </button>
    </div>
  );
  if (!user)
    return (
      <main className="lobby">
        {logo}
        {user === undefined ? (
          error ? (
            <>
              <p>Could not connect. Check that RC Track Studio is running.</p>
              <button className="cta" onClick={() => run(init)}>
                Reconnect
              </button>
            </>
          ) : (
            <LoaderCircle className="spin" />
          )
        ) : (
          <form
            className="pane"
            onSubmit={(e) => {
              e.preventDefault();
              const data = new FormData(e.currentTarget);
              void run(async () => {
                await api("/login", {
                  method: "POST",
                  body: JSON.stringify(Object.fromEntries(data)),
                });
                await init();
              });
            }}
          >
            <h2>Sign in to your workspace</h2>
            <input
              name="username"
              required
              placeholder="Username"
              autoComplete="username"
            />
            <input
              type="password"
              name="password"
              required
              placeholder="Password"
              autoComplete="current-password"
            />
            <button className="cta" disabled={loading}>
              Sign in
            </button>
            {notice}
          </form>
        )}
      </main>
    );
  const choose = () => file.current?.click();
  const v = session?.video;
  const linked = v?.source_start != null;
  return (
    <div
      className="studio"
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes("Files")) return;
        e.preventDefault();
        if (!disabled) setDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null))
          setDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        if (e.dataTransfer.files.length > 1)
          setError("Import one video at a time.");
        else upload(e.dataTransfer.files[0]);
      }}
    >
      <header className="mast">
        <div className="shell mast-inner">
          {logo}
          <div className="divider" />
          <button
            className="tour-link"
            disabled={disabled}
            onClick={linked ? showActivities : () => setShelf({})}
          >
            {linked ? "Back to runs" : "Sessions"}
          </button>
          <Recordings
            library={library}
            hasDraft={(id) => drafts.has(id)}
            current={v}
            disabled={disabled}
            select={(id) => {
              if (id !== v?.id) void run(() => load(id));
            }}
            moved={(id, folder) =>
              setLibrary((items) =>
                items.map((item) =>
                  item.id === id ? { ...item, folder } : item,
                ),
              )
            }
          />
          <div className="push" />
          <LanguageSwitch />
          {prefs.technical && (
            <span
              className="local-status"
              title={
                device
                  ? [device.gpu_name, device.reason].filter(Boolean).join(" · ")
                  : probeError || "Checking GPU support…"
              }
            >
              {device?.recommended === "cuda" ? (
                <>
                  <Zap size={14} /> GPU recommended
                </>
              ) : probeError ? (
                "CPU mode"
              ) : device ? (
                "CPU ready"
              ) : (
                "Checking GPU…"
              )}
            </span>
          )}
          {(prefs.technical || !user.desktop) && (
            <span className="local-status">
              <i />
              {user.desktop ? "On device" : user.username}
            </span>
          )}
          <button
            className="tour-link"
            title="Quick guide"
            aria-label="Quick guide"
            aria-haspopup="dialog"
            onClick={guide.show}
          >
            <BookOpen size={18} />
            <span>Guide</span>
          </button>
          <button
            className="tour-link"
            aria-haspopup="dialog"
            disabled={disabled && !session}
            onClick={() => setSettingsOpen(true)}
          >
            <Gear size={18} />
            <span>Settings</span>
          </button>
          <input
            hidden
            type="file"
            ref={file}
            accept=".mp4,.mov,.avi,.webm,.mkv"
            onChange={(e) => {
              upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <button
            className="cta import"
            disabled={disabled}
            onClick={choose}
            title="MP4, MOV, AVI, MKV or WebM up to 512 MB"
          >
            <Upload size={17} strokeWidth={2.3} />
            <span>Import video</span>
          </button>
          {!user.desktop && (
            <button
              className="icon-btn"
              disabled={disabled}
              aria-label="Sign out"
              onClick={() =>
                run(async () => {
                  await api("/logout", { method: "POST" });
                  drafts.clear();
                  guide.stop();
                  setUser(null);
                  setSession(undefined);
                  setActivities(false);
                  setLibrary([]);
                })
              }
            >
              <LogOut size={18} />
            </button>
          )}
        </div>
      </header>
      <main className="shell">
        {notice}
        {loading && (
          <div className="banner" role="status">
            <LoaderCircle size={17} className="spin" />
            {transfer == null
              ? "Loading recording…"
              : transfer === 1
                ? "Reading video…"
                : "Importing video " + Math.round(transfer * 100) + "%"}
            {transfer != null && <progress max="1" value={transfer} />}
          </div>
        )}
        {session ? (
          <Workspace
            key={session.video.id}
            initial={session}
            showShelf={(current) => setShelf({ current })}
            showActivities={showActivities}
            library={
              linked && v
                ? [
                    { id: v.id, name: v.name, tracked: v.tracked, size: 0 },
                    ...library,
                  ]
                : library
            }
            openRecording={(id) => (id ? void run(() => load(id)) : choose())}
            guide={guide}
            drafts={drafts}
            device={device}
            probeError={probeError}
            onLock={setLock}
            onTracked={(id) =>
              setLibrary((items) =>
                items.map((item) =>
                  item.id === id ? { ...item, tracked: true } : item,
                ),
              )
            }
            external={loading}
            settingsOpen={settingsOpen}
            closeSettings={() => setSettingsOpen(false)}
          />
        ) : (
          !loading && (
            <>
              <section className="welcome">
                <div>
                  <h1>See where your lap time goes</h1>
                  <p>
                    Add a video of your race. Studio finds the track and the
                    cars, then shows your laps, speed and racing line.
                  </p>
                  <button className="cta" onClick={choose}>
                    <Upload size={18} />
                    Choose a race video
                  </button>
                  <button
                    className="tour-start"
                    aria-haspopup="dialog"
                    onClick={showActivities}
                  >
                    Sessions and runs <ChevronRight size={15} />
                  </button>
                  <small>
                    Or drop a file anywhere. Your video stays on this computer.
                  </small>
                  <button
                    className="tour-start"
                    aria-haspopup="dialog"
                    onClick={guide.show}
                  >
                    <BookOpen size={17} /> See how to time your first lap{" "}
                    <ChevronRight size={15} />
                  </button>
                </div>
                <div className="welcome-art">
                  <img
                    src={welcomeArt}
                    alt="A camera view of a Mini-Z track with cars racing"
                  />
                </div>
              </section>
              <section className="welcome-tips" aria-label="Tips for filming">
                <div>
                  <b>Fix the camera in place</b>
                  <span>Use a tripod or a shelf. No panning or zooming.</span>
                </div>
                <div>
                  <b>Show the whole track</b>
                  <span>A high corner of the room works well.</span>
                </div>
                <div>
                  <b>Keep the floor tiles visible</b>
                  <span>Studio uses 50 cm Mini-Z tiles to measure speed.</span>
                </div>
              </section>
            </>
          )
        )}
      </main>
      {drag && (
        <div className="drop-screen">
          <Upload size={42} />
          Drop to import video
        </div>
      )}
      {shelf && (
        <SessionShelf
          current={shelf.current}
          showActivities={showActivities}
          close={() => setShelf(undefined)}
        />
      )}
      {activities && (
        <Suspense fallback={<p role="status">Working…</p>}>
          <ActivityWorkspace
            current={v?.id}
            library={library}
            close={() => setActivities(false)}
            open={async (id, label) => {
              if (pending.current || locked)
                throw new Error("Finish tracking before switching runs.");
              pending.current = true;
              try {
                if (id !== v?.id) await load(id, undefined, false, label);
                setActivities(false);
              } finally {
                pending.current = false;
              }
            }}
            upload={async (file, onProgress) => {
              if (!file.size || file.size > 512 * 1024 ** 2)
                throw new Error("Choose a nonempty video up to 512 MB.");
              const data = await uploadFile(file, onProgress);
              await videos();
              return data;
            }}
          />
        </Suspense>
      )}
      {!session && guide.open && (
        <QuickGuide guide={guide} initial="Video" choose={choose} />
      )}
      {!session && settingsOpen && (
        <Settings
          close={() => setSettingsOpen(false)}
          info={device}
          error={probeError}
          options={appOptions}
          onOptions={(next) => {
            setAppOptions(next);
            saveEnginePreferences(next);
          }}
          locked={disabled}
        />
      )}
    </div>
  );
}
