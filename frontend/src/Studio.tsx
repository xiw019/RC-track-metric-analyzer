import SessionShelf from "./library/SessionShelf";
import { lazy, Suspense, useEffect, useState, useRef } from "react";
import { LanguageSwitch } from "./locale/Language";
import {
  Upload,
  LogOut,
  Zap,
  LoaderCircle,
  X,
  BookOpen,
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
import { recordingCal, type EditorState } from "./library/recording";

import { QuickGuide, useGuide } from "./guide/QuickGuide";
import Settings from "./flow/Settings";
import { usePreferences } from "./flow/preferences";

import { initialActivity, runChoices, type Activity } from "./activity/model";
import type { HomeTab } from "./activity/ActivityWorkspace";

const ActivityWorkspace = lazy(() => import("./activity/ActivityWorkspace"));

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
  const [tab, setTab] = useState<HomeTab>("sessions");
  const [selected, select] = useState<string>();
  const [saving, setSaving] = useState(false);
  function showActivities() {
    if (pending.current) return;
    setTab("sessions");
    setEditor(undefined);
    setLock(false);
    setError("");
  }
  const [drafts] = useState(() => new Map<string, Draft>());
  const [user, setUser] = useState<User | null>(),
    [library, setLibrary] = useState<Library>([]),
    [editor, setEditor] = useState<EditorState>();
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
  const disabled = locked || loading || saving;
  const videos = async () => {
    const rows = await api<Library>("/videos");
    setLibrary(rows);
    return rows;
  };
  async function load(
    id: string,
    job?: Job,
    fresh = false,
    runs?: EditorState["runs"],
  ) {
    const video = await api<Video>("/videos/" + id);
    const result = video.tracked
      ? await api<Result>("/videos/" + id + "/results")
      : null;
    const draft = job
      ? undefined
      : restoreDraft(drafts.get(id), video, result, recordingCal(video));
    if (job && video.source_start != null) {
      const items = await api<Activity[]>("/activities").catch(() => []);
      const owner = initialActivity(items, id);
      const options = owner && runChoices(owner);
      if (options?.some((row) => row.id === id)) {
        runs = options;
        select(owner.id);
      }
    }
    setEditor({
      video,
      runs: video.source_start == null ? undefined : (runs ?? [video]),
      result,
      job,
      draft,
      fresh: fresh || !video.tracked,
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
    const [, jobs] = await Promise.all([videos(), api<Job[]>("/jobs")]);
    if (jobs[0]) await load(jobs[0].video_id, jobs[0]);
  };
  useEffect(() => {
    void run(init);
  }, []);
  const upload = (f?: File) => {
    if (!f || disabled || editor || tab !== "recordings") return;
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
  const v = editor?.video;
  const runName = editor?.runs?.find((row) => row.id === v?.id)?.name;
  return (
    <div
      className="studio"
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes("Files")) return;
        e.preventDefault();
        if (!disabled && !editor && tab === "recordings") setDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null))
          setDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        if (editor || tab !== "recordings") return;
        if (e.dataTransfer.files.length > 1)
          setError("Import one video at a time.");
        else upload(e.dataTransfer.files[0]);
      }}
    >
      <header className="mast">
        <div className="shell mast-inner">
          {logo}
          {v && (
            <strong className="editorName" translate="no">
              {runName ?? v.name.replace(/^[a-f0-9]{8}_/, "")}
            </strong>
          )}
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
            disabled={disabled && !editor}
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
                  setEditor(undefined);
                  setTab("sessions");
                  select(undefined);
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
              ? editor || tab === "recordings"
                ? "Loading recording…"
                : "Working…"
              : transfer === 1
                ? "Reading video…"
                : "Importing video " + Math.round(transfer * 100) + "%"}
            {transfer != null && <progress max="1" value={transfer} />}
          </div>
        )}
        {editor ? (
          <Workspace
            key={editor.video.id}
            initial={editor}
            showShelf={(current) => setShelf({ current })}
            showActivities={showActivities}
            library={editor.runs ?? library}
            openRecording={(id) =>
              void run(() => load(id, undefined, false, editor.runs))
            }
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
          <Suspense fallback={<p role="status">Working…</p>}>
            <ActivityWorkspace
              onSaving={setSaving}
              tab={tab}
              changeTab={setTab}
              selected={selected}
              select={select}
              disabled={loading}
              library={library}
              reports={() => setShelf({})}
              recordings={
                <Recordings
                  library={library}
                  hasDraft={(id) => drafts.has(id)}
                  choose={choose}
                  select={(id) => void run(() => load(id))}
                  moved={(id, folder) =>
                    setLibrary((items) =>
                      items.map((item) =>
                        item.id === id ? { ...item, folder } : item,
                      ),
                    )
                  }
                />
              }
              open={async (id, activity) => {
                if (pending.current) return;
                pending.current = true;
                try {
                  await load(id, undefined, false, runChoices(activity));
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
          runName={runName}
          close={() => setShelf(undefined)}
        />
      )}
      {!editor && guide.open && (
        <QuickGuide
          guide={guide}
          initial="Video"
          choose={() => setTab("sessions")}
        />
      )}
      {!editor && settingsOpen && (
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
