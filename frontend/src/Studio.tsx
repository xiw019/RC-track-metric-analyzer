import { lazy, Suspense, useCallback, useEffect, useState, useRef } from "react";
import { LanguageSwitch } from "./locale/Language";
import {
  LogOut,
  Zap,
  LoaderCircle,
  X,
  BookOpen,
  AlertCircle,
  Settings as Gear,
} from "lucide-react";
import { api } from "./api";
import { restoreDraft, type Draft } from "./library/drafts";
import type { Video, Result, Job } from "./types";
import {
  type DeviceInfo,
  enginePreferences,
  saveEnginePreferences,
} from "./analysis/engine";
import "./pit.css";
import { recordingCal, type EditorState } from "./library/recording";

import { QuickGuide, useGuide } from "./guide/QuickGuide";
import Settings, { type StudioSettings } from "./flow/Settings";
import { usePreferences } from "./flow/preferences";

import {
  chooseSource,
  resumeJob,
  runChoices,
  type Activity,
} from "./activity/model";
import type { HomeTab } from "./activity/ActivityWorkspace";
import { createSessionSearch } from "./activity/sessionSearch";
import type { RunReturn } from "./activity/runReturn";

const Workspace = lazy(() => import("./Workspace"));
const ActivityWorkspace = lazy(() => import("./activity/ActivityWorkspace"));

type User = { username: string; desktop: boolean; rf_detr: boolean };
const beta = import.meta.env.MODE === "beta";
const logo = (
  <div
    className={beta ? "brand beta" : "brand"}
    aria-label={beta ? "RC Track Studio Beta" : "RC Track Studio"}
  >
    <svg width="40" height="31" viewBox="0 0 44 34" aria-hidden="true">
      <path
        fill="currentColor"
        d="M1 29 13 5h9L10 29zm13 0L26 5h9L23 29zm13 0 6-12h9l-6 12zM36 11l3-6h5l-3 6z"
      />
    </svg>
    <b>
      RC TRACK <span>STUDIO</span>
    </b>
    {beta && <em translate="no">BETA</em>}
  </div>
);

export default function App() {
  const [tab, setTab] = useState<HomeTab>("sessions");
  const [selected, select] = useState<string>();
  const [sessionSearch] = useState(createSessionSearch);
  const [jobs, setJobs] = useState<Job[]>([]);
  const recovering = useRef<AbortController | null>(null);
  const returnTo = useRef<RunReturn | null>(null);
  const [saving, setSaving] = useState(false);
  function showActivities() {
    if (pending.current || !editor) return;
    const { sessionId, runId, id } = editor.source;
    returnTo.current = { sessionId, runId, linkId: id };
    setTab("sessions");
    setEditor(undefined);
    setLock(false);
    setError("");
  }
  const [drafts] = useState(() => new Map<string, Draft>());
  const [user, setUser] = useState<User | null>(),
    [editor, setEditor] = useState<EditorState>();
  const [error, setError] = useState(""),
    [loading, setLoading] = useState(false),
    [locked, setLock] = useState(false);
  const guide = useGuide();
  const prefs = usePreferences();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [appOptions, setAppOptions] = useState(enginePreferences);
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
  const disabled = locked || loading || saving;
  async function load(
    choice?: Pick<EditorState, "source" | "sources" | "job">,
    signal?: AbortSignal,
  ) {
    if (!choice) throw new Error("Run source unavailable.");
    const { source, job } = choice;
    const { id } = source;
    const video = await api<Video>("/videos/" + id, { signal });
    if (video.id !== id || video.source_start == null)
      throw new Error("Run source unavailable.");
    const result = video.tracked
      ? await api<Result>("/videos/" + id + "/results", { signal })
      : null;
    if (signal?.aborted) return;
    const draft = job
      ? undefined
      : restoreDraft(drafts.get(id), video, result, recordingCal(video));
    setEditor({ ...choice, video, result, draft, fresh: !video.tracked });
    select(source.sessionId);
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
      if (!(e instanceof DOMException && e.name === "AbortError"))
        setError((e as Error).message);
    } finally {
      pending.current = false;
      setLoading(false);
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
    const controller = new AbortController();
    recovering.current = controller;
    const queue = await api<Job[]>("/jobs", { signal: controller.signal });
    if (!controller.signal.aborted) setJobs(queue);
  };
  const cancelRecovery = useCallback(() => {
    recovering.current?.abort();
    recovering.current = null;
    setJobs([]);
  }, []);
  function recover(activities: Activity[]) {
    const signal = recovering.current?.signal;
    if (!signal || signal.aborted || pending.current) return;
    const match = resumeJob(activities, jobs);
    setJobs([]);
    if (match) void run(() => load(match, signal));
  }
  useEffect(() => {
    void run(init);
  }, []);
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
  const settings: StudioSettings = {
    close: () => setSettingsOpen(false),
    info: device,
    error: probeError,
    options: appOptions,
    onOptions(next) {
      setAppOptions(next);
      saveEnginePreferences(next);
    },
  };
  return (
    <div
      className="studio"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => e.preventDefault()}
    >
      <header className="mast">
        <div className="shell mast-inner">
          {logo}
          {editor && (
            <strong className="editorName" translate="no">
              {editor.source.name}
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
          {!user.desktop && (
            <button
              className="icon-btn"
              disabled={disabled}
              aria-label="Sign out"
              onClick={() =>
                run(async () => {
                  await api("/logout", { method: "POST" });
                  drafts.clear();
                  cancelRecovery();
                  sessionSearch.set("");
                  returnTo.current = null;
                  guide.stop();
                  setUser(null);
                  setEditor(undefined);
                  setTab("sessions");
                  select(undefined);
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
            Working…
          </div>
        )}
        <Suspense fallback={<p role="status">Working…</p>}>
          {editor ? (
            <Workspace
              key={editor.source.id}
              initial={editor}
              showActivities={showActivities}
              openRecording={(id) =>
                void run(() => load(chooseSource(editor.sources, id)))
              }
              guide={guide}
              drafts={drafts}
              settings={settings}
              onLock={setLock}
              external={loading}
              settingsOpen={settingsOpen}
            />
          ) : (
            <ActivityWorkspace
              desktop={user.desktop}
              onSaving={setSaving}
              tab={tab}
              changeTab={setTab}
              selected={selected}
              search={sessionSearch}
              returnTo={returnTo}
              select={select}
              disabled={loading || settingsOpen || jobs.length > 0}
              cancelRecovery={cancelRecovery}
              recover={jobs.length ? recover : undefined}
              open={async (id, activity) => {
                if (pending.current) return;
                pending.current = true;
                try {
                  await load(chooseSource(runChoices(activity), id));
                } finally {
                  pending.current = false;
                }
              }}
            />
          )}
        </Suspense>
      </main>
      {!editor && guide.open && (
        <QuickGuide
          guide={guide}
          initial="Video"
          choose={() => setTab("sessions")}
        />
      )}
      {!editor && settingsOpen && <Settings {...settings} locked={disabled} />}
    </div>
  );
}
