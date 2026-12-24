import { lazy, Suspense, useCallback, useEffect, useState, useRef } from "react";
import { FeedbackBanner } from "./flow/Feedback";
import { LanguageSwitch } from "./locale/Language";
import {
  LogOut,
  Zap,
  LoaderCircle,
  BookOpen,
  Settings as Gear,
} from "lucide-react";
import { api } from "./api";
import type { Draft } from "./library/drafts";
import type { Job } from "./types";
import {
  type DeviceInfo,
  enginePreferences,
  saveEnginePreferences,
} from "./analysis/engine";
import "./pit.css";
import { openRecording, updateReport, type OpenEditor, type ReportUpdate } from "./library/openRecording";

import { QuickGuide, useGuide } from "./guide/QuickGuide";
import Settings, { type StudioSettings } from "./flow/Settings";
import { usePreferences } from "./flow/preferences";

import {
  chooseSource,
  resumeJob,
  runChoices,
  type Activity,
} from "./activity/model";
import type { LibraryCache } from "./activity/useActivityCatalogue";
import { useSessionNavigation } from "./activity/useSessionNavigation";

import { initialNavigation } from "./flow/navigation";
import { view, AnalysisDesk } from "./editorViews";
import { RunWrite } from "./analysis/workbench/runWrite";
const Workspace = view(() => import("./Workspace"));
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

function useOpenEditor() {
  const [editor, setEditor] = useState<OpenEditor>();
  const source = editor?.source;
  const setReport = useCallback((update: ReportUpdate) => {
    if (source) setEditor((current) => updateReport(current, source, update));
  }, [source]);
  return { editor, setEditor, setReport };
}

export default function App() {
  const navigation = useSessionNavigation();
  const libraryCache: LibraryCache = useRef(null);
  const { editor, setEditor, setReport } = useOpenEditor();
  const [jobs, setJobs] = useState<Job[]>([]);
  // All entry paths, including an import that is still saving, capture the
  // same read lifetime. A camera takeover invalidates only the pending reads.
  const [reads, setReads] = useState(() => new AbortController());
  const [operation, setOperation] = useState<"load" | "save">();
  const loading = operation === "load";
  const saving = operation === "save";
  const [drafts] = useState(() => new Map<string, Draft>());
  function leaveEditor(draft: Draft | undefined, nextId?: string) {
    if (pending.current || !editor) return;
    const { source, sources } = editor;
    if (draft) drafts.set(source.key, draft);
    else drafts.delete(source.key);
    if (nextId !== undefined) return void run(() => load(chooseSource(sources, nextId)));
    navigation.returnToRun(source.sessionId, source.runId, source.id);
    setEditor(undefined);
    setLock(false);
    setError("");
  }
  const [user, setUser] = useState<User | null>();
  const [error, setError] = useState("");
  const [locked, setLock] = useState(false);
  const guide = useGuide();
  const prefs = usePreferences();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [appOptions, setAppOptions] = useState(enginePreferences);
  const [device, setDevice] = useState<DeviceInfo | null>();
  const probeError = device === null ? "Hardware check failed. CPU tracking is available." : "";
  useEffect(() => {
    if (!user) return;
    const controller = new AbortController();
    const { signal } = controller;
    api<DeviceInfo>("/device", { signal }).then(
      (info) => { if (!signal.aborted) setDevice(info); },
      () => { if (!signal.aborted) setDevice(null); },
    );
    return () => controller.abort();
  }, [user]);
  const disabled = locked || !!operation;
  async function load(choice: Parameters<typeof openRecording>[0]) {
    const { signal } = reads;
    try {
      const next = await openRecording(choice, drafts, signal);
      await Promise.all([
        Workspace.prepare(),
        initialNavigation(next).surface === "analysis" && AnalysisDesk.prepare(),
      ]);
      if (!signal.aborted) setEditor(next);
    } catch (error) {
      if (!signal.aborted) throw error;
    }
  }
  // Guard same-turn submissions before React renders the busy state.
  const pending = useRef(false);
  async function exclusive(task: () => Promise<void>, kind: "load" | "save") {
    if (pending.current) return;
    pending.current = true;
    setOperation(kind);
    try {
      await task();
    } finally {
      pending.current = false;
      setOperation(undefined);
    }
  }
  const write = (task: () => Promise<void>) => exclusive(task, "save");
  async function run(fn: () => Promise<void>) {
    setError("");
    try {
      await exclusive(fn, "load");
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError"))
        setError((e as Error).message);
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
    const queue = await api<Job[]>("/jobs", { signal: reads.signal });
    if (!reads.signal.aborted) setJobs(queue);
  };
  const cancelRecovery = useCallback(() => {
    reads.abort();
    setReads(new AbortController());
    setJobs([]);
  }, [reads]);
  function recover(activities: Activity[]) {
    if (reads.signal.aborted || pending.current) return;
    const match = resumeJob(activities, jobs);
    setJobs([]);
    if (match) void run(() => load(match));
  }
  useEffect(() => {
    void run(init);
  }, []);
  const notice = error && <FeedbackBanner message={error} warning dismiss={() => setError("")} />;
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
    info: device ?? null,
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
                  libraryCache.current = null;
                  cancelRecovery();
                  setEditor(undefined);
                  navigation.reset();
                  guide.stop();
                  setDevice(undefined);
                  setUser(null);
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
        <RunWrite value={{ saving, write }}>
          <Suspense fallback={<p role="status">Working…</p>}>
            {editor ? (
              <Workspace
                key={editor.source.key}
                initial={editor}
                setReport={setReport}
                leave={leaveEditor}
                guide={guide}
                settings={settings}
                onLock={setLock}
                external={loading}
                settingsOpen={settingsOpen}
              />
            ) : (
              <ActivityWorkspace
                desktop={user.desktop}
                navigation={navigation}
                libraryCache={libraryCache}
                jobs={jobs}
                disabled={loading || settingsOpen || jobs.length > 0}
                cancelRecovery={cancelRecovery}
                recover={jobs.length ? recover : undefined}
                open={(id, activity) => load(chooseSource(runChoices(activity), id))}
              />
            )}
          </Suspense>
        </RunWrite>
      </main>
      {!editor && guide.open && (
        <QuickGuide
          guide={guide}
          initial="Video"
          choose={() => navigation.changeTab("sessions")}
        />
      )}
      {!editor && settingsOpen && <Settings {...settings} locked={disabled} />}
    </div>
  );
}
