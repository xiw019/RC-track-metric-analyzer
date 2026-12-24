import {
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useState,
  useRef,
  lazy,
  Suspense,
} from "react";
import {
  CalendarDays,
  Map as MapIcon,
  Radio,
  Upload,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import VideoPicker from "../library/VideoPicker";
import { uploadVideo } from "../library/videoUpload";
import { api } from "../api";
import { useRunWrite } from "../analysis/workbench/runWrite";
import type { Job } from "../types";
import {
  hasRuns,
  localDate,
  nextSessionName,
  timingView,
  updated,
  type Activity,
  type RaceEvent,
  type Run,
  type Track,
} from "./model";
import { SessionForm, EventForm } from "./ActivityForms";
import TrackLibrary from "./TrackLibrary";
import SessionView, { type Panel } from "./SessionView";
import { SessionRail, Welcome } from "./SessionRail";
import { readSession, useActivityCatalogue, type LibraryCache } from "./useActivityCatalogue";
import type { SessionNavigation } from "./useSessionNavigation";
import { focusRun } from "./runReturn";
import CameraSessionRecovery from "./CameraSessionRecovery";
import ActivityTrash, {
  type TrashPanel,
  type TrashEntry,
} from "./ActivityTrash";
import "./activities.css";

const SavedReport = lazy(() => import("../analysis/workbench/SavedReport"));
const RunResults = lazy(() => import("../analysis/workbench/RunResults"));
const LiveCamera = lazy(() => import("../live/LiveCamera"));

type Props = {
  desktop: boolean;
  navigation: SessionNavigation;
  libraryCache: LibraryCache;
  jobs: Job[];
  disabled: boolean;
  recover?: (activities: Activity[]) => void;
  cancelRecovery: () => void;
  open: (id: string, session: Activity) => Promise<void>;
};

export default function ActivityWorkspace({
  desktop,
  navigation,
  libraryCache,
  jobs,
  disabled,
  recover,
  cancelRecovery,
  open,
}: Props) {
  const {
    tab, changeTab, selected, select, search, returnTo,
    view, review, showLive, backToRuns,
  } = navigation;
  const {
    catalogue, item, session, recoverable, setItems, events, eventsById, tracks, updateEvent, updateTrack,
    homeReady, loadError, refreshCatalogue,
  } = useActivityCatalogue(libraryCache, selected, jobs, !view && tab === "sessions");
  const items = catalogue ?? [];
  const [panel, setPanel] = useState<Panel>();
  const [trash, setTrash] = useState<TrashPanel>();
  const live = view?.kind === "live";
  const { saving, write } = useRunWrite();
  const [undo, setUndo] = useState<{ id: string; name: string }>();
  const [actionError, setActionError] = useState("");
  const canBrowse = tab === "sessions" && catalogue !== undefined;
  const readOnly = canBrowse && !homeReady;
  const error = loadError || actionError;
  const awaitingDetail = canBrowse && !!item && !session;
  // Live can resolve its exact owner once the catalogue arrives, even if empty.
  const cameraReady = live && catalogue !== undefined;
  const cameraItem = cameraReady && catalogue.find((item) => item.id === view.sessionId);
  const owner = cameraItem && hasRuns(cameraItem) ? cameraItem : undefined;
  const missing = cameraReady && !owner ? view.sessionId : undefined;

  useEffect(() => {
    if (recoverable && !live) recover?.(recoverable);
  }, [recoverable, live, recover]);

  const rejoin = useCallback((sessionId?: string) => {
    if (!sessionId) return showLive();
    cancelRecovery();
    setPanel(undefined);
    setTrash(undefined);
    showLive(sessionId);
  }, [cancelRecovery, showLive]);

  const updateSession = useCallback((item: Activity) => {
    setItems((prev = []) => updated(prev, item));
  }, []);

  const edit = useCallback((next?: Panel) => {
    setPanel(next);
    setActionError("");
  }, []);

  const chooseSession = useCallback(
    (id: string) => {
      select(id);
      edit();
    },
    [select, edit],
  );

  async function act(job: () => Promise<void>) {
    if (!homeReady || disabled || saving) return;
    setActionError("");
    try {
      await write(job);
    } catch (e) {
      setActionError((e as Error).message);
    }
  }

  function selectSaved(next: Activity) {
    updateSession(next);
    select(next.id);
    search.set("");
  }

  function save(path: string, body: object, method: "POST" | "PUT" = "POST") {
    void act(async () => {
      if (path && !session) throw new Error("Run source unavailable.");
      const data = path && session ? { ...body, version: session.version } : body;
      const next = await api<Activity>("/activities" + path, {
        method,
        body: JSON.stringify(data),
      });
      selectSaved(next);
      if (panel?.kind === "new" && panel.camera)
        showLive(next.id);
      edit();
    });
  }

  function moveToTrash(target: Activity, run?: Run) {
    setTrash(undefined);
    void act(async () => {
      const path =
        "/activities/" + target.id + (run ? "/runs/" + run.id : "") + "/trash";
      const { id, session: remaining } = await api<{
        id: string;
        session: Activity | null;
      }>(path, {
        method: "POST",
        body: JSON.stringify({ version: target.version }),
      });
      if (remaining) {
        setItems((prev = []) =>
          prev.map((item) => (item.id === target.id ? remaining : item)),
        );
      } else {
        const next = items.filter((item) => item.id !== target.id);
        setItems(next);
        select(next[0]?.id ?? "");
        search.set("");
      }
      setUndo({ id, name: run?.name ?? target.name });
    });
  }

  function restore(id: string) {
    setTrash(undefined);
    void act(async () => {
      const restored = await api<Activity>(
        "/activity-trash/" + id + "/restore",
        { method: "POST" },
      );
      setUndo(undefined);
      selectSaved(restored);
    });
  }

  const locked = disabled || saving || !homeReady || !!trash || !!view;
  const blocked = locked || !!panel || awaitingDetail;
  const main = useRef<HTMLDivElement>(null);
  const provisionalFocus = useRef<(() => boolean) | null>(null);
  // A camera recovery or a different Session takes precedence over a return.
  useLayoutEffect(() => {
    const target = returnTo.current;
    if (!target || !canBrowse) {
      provisionalFocus.current = null;
      return;
    }
    if (saving || disabled || awaitingDetail) return;
    const previous = provisionalFocus.current;
    provisionalFocus.current = null;
    if (view || panel || trash || session?.id !== target.sessionId) {
      returnTo.current = null;
      return;
    }
    // A locked recording falls back to its heading. Upgrade it only if the
    // driver left focus there. Reload starts again with a fresh catalogue.
    const canFocus = previous ? previous() : document.activeElement === document.body;
    if (homeReady || !canFocus) returnTo.current = null;
    if (!canFocus || !main.current) return;
    const focused = focusRun(main.current, target);
    if (!homeReady) provisionalFocus.current = focused?.unchanged ?? null;
    return focused?.stop;
  }, [returnTo, canBrowse, homeReady, saving, disabled, awaitingDetail, session, view, panel, trash]);

  const [drag, setDrag] = useState<"run" | "session">();
  const [transfer, progress] = useState<number>();
  function importVideo(video: File, into?: Activity) {
    if (locked) return;
    const path = into
      ? "/activities/" + into.id + "/runs/import"
      : "/activities/import";
    const draft = into
      ? { version: into.version }
      : { name: nextSessionName(items), date: localDate() };
    void act(async () => {
      progress(0);
      try {
        const asset = await uploadVideo(video, progress);
        const saved = await api<Activity>(path, {
          method: "POST",
          body: JSON.stringify({ ...draft, asset_id: asset.id }),
        });
        // Both import endpoints append one complete Run to the submitted version.
        const source = saved.runs[into?.runs.length ?? 0]?.sources[0];
        if (!source || source.asset_id !== asset.id)
          throw new Error("The new run could not be found.");
        selectSaved(saved);
        changeTab("sessions");
        await open(source.id, saved);
      } finally {
        progress(undefined);
      }
    });
  }
  const dragFile = useEffectEvent((e: DragEvent) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    const allowed = !blocked && tab === "sessions" && !document.querySelector("dialog[open]");
    const intoRun = session && e.target instanceof Element && e.target.closest(".actMain");
    if (e.type === "dragover" && allowed) {
      setDrag(intoRun ? "run" : "session");
      return;
    }
    setDrag(undefined);
    const { files } = e.dataTransfer;
    if (!allowed || e.type !== "drop" || !files.length) return;
    if (files.length !== 1) return setActionError("Import one video at a time.");
    importVideo(files[0], intoRun ? session : undefined);
  });
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    window.addEventListener("dragover", dragFile, options);
    window.addEventListener("drop", dragFile, options);
    window.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget) setDrag(undefined);
    }, options);
    return () => controller.abort();
  }, []);
  function openCamera() {
    if (!session) return edit({ kind: "new", camera: true });
    edit();
    showLive(session.id);
  }

  // A peer may have added a camera to a previously single-source Run.
  // Explicit source buttons still open the exact recording the driver chose.
  async function openRun(sessionId: string, runId: string) {
    const current = await readSession(sessionId, AbortSignal.timeout(10000));
    updateSession(current);
    const run = current.runs.find((item) => item.id === runId);
    if (!run) throw new Error("Run source unavailable.");
    if (timingView(run)) return review(current, run, "results");
    const [link] = run.sources;
    if (run.sources.length !== 1) throw new Error("Run source unavailable.");
    if (link.available) return open(link.id, current);
    if (link.tracked) return review(current, run, link);
    throw new Error("Video unavailable");
  }

  function renderSession() {
    const close = () => edit();
    if (panel?.kind === "event") {
      const { event } = panel;
      return (
        <EventForm
          event={event}
          close={close}
          save={(name) =>
            void act(async () => {
              const updatedEvent = await api<RaceEvent>("/events/" + event.id, {
                method: "PUT",
                body: JSON.stringify({ name, version: event.version }),
              });
              updateEvent(updatedEvent);
              close();
            })
          }
        />
      );
    }
    if (panel?.kind === "new" || panel?.kind === "edit") {
      const current = panel.kind === "edit" ? session : undefined;
      return (
        <SessionForm
          current={current}
          close={close}
          tracks={tracks}
          events={events}
          act={act}
          addEvent={updateEvent}
          save={(body) =>
            current ? save("/" + current.id, body, "PUT") : save("", body)
          }
        />
      );
    }
    if (!session) return error ? null : <p role="status">Loading session…</p>;
    return (
      <SessionView
        key={session.id}
        readOnly={readOnly}
        session={session}
        tracks={tracks}
        event={session.event_id ? eventsById.get(session.event_id) : undefined}
        panel={panel}
        edit={edit}
        act={act}
        save={save}
        remove={(run) => setTrash({ kind: "confirm", session, run })}
        camera={desktop ? openCamera : undefined}
        importRun={(file) => {
          close();
          importVideo(file, session);
        }}
        review={(run, target) => target === "open"
          ? void act(() => openRun(session.id, run.id))
          : review(session, run, target)}
        open={(id) => void act(() => open(id, session))}
      />
    );
  }

  function renderHome() {
    if (tab === "tracks")
      return (
        <TrackLibrary
          tracks={tracks}
          publish={(path, body, done) =>
            void act(async () => {
              const track = await api<Track>("/track-library" + path, {
                method: "POST",
                body: JSON.stringify(body),
              });
              updateTrack(track);
              done?.();
            })
          }
        />
      );
    const create = () => edit({ kind: "new" });
    if (!item && !panel) return <Welcome create={create} readOnly={readOnly} />;
    return (
      <>
        {item && (
          <SessionRail
            readOnly={readOnly || awaitingDetail}
            items={items}
            events={eventsById}
            session={item}
            creating={panel?.kind === "new"}
            locked={!!panel}
            search={search}
            create={create}
            select={chooseSession}
          />
        )}
        <div className="actMain" ref={main}>{renderSession()}</div>
      </>
    );
  }

  const showHomeStatus = !view || (live && !cameraReady);
  return (
    <section
      className="activities"
      data-read-only={readOnly ? "" : undefined}
      aria-label="Sessions and runs"
      onKeyDown={(e) => {
        if (e.key === "Escape" && panel && !saving) edit();
      }}
    >
      <header>
        <button
          disabled={blocked}
          aria-pressed={tab === "sessions"}
          onClick={() => changeTab("sessions")}
        >
          <CalendarDays size={17} /> Sessions
        </button>
        <button
          disabled={blocked}
          aria-pressed={tab === "tracks"}
          onClick={() => changeTab("tracks")}
        >
          <MapIcon size={17} /> Track library
        </button>
        <div className="push" />
        {tab === "sessions" && (
          <>
            {desktop && !live && (
              <button
                className="cameraEntry"
                disabled={blocked}
                onClick={openCamera}
                title={
                  session
                    ? "Preview a camera for this session."
                    : "Create a session to use the camera."
                }
              >
                <Radio size={16} /> Live camera
              </button>
            )}
            <VideoPicker
              className="actImport"
              disabled={blocked}
              onPick={(file) => importVideo(file)}
              title="Drop a video to create a new session and Run 1."
            >
              New session from video
            </VideoPicker>
            <button
              className="trashOpen"
              disabled={blocked}
              onClick={() =>
                void act(async () => {
                  const entries = await api<TrashEntry[]>("/activity-trash");
                  setTrash({ kind: "list", entries });
                })
              }
            >
              <Trash2 size={16} /> Trash
            </button>
          </>
        )}
      </header>
      {desktop && !(view && saving) && (!live || missing) && (
        <CameraSessionRecovery
          key={missing}
          sessionId={missing}
          showStatus={tab === "sessions"}
          rejoin={rejoin}
          onLoaded={updateSession}
        />
      )}
      {trash && (
        <ActivityTrash
          panel={trash}
          sessions={items}
          close={() => setTrash(undefined)}
          move={moveToTrash}
          restore={restore}
        />
      )}
      {undo && tab === "sessions" && !panel && (
        <div role="status" className="actBar trashNotice">
          <div>
            <strong translate="no">{undo.name}</strong>
            {" · "}
            <span>Moved to Trash</span>
          </div>
          <button disabled={blocked} onClick={() => restore(undo.id)}>
            <Undo2 size={15} /> Undo
          </button>
          <button
            disabled={blocked}
            aria-label="Close"
            onClick={() => setUndo(undefined)}
          >
            <X size={14} />
          </button>
        </div>
      )}
      {drag && !blocked && (
        <div className="drop-screen">
          <Upload size={40} />
          {drag === "run"
            ? "Drop a video to add a new run to this session."
            : "Drop a video to create a new session and Run 1."}
        </div>
      )}
      {transfer != null && <progress aria-label="Upload video" max={1} value={transfer} />}
      {showHomeStatus && error && (
        <div className="banner warn" role="alert">
          <span>{error}</span>
          {readOnly && <span>Sessions are read-only.</span>}
          <button
            onClick={() => {
              edit();
              refreshCatalogue();
            }}
          >
            Reload
          </button>
        </div>
      )}
      {showHomeStatus && !error && (saving || !homeReady) && (
        <p className="actStatus" role="status">
          {readOnly ? "Loading events and tracks. Sessions are read-only." : "Working…"}
        </p>
      )}
      {owner && (
        <Suspense fallback={<p role="status">Working…</p>}>
          <LiveCamera
            key={owner.id}
            session={owner}
            rejoin={rejoin}
            done={(next, runId) => {
              backToRuns(runId);
              if (next === "refresh") {
                refreshCatalogue();
              } else if (next) {
                updateSession(next);
              }
            }}
          />
        </Suspense>
      )}
      {(view?.kind === "results" || view?.kind === "report") && (
        <Suspense fallback={<p role="status">Working…</p>}>
          {view.kind === "results" ? (
            <RunResults key={view.runId} owner={view} readOnly={readOnly} back={() => backToRuns()} />
          ) : (
            <SavedReport
              key={view.linkId}
              source={view}
              readOnly={readOnly}
              sources={session?.id === view.sessionId
                ? session.runs.find((run) => run.id === view.runId)?.sources : undefined}
              back={(refresh) => {
                backToRuns();
                if (refresh) refreshCatalogue();
              }}
            />
          )}
        </Suspense>
      )}
      {(homeReady || canBrowse) && !view && (
        <fieldset className="actBody" disabled={saving || disabled}>
          {renderHome()}
        </fieldset>
      )}
    </section>
  );
}
