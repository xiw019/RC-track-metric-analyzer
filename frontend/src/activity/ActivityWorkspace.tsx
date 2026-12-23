import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useState,
  useRef,
  useMemo,
  lazy,
  Suspense,
  type RefObject,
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
import {
  mapSources,
  localDate,
  nextSessionName,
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
import type { SessionSearch } from "./sessionSearch";
import { focusRun, type RunReturn } from "./runReturn";
import { cameraRead } from "../live/cameraRead";
import CameraSessionRecovery from "./CameraSessionRecovery";
import ActivityTrash, {
  type TrashPanel,
  type TrashEntry,
} from "./ActivityTrash";
import "./activities.css";

const RunWorkbench = lazy(() => import("../analysis/workbench/RunWorkbench"));
const LiveCamera = lazy(() => import("../live/LiveCamera"));

export type HomeTab = "sessions" | "tracks";
type View =
  | { kind: "live"; sessionId: string }
  | { kind: "timing"; sessionId: string; run: Run };
type Props = {
  desktop: boolean;
  tab: HomeTab;
  changeTab: (tab: HomeTab) => void;
  disabled: boolean;
  onSaving: (saving: boolean) => void;
  selected?: string;
  search: SessionSearch;
  returnTo: RefObject<RunReturn | null>;
  recover?: (activities: Activity[]) => void;
  cancelRecovery: () => void;
  select: (id: string) => void;
  open: (id: string, session: Activity) => Promise<void>;
};

export default function ActivityWorkspace({
  desktop,
  tab,
  changeTab,
  disabled,
  onSaving,
  selected,
  search,
  returnTo,
  recover,
  cancelRecovery,
  select,
  open,
}: Props) {
  const [catalogue, setItems] = useState<Activity[]>();
  const items = catalogue ?? [];
  const [events, setEvents] = useState<RaceEvent[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [panel, setPanel] = useState<Panel>();
  const [trash, setTrash] = useState<TrashPanel>();
  const [view, setView] = useState<View>();
  const live = view?.kind === "live";
  const [retryingCamera, setRetryingCamera] = useState(false);
  const [undo, setUndo] = useState<{ id: string; name: string }>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [attempt, reload] = useState(0);
  const [ready, setReady] = useState(false);
  const session = items.find((item) => item.id === selected) ?? items[0];
  // The home list can default to its first Session. A camera needs its exact owner.
  const owner = live ? items.find((item) => item.id === view.sessionId) : undefined;
  const missing = ready && live && !owner ? view.sessionId : undefined;

  function refreshCatalogue() {
    // A late job list must wait for the new links, even if only Events failed.
    setItems(undefined);
    setReady(false);
    reload((n) => n + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    setBusy(true);
    setError("");
    // Job recovery only needs the Session catalogue. Other libraries may fail.
    const activities = api<Activity[]>("/activities", { signal }).then((items) => {
      if (!signal.aborted) setItems(items);
    });
    Promise.all([
      activities,
      api<RaceEvent[]>("/events", { signal }),
      api<Track[]>("/track-library", { signal }),
    ])
      .then(([, events, tracks]) => {
        if (signal.aborted) return;
        setEvents(events);
        setTracks(tracks);
        setReady(true);
      })
      .catch((e) => {
        if (!signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!signal.aborted) setBusy(false);
      });
    return () => controller.abort();
  }, [attempt]);

  useEffect(() => {
    if (catalogue && !live) recover?.(catalogue);
  }, [catalogue, live, recover]);

  const rejoin = useCallback((sessionId: string) => {
    cancelRecovery();
    setPanel(undefined);
    setTrash(undefined);
    setView({ kind: "live", sessionId });
  }, [cancelRecovery]);

  const updateSession = useCallback((item: Activity) => {
    setItems((prev = []) => updated(prev, item));
  }, []);

  // While the catalogue catches up, keep checking for a stop or owner change.
  // Once the owner is known, LiveCamera takes over status reads.
  useEffect(() => {
    if (!desktop || (live && !missing)) return;
    return cameraRead<{ activity_id?: string }>(
      "/live",
      (camera) => {
        setRetryingCamera(false);
        if (!camera.activity_id) {
          if (missing) setView(undefined);
          return;
        }
        if (camera.activity_id === missing) return true;
        rejoin(camera.activity_id);
      },
      () => setRetryingCamera(true),
    );
  }, [desktop, live, missing, rejoin]);

  const edit = useCallback((next?: Panel) => {
    setPanel(next);
    setError("");
  }, []);

  const chooseSession = useCallback(
    (id: string) => {
      select(id);
      edit();
    },
    [select, edit],
  );

  const inFlight = useRef(false);
  async function act(job: () => Promise<void>) {
    if (busy || disabled || inFlight.current) return;
    inFlight.current = true;
    onSaving(true);
    setBusy(true);
    setError("");
    try {
      await job();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      inFlight.current = false;
      onSaving(false);
      setBusy(false);
    }
  }

  function selectSaved(next: Activity) {
    updateSession(next);
    select(next.id);
    search.set("");
  }

  function save(path: string, body: object, method: "POST" | "PUT" = "POST") {
    void act(async () => {
      const data = path ? { ...body, version: session.version } : body;
      const next = await api<Activity>("/activities" + path, {
        method,
        body: JSON.stringify(data),
      });
      selectSaved(next);
      if (panel?.kind === "new" && panel.camera)
        setView({ kind: "live", sessionId: next.id });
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

  const eventsById = useMemo(
    () => new Map(events.map((event) => [event.id, event])),
    [events],
  );
  const locked = disabled || busy || !ready || !!trash || !!view;
  const blocked = locked || !!panel;
  const main = useRef<HTMLDivElement>(null);
  // A camera recovery or a different Session takes precedence over a return.
  useLayoutEffect(() => {
    const target = returnTo.current;
    if (!target || !ready || busy) return;
    returnTo.current = null;
    if (
      !blocked &&
      main.current &&
      session?.id === target.sessionId &&
      document.activeElement === document.body
    )
      focusRun(main.current, target);
  }, [returnTo, ready, busy, blocked, session, view]);

  function backToRuns(sessionId: string, runId?: string) {
    returnTo.current = runId ? { sessionId, runId } : null;
    setView(undefined);
  }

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
  useEffect(() => {
    function target(e: DragEvent) {
      if (
        blocked ||
        tab !== "sessions" ||
        document.querySelector("dialog[open]")
      )
        return;
      return session &&
        e.target instanceof Element &&
        e.target.closest(".actMain")
        ? "run"
        : "session";
    }
    const over = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      setDrag(target(e));
    };
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) setDrag(undefined);
    };
    const drop = (e: DragEvent) => {
      e.preventDefault();
      setDrag(undefined);
      const into = target(e);
      const files = e.dataTransfer?.files;
      if (!into || !files?.length) return;
      if (files.length !== 1) return setError("Import one video at a time.");
      importVideo(files[0], into === "run" ? session : undefined);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  });
  function openCamera() {
    if (!session) return edit({ kind: "new", camera: true });
    edit();
    setView({ kind: "live", sessionId: session.id });
  }

  function renderSession() {
    const close = () => edit();
    const updateEvent = (next: RaceEvent) =>
      setEvents((prev) => updated(prev, next));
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
    return (
      <SessionView
        key={session.id}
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
        review={desktop ? (run) => setView({ kind: "timing", sessionId: session.id, run }) : undefined}
        open={(id) => void act(() => open(id, session))}
      />
    );
  }

  function renderHome() {
    if (tab === "tracks")
      return (
        <TrackLibrary
          tracks={tracks}
          library={mapSources(items)}
          publish={(path, body, done) =>
            void act(async () => {
              const track = await api<Track>("/track-library" + path, {
                method: "POST",
                body: JSON.stringify(body),
              });
              setTracks((prev) => updated(prev, track));
              done?.();
            })
          }
        />
      );
    const create = () => edit({ kind: "new" });
    if (!session && !panel) return <Welcome create={create} />;
    return (
      <>
        {session && (
          <SessionRail
            items={items}
            events={eventsById}
            session={session}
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

  return (
    <section
      className="activities"
      aria-label="Sessions and runs"
      onKeyDown={(e) => {
        if (e.key === "Escape" && panel && !busy) edit();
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
      {desktop && (!live || missing) && retryingCamera && tab === "sessions" && (
        <p role="status" className="actStatus">
          Camera service unavailable. Retrying…
        </p>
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
      {transfer != null && <progress max={1} value={transfer} />}
      {error && (
        <div className="banner warn" role="alert">
          <span>{error}</span>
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
      {busy && (
        <p className="actStatus" role="status">
          Working…
        </p>
      )}
      {missing && (
        <CameraSessionRecovery
          key={missing}
          sessionId={missing}
          onLoaded={updateSession}
        />
      )}
      {ready && owner && (
        <Suspense fallback={<p role="status">Working…</p>}>
          <LiveCamera
            key={owner.id}
            session={owner}
            rejoin={rejoin}
            done={(next, runId) => {
              backToRuns(owner.id, runId);
              select(owner.id);
              if (next === "refresh") {
                refreshCatalogue();
              } else if (next) {
                updateSession(next);
              }
            }}
          />
        </Suspense>
      )}
      {ready && view?.kind === "timing" && (
        <Suspense fallback={<p>Working…</p>}>
          <RunWorkbench
            title={view.run.name}
            source={{ kind: "timing", sessionId: view.sessionId, runId: view.run.id }}
            back={() => backToRuns(view.sessionId, view.run.id)}
          />
        </Suspense>
      )}
      {ready && !view && (
        <fieldset className="actBody" disabled={busy || disabled}>
          {renderHome()}
        </fieldset>
      )}
    </section>
  );
}
