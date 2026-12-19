import { useEffect, useState, useRef, lazy, Suspense } from "react";
import {
  CalendarDays,
  Flag,
  Map as MapIcon,
  Plus,
  Radio,
  Upload,
  MapPin,
  Trophy,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import { api } from "../api";
import {
  mapSources,
  localDate,
  nextSessionName,
  sessionKinds,
  updated,
  revisions,
  type Activity,
  type RaceEvent,
  type Run,
  type Track,
} from "./model";
import {
  SessionForm,
  RunForm,
  LinkForm,
  type UploadVideo,
} from "./ActivityForms";
import TrackLibrary, { TrackMap } from "./TrackLibrary";
import { RecordingMatch } from "./TrackMatch";
import CameraAlignment from "./CameraAlignment";
import PracticeHistory from "../live/PracticeHistory";
import { cameraRead } from "../live/cameraRead";
import RunList from "./RunList";
import ActivityTrash, {
  type TrashPanel,
  type TrashEntry,
} from "./ActivityTrash";
import "./activities.css";

const RunWorkbench = lazy(() => import("../analysis/workbench/RunWorkbench"));
const LiveCamera = lazy(() => import("../live/LiveCamera"));

type Panel =
  | { kind: "new"; camera?: boolean }
  | { kind: "edit" }
  | { kind: "event"; event: RaceEvent }
  | { kind: "run"; run?: Run }
  | { kind: "link"; run: Run };

export type HomeTab = "sessions" | "tracks";
type Props = {
  desktop: boolean;
  tab: HomeTab;
  changeTab: (tab: HomeTab) => void;
  disabled: boolean;
  onSaving: (saving: boolean) => void;
  selected?: string;
  select: (id: string) => void;
  upload: UploadVideo;
  open: (id: string, session: Activity) => Promise<void>;
};

export default function ActivityWorkspace({
  desktop,
  upload,
  tab,
  changeTab,
  disabled,
  onSaving,
  selected,
  select,
  open,
}: Props) {
  const [items, setItems] = useState<Activity[]>([]);
  const [events, setEvents] = useState<RaceEvent[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [query, search] = useState("");
  const [panel, setPanel] = useState<Panel>();
  const [trash, setTrash] = useState<TrashPanel>();
  const [review, setReview] = useState<Run>();
  const [live, setLive] = useState(false);
  const [retryingCamera, setRetryingCamera] = useState(false);
  const [undo, setUndo] = useState<{ id: string; name: string }>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [attempt, reload] = useState(0);
  const [ready, setReady] = useState(false);
  const session = items.find((item) => item.id === selected) ?? items[0];

  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    setBusy(true);
    setError("");
    setReady(false);
    Promise.all([
      api<Activity[]>("/activities", { signal }),
      api<RaceEvent[]>("/events", { signal }),
      api<Track[]>("/track-library", { signal }),
    ])
      .then(([activities, events, tracks]) => {
        if (signal.aborted) return;
        setItems(activities);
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

  // Only the desktop app has a live camera. Return to one that is still on,
  // for example after a reload, so that it never runs out of sight.
  useEffect(() => {
    if (!desktop || live) return;
    return cameraRead<{ activity_id?: string }>(
      "/live",
      (camera) => {
        setRetryingCamera(false);
        if (camera.activity_id) {
          select(camera.activity_id);
          setLive(true);
        }
      },
      () => setRetryingCamera(true),
    );
  }, [desktop, live, select]);

  function edit(next?: Panel) {
    setPanel(next);
    setError("");
  }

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

  function save(path: string, body: object, method: "POST" | "PUT" = "POST") {
    void act(async () => {
      const data = path ? { ...body, version: session!.version } : body;
      const next = await api<Activity>("/activities" + path, {
        method,
        body: JSON.stringify(data),
      });
      setItems((prev) => updated(prev, next));
      select(next.id);
      search("");
      if (panel?.kind === "new" && panel.camera) setLive(true);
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
        setItems((prev) =>
          prev.map((item) => (item.id === target.id ? remaining : item)),
        );
      } else {
        const next = items.filter((item) => item.id !== target.id);
        setItems(next);
        select(next[0]?.id ?? "");
        search("");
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
      setItems((prev) => updated(prev, restored));
      select(restored.id);
      search("");
    });
  }

  const event = events.find((e) => e.id === session?.event_id);
  const map = revisions(tracks).find(
    (r) => r.id === session?.track_revision_id,
  );
  const needle = query.trim().toLowerCase();
  const visible = !needle
    ? items
    : items.filter((item) =>
        [
          item.name,
          item.track_name,
          item.date,
          events.find((e) => e.id === item.event_id)?.name,
        ].some((value) => value?.toLowerCase().includes(needle)),
      );
  const welcome = !items.length && !panel;
  const locked = disabled || busy || !ready || !!trash || live || !!review;
  const blocked = locked || !!panel;
  const file = useRef<HTMLInputElement>(null);
  const runFile = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState<"run" | "session">();
  const [transfer, progress] = useState<number>();
  function importVideo(files: FileList, into?: Activity) {
    if (
      locked ||
      !files.length ||
      (panel && (panel.kind !== "run" || panel.run))
    )
      return;
    if (files.length !== 1) return setError("Import one video at a time.");
    const video = files[0];
    const path = into
      ? "/activities/" + into.id + "/runs/import"
      : "/activities/import";
    const draft = into
      ? { version: into.version }
      : { name: nextSessionName(items), date: localDate() };
    void act(async () => {
      progress(0);
      try {
        const asset = await upload(video, progress);
        const saved = await api<Activity>(path, {
          method: "POST",
          body: JSON.stringify({ ...draft, asset_id: asset.id }),
        });
        // Both import endpoints append one complete Run to the submitted version.
        const source = saved.runs[into?.runs.length ?? 0]?.sources[0];
        if (!source || source.asset_id !== asset.id)
          throw new Error("The new run could not be found.");
        setItems((prev) => updated(prev, saved));
        select(saved.id);
        changeTab("sessions");
        search("");
        await open(source.id, saved);
      } finally {
        progress(undefined);
      }
    });
  }
  const target = (e: DragEvent) =>
    session && e.target instanceof Element && e.target.closest(".actMain")
      ? "run"
      : "session";
  useEffect(() => {
    const over = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      if (
        !blocked &&
        tab === "sessions" &&
        !document.querySelector("dialog[open]")
      )
        setDrag(target(e));
    };
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) setDrag(undefined);
    };
    const drop = (e: DragEvent) => {
      e.preventDefault();
      setDrag(undefined);
      if (
        tab !== "sessions" ||
        !e.dataTransfer ||
        document.querySelector("dialog[open]")
      )
        return;
      importVideo(
        e.dataTransfer.files,
        target(e) === "run" ? session : undefined,
      );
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
                onClick={() => {
                  if (session) setLive(true);
                  else edit({ kind: "new", camera: true });
                }}
                title={
                  session
                    ? "Preview a camera for this session."
                    : "Create a session to use the camera."
                }
              >
                <Radio size={16} /> Live camera
              </button>
            )}
            <input
              type="file"
              hidden
              ref={file}
              accept=".mp4,.mov,.avi,.webm,.mkv"
              onChange={(e) => {
                if (e.target.files) importVideo(e.target.files);
                e.target.value = "";
              }}
            />
            <button
              className="actImport"
              disabled={blocked}
              onClick={() => file.current?.click()}
              title="Drop a video to create a new session and Run 1."
            >
              <Upload size={16} /> New session from video
            </button>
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
      {desktop && !live && retryingCamera && tab === "sessions" && (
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
              reload((n) => n + 1);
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
      {ready && live && session && (
        <Suspense fallback={<p role="status">Working…</p>}>
          <LiveCamera
            session={session}
            rejoin={select}
            done={(next) => {
              setLive(false);
              if (next) {
                setItems((prev) => updated(prev, next));
                select(next.id);
              }
            }}
          />
        </Suspense>
      )}
      {ready && !live && review && session && (
        <Suspense fallback={<p>Working…</p>}>
          <RunWorkbench
            title={review.name}
            base={`/practice/${session.id}/runs/${review.id}`}
            back={() => setReview(undefined)}
          />
        </Suspense>
      )}
      {ready && !live && !review && (
        <fieldset className="actBody" disabled={busy || disabled}>
          {tab === "tracks" ? (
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
          ) : welcome ? (
            <div className="actWelcome">
              <div>
                <CalendarDays size={30} />
                <h1>Start your first session</h1>
                <p>
                  One practice or race day is a session. Add a run each time you
                  drive. You can link recordings later.
                </p>
                <button className="cta" onClick={() => edit({ kind: "new" })}>
                  <Plus size={18} /> New session
                </button>
              </div>
              <svg viewBox="0 0 460 300" aria-hidden="true">
                <defs>
                  <path
                    id="circuit"
                    d="M95 245 H350 Q410 245 410 185 V95 Q410 50 365 50 H330 Q280 50 280 100 V125 C280 185 200 185 200 125 V105 Q200 55 150 55 H100 Q50 55 50 105 V200 Q50 245 95 245 Z"
                  />
                </defs>
                <g fill="none">
                  <use href="#circuit" stroke="var(--line)" strokeWidth="54" />
                  <use href="#circuit" stroke="var(--inset)" strokeWidth="51" />
                  <use
                    href="#circuit"
                    stroke="var(--border-strong)"
                    strokeDasharray="4 6"
                    strokeWidth="2"
                  />
                  <path
                    d="M105 227 C225 227 262 262 342 249 S390 190 415 109 S269 42 291 105 S188 211 186 121 S95 68 71 93 S0 227 105 227"
                    stroke="var(--grid-mark)"
                    strokeWidth="3"
                  />
                </g>
                <path
                  d="M146 217 l25 11 -26 9 5 -10Z"
                  fill="var(--grid-mark)"
                />
                <path
                  d="M214 220v50 M224 220v50"
                  stroke="var(--text)"
                  strokeWidth="5"
                  strokeDasharray="5 5"
                />
                <path
                  d="M219 225v45"
                  stroke="var(--text)"
                  strokeWidth="5"
                  strokeDasharray="5 5"
                />
              </svg>
            </div>
          ) : (
            <>
              {items.length > 0 && (
                <div className="actRail sessionRail">
                  <select
                    className="actCompact"
                    aria-label="Choose a session"
                    disabled={!!panel}
                    value={session?.id}
                    onChange={(e) => select(e.target.value)}
                  >
                    {items.map((item) => (
                      <option key={item.id} value={item.id} translate="no">
                        {item.name} · {item.date}
                      </option>
                    ))}
                  </select>
                  <button
                    className="cta"
                    disabled={!!panel}
                    onClick={() => edit({ kind: "new" })}
                  >
                    <Plus size={16} />
                    New session
                  </button>
                  {items.length > 1 && (
                    <input
                      type="search"
                      placeholder="Find a session or track"
                      aria-label="Find a session or track"
                      value={query}
                      onChange={(e) => search(e.target.value)}
                    />
                  )}
                  {!visible.length && items.length > 0 && (
                    <small>No matching sessions</small>
                  )}
                  {visible.map((s) => (
                    <button
                      key={s.id}
                      disabled={!!panel}
                      className="actPick"
                      aria-pressed={s === session && panel?.kind !== "new"}
                      onClick={() => {
                        select(s.id);
                        edit();
                      }}
                    >
                      <strong translate="no">{s.name}</strong>
                      <small>
                        <time>{s.date}</time> ·{" "}
                        <span>{sessionKinds[s.kind]}</span>
                      </small>
                      {s.track_name && (
                        <small translate="no">{s.track_name}</small>
                      )}
                    </button>
                  ))}
                </div>
              )}
              <div className="actMain">
                {panel?.kind === "event" ? (
                  <form
                    className="actEdit"
                    onSubmit={(e) => {
                      e.preventDefault();
                      const name = String(
                        new FormData(e.currentTarget).get("name"),
                      ).trim();
                      if (!name) return;
                      void act(async () => {
                        const next = await api<RaceEvent>(
                          "/events/" + panel.event.id,
                          {
                            method: "PUT",
                            body: JSON.stringify({
                              name,
                              version: panel.event.version,
                            }),
                          },
                        );
                        setEvents((prev) => updated(prev, next));
                        edit();
                      });
                    }}
                  >
                    <h2>Rename event</h2>
                    <p>This name applies to every session in the event.</p>
                    <label>
                      Event name
                      <input
                        name="name"
                        required
                        maxLength={120}
                        defaultValue={panel.event.name}
                      />
                    </label>
                    <div className="actActions">
                      <button type="button" onClick={() => edit()}>
                        Cancel
                      </button>
                      <button className="cta">Save changes</button>
                    </div>
                  </form>
                ) : panel?.kind === "new" || panel?.kind === "edit" ? (
                  <SessionForm
                    current={panel.kind === "edit" ? session : undefined}
                    close={() => edit()}
                    tracks={tracks}
                    events={events}
                    act={act}
                    addEvent={(item) =>
                      setEvents((prev) => updated(prev, item))
                    }
                    save={(body) =>
                      panel.kind === "new"
                        ? save("", body)
                        : save("/" + session!.id, body, "PUT")
                    }
                  />
                ) : (
                  <>
                    <div className="actBar actOverview">
                      <div>
                        <small>
                          <time>{session.date}</time> ·{" "}
                          <span>{sessionKinds[session.kind]}</span>
                        </small>
                        <h2 translate="no">{session.name}</h2>
                        <div className="actMeta">
                          {(map || session.track_name) && (
                            <span translate="no">
                              <MapPin size={15} />
                              {map?.label || session.track_name}
                            </span>
                          )}
                          {event && (
                            <span translate="no">
                              <Trophy size={15} />
                              {event.name}
                            </span>
                          )}
                        </div>
                      </div>
                      {map && <TrackMap revision={map.revision} />}
                      {event && !panel && (
                        <button onClick={() => edit({ kind: "event", event })}>
                          Rename event
                        </button>
                      )}
                      {!panel && (
                        <>
                          <button onClick={() => edit({ kind: "edit" })}>
                            Edit session
                          </button>
                          <button
                            className="trashDelete"
                            title="Delete session"
                            aria-label="Delete session"
                            onClick={() =>
                              setTrash({ kind: "confirm", session })
                            }
                          >
                            <Trash2 size={16} />
                          </button>
                        </>
                      )}
                    </div>
                    {!panel && (
                      <RecordingMatch
                        key={"identify/" + session.id + "/" + session.version}
                        session={session}
                      />
                    )}
                    {map && !panel && (
                      <CameraAlignment
                        key={session.id + "/" + session.version}
                        session={session}
                        revision={map.revision}
                        act={act}
                      />
                    )}
                    {session.notes && (
                      <p className="actNotes" translate="no">
                        {session.notes}
                      </p>
                    )}
                    {panel?.kind === "run" ? (
                      <>
                        {desktop && !panel.run && (
                          <div className="actBar">
                            <button
                              onClick={() => {
                                edit();
                                setLive(true);
                              }}
                            >
                              <Radio size={16} />
                              Live run
                            </button>
                            <button onClick={() => runFile.current?.click()}>
                              <Upload size={16} />
                              Add run from video
                            </button>
                            <input
                              hidden
                              ref={runFile}
                              type="file"
                              accept=".mp4,.mov,.avi,.webm,.mkv"
                              onChange={(e) => {
                                if (e.target.files?.length) {
                                  edit();
                                  importVideo(e.target.files, session);
                                }
                              }}
                            />
                          </div>
                        )}
                        <RunForm
                          run={panel.run}
                          close={() => edit()}
                          save={(body) =>
                            save(
                              "/" +
                                session.id +
                                "/runs" +
                                (panel.run ? "/" + panel.run.id : ""),
                              body,
                              panel.run ? "PUT" : "POST",
                            )
                          }
                        />
                      </>
                    ) : panel?.kind === "link" ? (
                      <>
                        <h3 translate="no">{panel.run.name}</h3>
                        <LinkForm
                          upload={upload}
                          act={act}
                          close={() => edit()}
                          save={(body) =>
                            save(
                              "/" +
                                session.id +
                                "/runs/" +
                                panel.run.id +
                                "/sources",
                              body,
                            )
                          }
                        />
                      </>
                    ) : (
                      <>
                        <div className="actBar">
                          <h2>
                            <Flag size={16} />
                            <span>Runs</span>{" "}
                            <small>{session.runs.length}</small>
                          </h2>
                          <input
                            type="file"
                            hidden
                            ref={runFile}
                            accept=".mp4,.mov,.avi,.webm,.mkv"
                            onChange={(e) => {
                              if (e.target.files)
                                importVideo(e.target.files, session);
                              e.target.value = "";
                            }}
                          />
                          {desktop && (
                            <button
                              className="cameraEntry"
                              onClick={() => setLive(true)}
                            >
                              <Radio size={16} />
                              Live run
                            </button>
                          )}
                          <button
                            onClick={() => runFile.current?.click()}
                            title="Drop a video on this session to add a new run."
                          >
                            <Upload size={16} />
                            Add run from video
                          </button>
                          <button
                            className="cta"
                            onClick={() => edit({ kind: "run" })}
                          >
                            <Plus size={16} />
                            New run
                          </button>
                        </div>
                        {!session.runs.length && (
                          <p className="actHint">
                            Add one run for each outing. Link clips or cameras
                            to the same run.
                          </p>
                        )}
                        {desktop && session.runs.length > 0 && (
                          <PracticeHistory
                            key={session.id + "/" + session.version}
                            session={session.id}
                            runNames={Object.fromEntries(
                              session.runs.map((run) => [run.id, run.name]),
                            )}
                          />
                        )}
                        <RunList
                          timing={desktop ? setReview : undefined}
                          runs={session.runs}
                          move={(index) => {
                            const ids = session.runs.map((item) => item.id);
                            ids.splice(
                              index - 1,
                              2,
                              ids[index],
                              ids[index - 1],
                            );
                            save("/" + session.id + "/order", { ids }, "PUT");
                          }}
                          edit={(run) => edit({ kind: "run", run })}
                          trash={(run) =>
                            setTrash({ kind: "confirm", session, run })
                          }
                          linkVideo={(run) => edit({ kind: "link", run })}
                          open={(id) => void act(() => open(id, session))}
                        />
                      </>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </fieldset>
      )}
    </section>
  );
}
