import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  CalendarDays,
  FileVideo,
  Flag,
  Map as MapIcon,
  Plus,
  X,
} from "lucide-react";
import { api } from "../api";
import { LanguageSwitch } from "../locale/Language";
import type { Library } from "../types";
import {
  initialActivity,
  mapSources,
  recordingName,
  viewName,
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
import TrackLibrary from "./TrackLibrary";
import "./activities.css";

type Panel =
  | { kind: "new" | "edit" }
  | { kind: "event"; event: RaceEvent }
  | { kind: "run"; run?: Run }
  | { kind: "link"; run: Run };

type Props = {
  library: Library;
  upload: UploadVideo;
  current?: string;
  open: (id: string, label: string) => Promise<void>;
  close: () => void;
};

export default function ActivityWorkspace({
  library,
  upload,
  current,
  open,
  close,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [items, setItems] = useState<Activity[]>([]);
  const [events, setEvents] = useState<RaceEvent[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [active, select] = useState<string>();
  const [panel, setPanel] = useState<Panel>();
  const [mapping, setMapping] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [attempt, reload] = useState(0);
  const [ready, setReady] = useState(false);
  const session = items.find((item) => item.id === active);

  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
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
        select(
          (id) =>
            activities.find((s) => s.id === id)?.id ??
            initialActivity(activities, current)?.id,
        );
        setReady(true);
      })
      .catch((e) => {
        if (!signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!signal.aborted) setBusy(false);
      });
    return () => controller.abort();
  }, [attempt, current]);

  function edit(next?: Panel) {
    setPanel(next);
    setError("");
  }

  async function act(job: () => Promise<void>) {
    if (busy) return;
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

  function save(path: string, body: object, method: "POST" | "PUT" = "POST") {
    void act(async () => {
      const data = path ? { ...body, version: session!.version } : body;
      const next = await api<Activity>("/activities" + path, {
        method,
        body: JSON.stringify(data),
      });
      setItems((prev) => updated(prev, next));
      select(next.id);
      edit();
    });
  }

  const event = events.find((e) => e.id === session?.event_id);
  const map = revisions(tracks).find(
    (r) => r.id === session?.track_revision_id,
  );
  return (
    <dialog
      className="activities"
      ref={dialog}
      aria-label="Sessions and runs"
      onDragOver={(e) => {
        e.preventDefault();
        e.stopPropagation();
      }}
      onDrop={(e) => {
        e.preventDefault();
        e.stopPropagation();
      }}
      onCancel={(e) => {
        e.preventDefault();
        if (!busy || !ready) panel ? edit() : close();
      }}
    >
      <header>
        <button
          disabled={busy || !!panel}
          aria-pressed={!mapping}
          onClick={() => {
            edit();
            setMapping(false);
          }}
        >
          <CalendarDays size={16} />
          Sessions
        </button>
        <button
          disabled={busy || !!panel}
          aria-pressed={mapping}
          onClick={() => {
            edit();
            setMapping(true);
          }}
        >
          <MapIcon size={16} />
          Track library
        </button>
        <div className="push" />
        <LanguageSwitch />
        <button disabled={busy && ready} onClick={close} aria-label="Close">
          <X size={17} />
        </button>
      </header>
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
      {ready && (
        <fieldset className="actBody" disabled={busy}>
          {mapping ? (
            <TrackLibrary
              tracks={tracks}
              library={[...mapSources(items), ...library]}
              publish={(path, body) =>
                void act(async () => {
                  const track = await api<Track>("/track-library" + path, {
                    method: "POST",
                    body: JSON.stringify(body),
                  });
                  setTracks((prev) => updated(prev, track));
                })
              }
            />
          ) : (
            <>
              <div className="actRail">
                <button
                  className="cta"
                  disabled={!!panel}
                  onClick={() => edit({ kind: "new" })}
                >
                  <Plus size={16} />
                  New session
                </button>
                {items.map((s) => (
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
                  </button>
                ))}
              </div>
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
                ) : !session ? (
                  <>
                    <h2>Sessions and runs</h2>
                    <p>
                      Create a session for your next practice or race. Add a run
                      for each outing, with or without video.
                    </p>
                  </>
                ) : (
                  <>
                    <div className="actBar">
                      <div>
                        <small>
                          <time>{session.date}</time> ·{" "}
                          <span>{sessionKinds[session.kind]}</span>
                        </small>
                        <h2 translate="no">{session.name}</h2>
                        {event && <p translate="no">{event.name}</p>}
                        <p translate="no">{map?.label || session.track_name}</p>
                      </div>
                      {event && !panel && (
                        <button onClick={() => edit({ kind: "event", event })}>
                          Rename event
                        </button>
                      )}
                      {!panel && (
                        <button onClick={() => edit({ kind: "edit" })}>
                          Edit session
                        </button>
                      )}
                    </div>
                    {session.notes && (
                      <p className="actNotes" translate="no">
                        {session.notes}
                      </p>
                    )}
                    {panel?.kind === "run" ? (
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
                    ) : panel?.kind === "link" ? (
                      <>
                        <h3 translate="no">{panel.run.name}</h3>
                        <LinkForm
                          library={library}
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
                            Runs <small>{session.runs.length}</small>
                          </h2>
                          <button
                            className="cta"
                            onClick={() => edit({ kind: "run" })}
                          >
                            <Plus size={16} />
                            New run
                          </button>
                        </div>
                        {!session.runs.length && (
                          <p>
                            Add one run for each outing. Link clips or cameras
                            to the same run.
                          </p>
                        )}
                        {session.runs.map((run, i) => (
                          <section key={run.id} className="actRun">
                            <div className="actBar">
                              <h3>
                                <small>{String(i + 1).padStart(2, "0")}</small>{" "}
                                <span translate="no">{run.name}</span>
                              </h3>
                              {i > 0 && (
                                <button
                                  aria-label="Move run up"
                                  title="Move run up"
                                  onClick={() => {
                                    const ids = session.runs.map(
                                      (item) => item.id,
                                    );
                                    ids.splice(i - 1, 2, ids[i], ids[i - 1]);
                                    save(
                                      "/" + session.id + "/order",
                                      { ids },
                                      "PUT",
                                    );
                                  }}
                                >
                                  <ArrowUp size={14} />
                                </button>
                              )}
                              <button
                                onClick={() => edit({ kind: "run", run })}
                              >
                                Edit run
                              </button>
                              <button
                                onClick={() => edit({ kind: "link", run })}
                              >
                                <Plus size={14} />
                                Link video
                              </button>
                            </div>
                            {run.notes && (
                              <p className="actNotes" translate="no">
                                {run.notes}
                              </p>
                            )}
                            {run.sources.map((link) => (
                              <div className="actSource" key={link.id}>
                                <FileVideo size={16} />
                                <div>
                                  <strong translate="no">
                                    {recordingName(link.name)}
                                  </strong>
                                  <small>
                                    {link.start_frame == null &&
                                    link.end_frame == null ? (
                                      <span>Full video</span>
                                    ) : (
                                      <span translate="no">
                                        F{link.start_frame ?? 0} …{" "}
                                        {link.end_frame == null
                                          ? ""
                                          : "F" + link.end_frame}
                                      </span>
                                    )}
                                    {" · "}
                                    <span>
                                      {!link.available
                                        ? "Video unavailable"
                                        : link.tracked
                                          ? "Tracked"
                                          : "Video"}
                                    </span>
                                  </small>
                                </div>
                                <button
                                  disabled={!link.available}
                                  onClick={() =>
                                    void act(() =>
                                      open(
                                        link.id,
                                        viewName(session, run, link),
                                      ),
                                    )
                                  }
                                >
                                  Open run
                                </button>
                              </div>
                            ))}
                          </section>
                        ))}
                      </>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </fieldset>
      )}
    </dialog>
  );
}
