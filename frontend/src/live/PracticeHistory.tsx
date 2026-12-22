import { type ReactNode, useEffect, useRef, useState } from "react";
import {
  CarFront,
  Check,
  GripVertical,
  Pencil,
  Plus,
  Undo2,
} from "lucide-react";
import { api } from "../api";
import { tr } from "../locale/Language";
import "./vehicleLibrary.css";

type Stint = {
  id: string;
  run: string;
  vehicle: number;
  vehicle_id: string;
  tracks: { id: string; method: string }[];
  corrections: { previous: number; vehicle: number }[];
  review: boolean;
  can_learn?: boolean;
  confirmed?: boolean;
  suggestion?: string;
  reason: string | null;
  laps: { number: number; duration: number }[];
};
type Identity = {
  examples?: number;
  id: string;
  name: string;
  number: number | null;
};
type Library = { entries: Stint[]; identities: Identity[] };
type Change = {
  stint: string;
  previous: number;
  revision: number;
  learn?: boolean;
  undo?: boolean;
  target: string | null;
};
type Summary = { stints: number; cars: number };

// Keep closed panels out of the DOM, including each Stint's car picker.
function Disclosure({
  className,
  title,
  children,
  onOpen,
}: {
  className?: string;
  title: ReactNode;
  children: () => ReactNode;
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className={className}
      onToggle={(event) => {
        if (event.target !== event.currentTarget) return;
        setOpen(event.currentTarget.open);
        if (event.currentTarget.open) onOpen?.();
      }}
    >
      <summary>{title}</summary>
      {open && children()}
    </details>
  );
}

const dragType = "application/x-rc-stints";

function Photo({ src }: { src: string }) {
  const [failed, fail] = useState(false);
  return (
    <span className="carPhoto">
      {failed ? (
        <>
          <CarFront size={23} />
          <small>No photo</small>
        </>
      ) : (
        <img
          alt=""
          draggable={false}
          loading="lazy"
          src={src}
          onError={() => fail(true)}
        />
      )}
    </span>
  );
}

export default function PracticeHistory({
  session,
  runNames,
}: {
  session: string;
  runNames: Record<string, string>;
}) {
  const path = "/practice/" + session;
  const [data, setData] = useState<Library>({ entries: [], identities: [] });
  const { entries, identities } = data;
  const [summary, setSummary] = useState<Summary>();
  const [requested, requestDetails] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, select] = useState<string[]>([]);
  const [undo, setUndo] = useState<Change[]>([]);
  const dragging = useRef<string[]>([]);
  const [over, setOver] = useState("");
  const [edit, setEdit] = useState<Identity | null>();
  const [name, setName] = useState("");
  const [filter, setFilter] = useState("");
  const [revision, reload] = useState(0);
  const [notice, setNotice] = useState("");
  useEffect(() => {
    const c = new AbortController();
    setBusy(true);
    const fetchData = requested
      ? api<Library>(path + "/identities", { signal: c.signal })
      : api<Summary>(path + "/identities/summary", { signal: c.signal });
    fetchData
      .then((result) => {
        if (!c.signal.aborted) {
          setError("");
          if ("stints" in result) {
            setSummary(result);
            return;
          }
          setSummary(undefined);
          setData(result);
          select([]);
          setUndo([]);
          setNotice("");
          setFilter("");
        }
      })
      .catch((e: Error) => {
        if (!c.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!c.signal.aborted) setBusy(false);
      });
    return () => c.abort();
  }, [path, revision, requested]);

  const ordinal = new Map(entries.map((e, i) => [e.id, i + 1]));
  const byId = new Map(identities.map((c) => [c.id, c]));
  const groups = new Map<string, Stint[]>();
  for (const entry of entries) {
    const group = groups.get(entry.vehicle_id) ?? [];
    group.push(entry);
    groups.set(entry.vehicle_id, group);
  }
  const label = (c: Identity) => c.name || tr("Car") + " " + c.number;
  const photo = (id: string) => "/api" + path + "/photos/" + id;
  const chosen = entries.filter((e) => selected.includes(e.id));
  const shown = entries.filter((e) => !filter || e.vehicle_id === filter);
  async function write(method: string, body: unknown) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await api<Library>(path + "/identities", {
        method,
        body: JSON.stringify(body),
      });
      setData(result);
      return result;
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function move(changes: Change[], restore = false) {
    if (busy || !changes.length) return;
    const result = await write("PATCH", { changes });
    if (!result) return;
    const previous = new Map(entries.map((e) => [e.id, e]));
    const moved = new Set(changes.map((c) => c.stint));
    setUndo(
      restore
        ? []
        : result.entries
            .filter(
              (e) =>
                moved.has(e.id) &&
                (previous.get(e.id)?.vehicle_id !== e.vehicle_id ||
                  !!previous.get(e.id)?.confirmed !== !!e.confirmed ||
                  previous.get(e.id)?.review !== e.review),
            )
            .map((e) => ({
              stint: e.id,
              previous: e.vehicle,
              revision: e.corrections.length,
              target: previous.get(e.id)!.vehicle_id,
              undo: true,
            })),
    );
    setNotice(
      restore ? "Previous assignments restored." : "Car assignments saved.",
    );
    select([]);
    setFilter("");
    setOver("");
  }
  function assign(items: Stint[], target: string | null, confirm = false) {
    void move(
      items
        .filter((e) => e.reason && (e.vehicle_id !== target || confirm))
        .map((e) => ({
          stint: e.id,
          previous: e.vehicle,
          revision: e.corrections.length,
          target,
        })),
    );
  }
  function feedback(learn: boolean) {
    void move(
      chosen
        .filter((e) => e.can_learn && !!e.confirmed !== learn)
        .map((e) => ({
          stint: e.id,
          previous: e.vehicle,
          revision: e.corrections.length,
          target: e.vehicle_id,
          learn,
        })),
    );
  }
  async function save() {
    if (busy || !name.trim()) return;
    if (
      await write("POST", {
        vehicle: edit?.id ?? null,
        previous: edit?.name ?? "",
        name: name.trim(),
      })
    ) {
      setEdit(undefined);
      setName("");
      setNotice("Identity saved.");
    }
  }
  const warning = error && (
    <div className="vlBar" role="alert">
      <span className="vlError">{error}</span>
      <button disabled={busy} onClick={() => reload(revision + 1)}>
        Refresh library
      </button>
    </div>
  );
  const counts = summary ?? { cars: groups.size, stints: entries.length };
  const load = () => requestDetails(true);
  if (!counts.stints) return warning || null;
  return (
    <section className="practiceHistory vl">
      <Disclosure
        onOpen={load}
        title={
          <>
            <CarFront size={18} />
            <b>Vehicle library</b>
            <span>
              {counts.cars} <span>cars</span> · {counts.stints}{" "}
              <span>Stints</span>
            </span>
          </>
        }
      >
        {() =>
          entries.length ? (
            <>
              <p className="actHint">
                Drag a stint to a car, or select several and choose Assign. All
                their laps move together. Assigned photos train local ReID.
                Suggestions need your approval.
              </p>
              <div className="vlBar">
                <select
                  aria-label="Filter by car"
                  value={filter}
                  onChange={(e) => {
                    setFilter(e.target.value);
                    select([]);
                  }}
                >
                  <option value="">All cars</option>
                  {identities
                    .filter((c) => groups.has(c.id))
                    .map((c) => (
                      <option key={c.id} value={c.id} translate="no">
                        {label(c)}
                      </option>
                    ))}
                </select>
                <span>
                  {chosen.length} <span>selected</span> ·{" "}
                  {chosen.reduce((n, e) => n + e.laps.length, 0)}{" "}
                  <span>laps</span>
                </span>
                {!!chosen.length && (
                  <button onClick={() => select([])}>Clear selection</button>
                )}
                {!!undo.length && (
                  <button disabled={busy} onClick={() => void move(undo, true)}>
                    <Undo2 size={14} />
                    Undo assignment
                  </button>
                )}
                <button
                  className="vlAdd"
                  disabled={busy}
                  onClick={() => {
                    setEdit(null);
                    setName("");
                  }}
                >
                  <Plus size={15} />
                  New identity
                </button>
              </div>
              <div className="vlBar vlLearn">
                <span>Local ReID</span>
                <span>
                  {identities.reduce((n, c) => n + (c.examples ?? 0), 0)}{" "}
                  <span>training photos</span>
                </span>
                {identities.filter((c) => c.examples).length < 2 && (
                  <small>
                    Confirm photos of two different cars to get suggestions.
                  </small>
                )}
                {chosen.some((e) => e.can_learn && !e.confirmed) && (
                  <button disabled={busy} onClick={() => feedback(true)}>
                    Confirm current identities
                  </button>
                )}
                {chosen.some((e) => e.confirmed) && (
                  <button disabled={busy} onClick={() => feedback(false)}>
                    Remove from training
                  </button>
                )}
                {chosen.length === 1 && chosen[0].suggestion && (
                  <button
                    disabled={busy}
                    onClick={() => assign(chosen, chosen[0].suggestion!)}
                  >
                    <span>Accept suggestion</span>{" "}
                    <b translate="no">
                      {label(byId.get(chosen[0].suggestion)!)}
                    </b>
                  </button>
                )}
              </div>
              {edit !== undefined && (
                <div className="vlBar vlEdit">
                  <input
                    autoFocus
                    maxLength={60}
                    placeholder="Car name"
                    aria-label="Car name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                        e.preventDefault();
                        void save();
                      }
                      if (e.key === "Escape") setEdit(undefined);
                    }}
                  />
                  <button
                    disabled={busy || !name.trim()}
                    onClick={() => void save()}
                  >
                    Save identity
                  </button>
                  <button disabled={busy} onClick={() => setEdit(undefined)}>
                    Cancel
                  </button>
                  <small>
                    Named cars are available in other sessions on this device.
                  </small>
                </div>
              )}
              {warning}
              <div role="status" className="vlNotice">
                {notice}
              </div>
              <div className="vlLayout">
                <div className="vlGrid">
                  {shown.map((e) => {
                    const active = selected.includes(e.id);
                    return (
                      <button
                        type="button"
                        key={e.id}
                        className="vlTile"
                        aria-pressed={active}
                        disabled={busy || !e.reason}
                        draggable={!busy && !!e.reason}
                        onClick={() =>
                          select(
                            active
                              ? selected.filter((id) => id !== e.id)
                              : [...selected, e.id],
                          )
                        }
                        onDragStart={(event) => {
                          const ids = active ? selected : [e.id];
                          dragging.current = ids;
                          event.dataTransfer.effectAllowed = "move";
                          event.dataTransfer.setData(
                            dragType,
                            JSON.stringify(ids),
                          );
                        }}
                        onDragEnd={() => {
                          dragging.current = [];
                          setOver("");
                        }}
                      >
                        <Photo src={photo(e.id)} />
                        <span className="vlGrip">
                          {active ? (
                            <Check size={16} />
                          ) : (
                            <GripVertical size={15} />
                          )}
                        </span>
                        <strong translate="no">
                          {label(byId.get(e.vehicle_id)!)}
                        </strong>
                        <small translate="no">{runNames[e.run]}</small>
                        <small>
                          <span>Stint</span> {ordinal.get(e.id)} ·{" "}
                          {e.laps.length} <span>laps</span>
                        </small>
                        {e.confirmed && (
                          <small className="vlConfirmed">
                            <Check size={13} /> <span>Confirmed</span>
                          </small>
                        )}
                        {e.suggestion && (
                          <em>
                            <span>Suggested car</span>{" "}
                            <b translate="no">
                              {label(byId.get(e.suggestion)!)}
                            </b>
                          </em>
                        )}
                        {e.review && <em>Check identity</em>}
                        {!e.reason && <em>On track</em>}
                      </button>
                    );
                  })}
                </div>
                <div className="vlTargets">
                  {identities.map((c) => {
                    const group = groups.get(c.id) ?? [];
                    const times = group.flatMap((e) =>
                      e.laps.map((l) => l.duration),
                    );
                    const best = times.reduce(
                      (a, b) => Math.min(a, b),
                      Infinity,
                    );
                    return (
                      <div
                        key={c.id}
                        className={
                          "vlTarget" + (over === c.id ? " vlOver" : "")
                        }
                        onDragOver={(event) => {
                          if (
                            !busy &&
                            event.dataTransfer.types.includes(dragType)
                          ) {
                            event.preventDefault();
                            event.stopPropagation();
                            event.dataTransfer.dropEffect = "move";
                            setOver(c.id);
                          }
                        }}
                        onDragLeave={(event) => {
                          if (
                            !event.currentTarget.contains(
                              event.relatedTarget as Node,
                            )
                          )
                            setOver("");
                        }}
                        onDrop={(event) => {
                          if (!event.dataTransfer.types.includes(dragType))
                            return;
                          event.preventDefault();
                          event.stopPropagation();
                          setOver("");
                          if (
                            event.dataTransfer.getData(dragType) ===
                            JSON.stringify(dragging.current)
                          )
                            assign(
                              entries.filter((e) =>
                                dragging.current.includes(e.id),
                              ),
                              c.id,
                            );
                        }}
                      >
                        {group.length > 0 ? (
                          <Photo key={group[0].id} src={photo(group[0].id)} />
                        ) : (
                          <CarFront size={22} />
                        )}
                        <div>
                          <b translate="no">{label(c)}</b>
                          <small>
                            {c.name && c.number && "#" + c.number + " · "}
                            {times.length} <span>laps</span>
                          </small>
                          {!!c.examples && (
                            <small>
                              {c.examples} <span>training photos</span>
                            </small>
                          )}
                          {isFinite(best) && (
                            <small className="vlBest">
                              <span>Best lap</span> {best.toFixed(3)} s
                            </small>
                          )}
                        </div>
                        <button
                          aria-label="Rename car"
                          title="Rename car"
                          disabled={busy}
                          onClick={() => {
                            setEdit(c);
                            setName(c.name);
                          }}
                        >
                          <Pencil size={14} />
                        </button>
                        {!!selected.length && (
                          <button
                            className="vlAssign"
                            disabled={
                              busy || !chosen.some((e) => e.vehicle_id !== c.id)
                            }
                            onClick={() => assign(chosen, c.id)}
                          >
                            Assign
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            warning || <span>Loading vehicle library...</span>
          )
        }
      </Disclosure>
      <Disclosure
        className="vlHistory"
        onOpen={load}
        title={
          <>
            <b>Practice history</b> · {counts.stints} <span>Stints</span>
          </>
        }
      >
        {() => (
          <>
            {warning}
            {busy && !entries.length && <span>Loading vehicle library...</span>}
            {entries.map((e, i) => (
              <Disclosure
                className="actAssets"
                key={e.id}
                title={
                  <>
                    <span translate="no">{runNames[e.run]}</span> ·{" "}
                    <span>Stint</span> {i + 1} ·{" "}
                    <span translate="no">{label(byId.get(e.vehicle_id)!)}</span>{" "}
                    · {e.laps.length} <span>laps</span>
                    {["interrupted", "disconnected", "gap"].includes(
                      e.reason ?? "",
                    ) && <strong>Interrupted</strong>}
                    {e.review && <strong>Check identity</strong>}
                  </>
                }
              >
                {() => (
                  <div className="actBar">
                    <label>
                      <span>Assign car</span>{" "}
                      <select
                        aria-label="Assign car"
                        disabled={busy || !e.reason}
                        value={e.vehicle_id}
                        onChange={(ev) => assign([e], ev.target.value || null)}
                      >
                        {identities.map((c) => (
                          <option key={c.id} value={c.id} translate="no">
                            {label(c)}
                          </option>
                        ))}
                        <option value="">New car identity</option>
                      </select>
                    </label>
                    {e.review && (
                      <button
                        disabled={busy || !e.reason}
                        onClick={() => assign([e], e.vehicle_id, true)}
                      >
                        Confirm car
                      </button>
                    )}
                    {e.tracks.length > 1 && (
                      <small>
                        <span>Joined tracks</span> · {e.tracks.length}
                      </small>
                    )}
                    {e.laps.map((l) => (
                      <span key={l.number}>
                        <small>{l.number}</small>{" "}
                        <b>{l.duration.toFixed(3)} s</b>
                      </span>
                    ))}
                  </div>
                )}
              </Disclosure>
            ))}
          </>
        )}
      </Disclosure>
    </section>
  );
}
