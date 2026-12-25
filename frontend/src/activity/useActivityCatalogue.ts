import { useCallback, useEffect, useMemo, useState } from "react";
import { api, apiResponse, ApiError } from "../api";
import {
  hasRuns, resumeJob, updated, type ActiveJob,
  type Activity, type RaceEvent, type SessionItem, type Track,
} from "./model";

type Libraries = { events: RaceEvent[]; tracks: Track[] };
const empty: Libraries = { events: [], tracks: [] };
type Snapshot<T> = { items: T[]; version: string | null };
type LibrarySnapshot = { events: Snapshot<RaceEvent>; tracks: Snapshot<Track> };

// Events and tracks outlive an editor visit. The next catalogue read only
// compares their versions. A local edit, a reload and signing out drop them.
let cache: LibrarySnapshot | null = null;
export function forgetLibraries() {
  cache = null;
}

export async function readSession(id: string, signal: AbortSignal) {
  const session = await api<Activity>("/activities/" + encodeURIComponent(id), { signal, cache: "no-store" });
  signal.throwIfAborted();
  if (session?.id !== id || !hasRuns(session)) throw new Error("Run source unavailable.");
  return session;
}

async function readLibraries(
  signal: AbortSignal,
  previous: LibrarySnapshot | null,
  versions?: Headers,
) {
  async function read<T>(path: string, header: string, cached?: Snapshot<T>) {
    if (cached?.version && versions?.get(header) === cached.version) return cached;
    const response = await apiResponse(path, { signal });
    const items: T[] = await response.json();
    return { items, version: response.headers.get(header) };
  }
  const [events, tracks] = await Promise.all([
    read("/events", "X-Events-Version", previous?.events),
    read("/track-library", "X-Tracks-Version", previous?.tracks),
  ]);
  return { events, tracks };
}

/** Session navigation can start before the libraries needed for editing. */
export function useActivityCatalogue(selected: string | undefined, jobs: ActiveJob[], browsing: boolean) {
  const [catalogue, setItems] = useState<SessionItem[]>();
  const updateSession = useCallback((item: Activity) => {
    setItems((prev = []) => updated(prev, item));
  }, []);
  // A detail read and a Run deletion both preserve the Session rail order.
  const replaceSession = useCallback((item: Activity) => {
    setItems((prev) => prev?.map((row) => row.id === item.id ? item : row));
  }, []);
  const removeSession = useCallback((id: string) => {
    setItems((prev) => prev?.filter((item) => item.id !== id));
  }, []);
  const [libraries, setLibraries] = useState<Libraries>();
  const [loadError, setLoadError] = useState("");
  const [attempt, reload] = useState(0);

  function refreshCatalogue() {
    // A late job list must wait for fresh links, even if only Events failed.
    forgetLibraries();
    setItems(undefined);
    setLibraries(undefined);
    setLoadError("");
    reload((n) => n + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const previous = cache;
    function refreshLibraries(versions?: Headers) {
      readLibraries(signal, previous, versions)
        .then(({ events, tracks }) => {
          if (signal.aborted) return;
          cache = events.version || tracks.version ? { events, tracks } : null;
          setLibraries({ events: events.items, tracks: tracks.items });
        })
        .catch((error) => {
          // A failed catalogue blocks navigation too. Keep that error visible.
          if (!signal.aborted) setLoadError((current) => current || error.message);
        });
    }

    apiResponse("/activities", {
      signal,
      headers: {
        "X-RC-Index": "1",
        ...(selected && { "X-RC-Selected": selected }),
        ...(previous && { "X-Check-Libraries": "1" }),
      },
    })
      .then(async (response) => {
        const items: SessionItem[] = await response.json();
        if (signal.aborted) return;
        setItems(items);
        if (previous) refreshLibraries(response.headers);
      })
      .catch((error) => {
        if (!signal.aborted) setLoadError(error.message);
      });
    // Cold starts and explicit retries keep all three reads parallel.
    if (!previous) refreshLibraries();
    return () => controller.abort();
    // Later selection and job changes fetch only the missing owner below.
  }, [attempt]);

  const item = catalogue?.find((row) => row.id === selected) ?? catalogue?.[0];
  const session = item && hasRuns(item) ? item : undefined;
  const recovery = catalogue && resumeJob(catalogue, jobs);
  const pendingOwner = recovery && "detailId" in recovery ? recovery.detailId : undefined;
  const detailId = browsing && !session && !jobs.length ? item?.id : pendingOwner;
  const [readError, setReadError] = useState("");
  useEffect(() => {
    setReadError("");
    if (!detailId) return;
    const controller = new AbortController();
    const { signal } = controller;
    readSession(detailId, signal).then(
      (detail) => { if (!signal.aborted) replaceSession(detail); },
      (error) => {
        if (signal.aborted) return;
        // A peer can remove the owner between the index and this job lookup.
        if (pendingOwner && error instanceof ApiError && error.response.status === 404)
          removeSession(pendingOwner);
        else setReadError(error.message);
      },
    );
    return () => controller.abort();
  }, [detailId, pendingOwner, replaceSession, removeSession]);

  const { events, tracks } = libraries ?? empty;
  const eventsById = useMemo(
    () => new Map(events.map((event) => [event.id, event])),
    [events],
  );
  return {
    catalogue,
    item,
    session,
    recovery,
    updateSession,
    replaceSession,
    removeSession,
    events,
    eventsById,
    tracks,
    loadError: readError || loadError,
    refreshCatalogue,
    homeReady: catalogue !== undefined && libraries !== undefined,
    updateEvent(event: RaceEvent) {
      forgetLibraries();
      setLibraries((prev) => prev && { ...prev, events: updated(prev.events, event) });
    },
    updateTrack(track: Track) {
      forgetLibraries();
      setLibraries((prev) => prev && { ...prev, tracks: updated(prev.tracks, track) });
    },
  };
}
