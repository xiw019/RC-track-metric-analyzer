import { useCallback, useEffect, useMemo, useState, type RefObject } from "react";
import { api, apiResponse } from "../api";
import type { Job } from "../types";
import {
  hasRuns, hasView, jobSources, updated,
  type Activity, type RaceEvent, type SessionItem, type Track,
} from "./model";

type Libraries = { events: RaceEvent[]; tracks: Track[] };
const empty: Libraries = { events: [], tracks: [] };
type Snapshot<T> = { items: T[]; version: string | null };
type LibrarySnapshot = { events: Snapshot<RaceEvent>; tracks: Snapshot<Track> };
export type LibraryCache = RefObject<LibrarySnapshot | null>;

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

function indexHeaders(selected: string | undefined, sources: string) {
  return {
    "X-RC-Index": "1",
    ...(selected && { "X-RC-Selected": selected }),
    ...(sources && { "X-RC-Source": sources }),
  };
}

/** Session navigation can start before the libraries needed for editing. */
export function useActivityCatalogue(
  cache: LibraryCache, selected: string | undefined, jobs: Job[], browsing: boolean,
) {
  const [catalogue, setItems] = useState<SessionItem[]>();
  const updateSession = useCallback((item: Activity) => {
    setItems((prev = []) => updated(prev, item));
  }, []);
  // A detail read and a Run deletion both preserve the Session rail order.
  const replaceSession = useCallback((item: Activity) => {
    setItems((prev) => prev?.map((row) => row.id === item.id ? item : row));
  }, []);
  const [requestedSources, setRequestedSources] = useState("");
  const sources = jobSources(jobs);
  const [libraries, setLibraries] = useState<Libraries>();
  const [loadError, setLoadError] = useState("");
  const [attempt, reload] = useState(0);

  function refreshCatalogue() {
    // A late job list must wait for fresh links, even if only Events failed.
    cache.current = null;
    setItems(undefined);
    setLibraries(undefined);
    setLoadError("");
    reload((n) => n + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const previous = cache.current;
    function refreshLibraries(versions?: Headers) {
      readLibraries(signal, previous, versions)
        .then(({ events, tracks }) => {
          if (signal.aborted) return;
          cache.current = events.version || tracks.version ? { events, tracks } : null;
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
        ...indexHeaders(selected, sources),
        ...(previous && { "X-Check-Libraries": "1" }),
      },
    })
      .then(async (response) => {
        const items: SessionItem[] = await response.json();
        if (signal.aborted) return;
        setRequestedSources(sources);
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
  }, [attempt, cache]);

  const item = catalogue?.find((row) => row.id === selected) ?? catalogue?.[0];
  const session = item && hasRuns(item) ? item : undefined;
  const loaded = useMemo(() => catalogue?.filter(hasRuns), [catalogue]);
  // Jobs can arrive after the home index. Ask the server for the first
  // usable link in queue order unless that owner is already known.
  const first = sources.split(",", 1)[0];
  const lookup = first && requestedSources !== sources &&
    loaded && loaded.length !== catalogue?.length && !loaded.some((s) => hasView(s, first))
    ? sources : "";
  const detailId = browsing && !session && !jobs.length ? item?.id : undefined;
  const [readError, setReadError] = useState("");
  useEffect(() => {
    setReadError("");
    if (!lookup && !detailId) return;
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      if (lookup) {
        const items = await api<SessionItem[]>("/activities", {
          signal, headers: indexHeaders(selected, lookup),
        });
        if (!signal.aborted) {
          setRequestedSources(lookup);
          setItems(items);
        }
        return;
      }
      if (!detailId) return;
      const detail = await readSession(detailId, signal);
      if (signal.aborted) return;
      replaceSession(detail);
    }
    void load().catch((error) => {
      if (!signal.aborted) setReadError(error.message);
    });
    return () => controller.abort();
  }, [lookup, detailId, selected, replaceSession]);

  const { events, tracks } = libraries ?? empty;
  const eventsById = useMemo(
    () => new Map(events.map((event) => [event.id, event])),
    [events],
  );
  return {
    catalogue,
    item,
    session,
    loaded,
    lookingUpJob: !!lookup,
    updateSession,
    replaceSession,
    removeSession(id: string) {
      setItems((prev) => prev?.filter((item) => item.id !== id));
    },
    events,
    eventsById,
    tracks,
    loadError: readError || loadError,
    refreshCatalogue,
    homeReady: catalogue !== undefined && libraries !== undefined,
    updateEvent(event: RaceEvent) {
      cache.current = null;
      setLibraries((prev) => prev && { ...prev, events: updated(prev.events, event) });
    },
    updateTrack(track: Track) {
      cache.current = null;
      setLibraries((prev) => prev && { ...prev, tracks: updated(prev.tracks, track) });
    },
  };
}
