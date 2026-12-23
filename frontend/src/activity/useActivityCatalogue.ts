import { useEffect, useMemo, useState, type RefObject } from "react";
import { apiResponse } from "../api";
import { updated, type Activity, type RaceEvent, type Track } from "./model";

type Libraries = { events: RaceEvent[]; tracks: Track[] };
const empty: Libraries = { events: [], tracks: [] };
type Snapshot<T> = { items: T[]; version: string | null };
type LibrarySnapshot = { events: Snapshot<RaceEvent>; tracks: Snapshot<Track> };
export type LibraryCache = RefObject<LibrarySnapshot | null>;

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
export function useActivityCatalogue(cache: LibraryCache) {
  const [catalogue, setItems] = useState<Activity[]>();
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
      headers: previous ? { "X-Check-Libraries": "1" } : undefined,
    })
      .then(async (response) => {
        const items: Activity[] = await response.json();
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
  }, [attempt, cache]);

  const { events, tracks } = libraries ?? empty;
  const eventsById = useMemo(
    () => new Map(events.map((event) => [event.id, event])),
    [events],
  );
  return {
    catalogue,
    setItems,
    events,
    eventsById,
    tracks,
    loadError,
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
