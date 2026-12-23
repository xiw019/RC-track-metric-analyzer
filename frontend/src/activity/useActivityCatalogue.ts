import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { updated, type Activity, type RaceEvent, type Track } from "./model";

type Libraries = { events: RaceEvent[]; tracks: Track[] };
const empty: Libraries = { events: [], tracks: [] };

/** Session navigation can start before the libraries needed for editing. */
export function useActivityCatalogue() {
  const [catalogue, setItems] = useState<Activity[]>();
  const [libraries, setLibraries] = useState<Libraries>();
  const [loadError, setLoadError] = useState("");
  const [attempt, reload] = useState(0);

  function refreshCatalogue() {
    // A late job list must wait for fresh links, even if only Events failed.
    setItems(undefined);
    setLibraries(undefined);
    setLoadError("");
    reload((n) => n + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<Activity[]>("/activities", { signal })
      .then((items) => {
        if (!signal.aborted) setItems(items);
      })
      .catch((e) => {
        if (!signal.aborted) setLoadError(e.message);
      });
    Promise.all([
      api<RaceEvent[]>("/events", { signal }),
      api<Track[]>("/track-library", { signal }),
    ])
      .then(([events, tracks]) => {
        if (!signal.aborted) setLibraries({ events, tracks });
      })
      .catch((e) => {
        // A failed catalogue blocks navigation too. Keep that error visible.
        if (!signal.aborted) setLoadError((current) => current || e.message);
      });
    return () => controller.abort();
  }, [attempt]);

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
    updateEvent: (event: RaceEvent) =>
      setLibraries(
        (prev) => prev && { ...prev, events: updated(prev.events, event) },
      ),
    updateTrack: (track: Track) =>
      setLibraries(
        (prev) => prev && { ...prev, tracks: updated(prev.tracks, track) },
      ),
  };
}
