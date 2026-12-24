import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { vehicleLabel } from "../VehicleOptions";
import type { useRunWrite } from "../analysis/workbench/runWrite";
import {
  assignments,
  feedbackChanges,
  matchesRevisions,
  undoChanges,
  indexLibrary,
  type Change,
  type Stint,
  type Library,
  type Summary,
  type Identity,
} from "./vehicleChanges";

type IdentityDraft = {
  car: Identity | null;
  name: string;
  crossSession: boolean;
  newShell: boolean;
};

const empty: Library = { entries: [], identities: [] };
type RunReview = Pick<ReturnType<typeof useRunWrite>, "write"> & {
  regroup: (data: Library) => void;
};
export type VehicleLibrary = ReturnType<typeof useVehicleLibrary>;
export function useVehicleLibrary(session: string, run?: RunReview) {
  const path = "/practice/" + session;
  const [result, setResult] = useState<Library | Summary>();
  const ready = !!result && "entries" in result;
  const data = ready ? result : empty;
  const { entries, identities } = data;
  const [requested, requestDetails] = useState(!!run);
  const [error, setError] = useState<{ message: string; editing?: boolean }>();
  const [busy, setBusy] = useState(false);
  const [selected, select] = useState(new Set<string>());
  const [undo, setUndo] = useState<ReturnType<typeof undoChanges>>([]);
  const [filter, setFilter] = useState("");
  const [revision, reload] = useState(0);
  const [notice, setNotice] = useState("");
  const [draft, setDraft] = useState<IdentityDraft>();

  function filterBy(id: string) {
    setNotice("");
    setFilter(id);
    select(new Set());
  }

  useEffect(() => {
    const c = new AbortController();
    async function load() {
      setBusy(true);
      try {
        const url = path + "/identities" + (requested ? "" : "/summary");
        const result = await api<Library | Summary>(url, { signal: c.signal });
        if (c.signal.aborted) return;
        setError(undefined);
        setResult(result);
        if ("stints" in result) return;
        run?.regroup(result);
        filterBy("");
        setUndo([]);
      } catch (e) {
        if (!c.signal.aborted) setError({ message: (e as Error).message });
      } finally {
        if (!c.signal.aborted) setBusy(false);
      }
    }
    void load();
    return () => c.abort();
  }, [path, revision, requested]);

  const { groups, byId } = useMemo(
    () => indexLibrary(data),
    [data],
  );
  const chosen = useMemo(
    () => entries.filter((row) => selected.has(row.id)),
    [entries, selected],
  );
  const counts = ready
    ? { cars: identities.length, stints: entries.length }
    : result;
  const label = (id: string) => vehicleLabel(byId.get(id));
  function toggle(id: string) {
    setNotice("");
    select((current) => {
      const next = new Set(current);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  }

  const photoPath = (id: string) => path + "/photos/" + id;

  async function write(
    method: string,
    body?: unknown,
    url = path + "/identities",
  ) {
    setBusy(true);
    setError(undefined);
    setNotice("");
    try {
      const result = await api<Library>(url, {
        method,
        body: JSON.stringify(body),
      });
      setResult(result);
      if (method !== "PATCH" && !matchesRevisions(result.entries, undo.map(({ change }) => [change.stint, change.revision])))
        setUndo([]);
      return result;
    } catch (e) {
      setError({ message: (e as Error).message, editing: method === "POST" });
    } finally {
      setBusy(false);
    }
  }
  async function deletePhoto(row: Stint) {
    if (
      busy ||
      error ||
      chosen.length !== 1 ||
      chosen[0] !== row ||
      row.photo !== "saved"
    )
      return;
    const shell = byId.get(row.vehicle_id)?.shell_revision;
    if (!shell) return;
    const url =
      photoPath(row.id) +
      "?revision=" +
      row.corrections.length +
      "&shell_revision=" +
      shell;
    if (await write("DELETE", undefined, url)) {
      setUndo((batch) =>
        batch.filter((item) => !item.photoOnly || item.change.stint !== row.id),
      );
      setNotice("Saved photo deleted. Assignments and laps are unchanged.");
      select(new Set());
    }
  }

  async function move(changes: Change[], restore = false) {
    if (busy || !changes.length) return;
    if (run) return run.write(() => apply(changes, restore));
    return apply(changes, restore);
  }

  async function apply(changes: Change[], restore: boolean) {
    const result = await write("PATCH", { changes });
    if (!result) return;
    run?.regroup(result);
    filterBy("");
    if (!matchesRevisions(result.entries, changes.map((c) => [c.stint, c.revision + 1]))) {
      setUndo([]);
      setNotice("Assignments changed again. Review the latest stints.");
      return;
    }
    setUndo(restore ? [] : undoChanges(entries, result.entries, changes));
    setNotice(
      restore ? "Previous assignments restored." : "Car assignments saved.",
    );
  }

  function edit(car?: Identity | null, name = car?.name ?? "") {
    if (error?.editing) setError(undefined);
    setNotice("");
    if (car === undefined) return setDraft(undefined);
    setDraft({
      car,
      name,
      crossSession: car?.cross_session ?? false,
      newShell: false,
    });
  }

  async function saveIdentity() {
    if (busy || !draft?.name.trim()) return;
    const { car, name, crossSession } = draft;
    const saved = await write("POST", {
      vehicle: car?.id ?? null,
      previous: car?.name ?? "",
      previous_cross_session: car?.cross_session,
      previous_shell_revision: car?.shell_revision,
      new_shell: draft.newShell || undefined,
      name: name.trim(),
      cross_session: crossSession,
    });
    if (!saved) return;
    setDraft(undefined);
    if (matchesRevisions(saved.entries, chosen.map((row) => [row.id, row.corrections.length]))) {
      setNotice("Identity saved.");
    } else {
      filterBy("");
      setNotice("Identity saved. Selected stints changed. Select them again.");
    }
  }

  return {
    entries,
    identities,
    pairs: data.pairs,
    groups,
    label,
    counts,
    ready,
    notice,
    error: error?.message,
    busy,
    selected,
    chosen,
    filter,
    filterBy,
    toggle,
    draft,
    current: draft?.car && byId.get(draft.car.id),
    edit,
    setDraft,
    saveIdentity,
    load: () => requestDetails(true),
    refresh: () => reload((n) => n + 1),
    photo: (id: string) => "/api" + photoPath(id),
    deletePhoto,
    clear: () => select(new Set()),
    assign: (items: Stint[], target: string | null, confirm = false) =>
      move(assignments(items, target, confirm)),
    feedback: (learn: boolean) => move(feedbackChanges(chosen, learn)),
    undo: undo.length
      ? () =>
          move(
            undo.map((item) => item.change),
            true,
          )
      : undefined,
  };
}
