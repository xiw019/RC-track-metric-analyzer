import { useMemo, useState } from "react";
import { matchesRevisions, useAssignmentSelection } from "../vehicleSelection";
import { useVehicleDirectory } from "../useVehicleDirectory";
import { vehicleLabel } from "../VehicleOptions";
import {
  assignments,
  feedbackChanges,
  undoChanges,
  remainingUndo,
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
export type VehicleLibrary = ReturnType<typeof useVehicleLibrary>;
export function useVehicleLibrary(session: string, regroup?: (data: Library) => void) {
  const path = "/practice/" + session;
  const [requested, requestDetails] = useState(!!regroup);
  const [undo, setUndo] = useState<ReturnType<typeof undoChanges>>([]);
  const [filter, setFilter] = useState("");
  const [notice, setNotice] = useState("");
  const [draft, setDraft] = useState<IdentityDraft>();

  function filterBy(id: string) {
    setNotice("");
    setFilter(id);
    pick([]);
  }

  const { data: result, save, busy, error, refresh, clearNameError } = useVehicleDirectory<Library, Summary>(
    path + "/identities" + (requested ? "" : "/summary"),
    (next, method) => {
      if ("stints" in next) return;
      if (method === "GET" || method === "PATCH") {
        regroup?.(next);
        filterBy("");
        if (method === "GET") setUndo([]);
      } else {
        setUndo(remainingUndo(next.entries, undo));
      }
    },
  );
  const ready = !!result && "entries" in result;
  const data = ready ? result : empty;
  const { entries, identities } = data;
  const { groups, byId } = useMemo(
    () => indexLibrary(data),
    [data],
  );
  const { selected, chosen, toggle, pick } = useAssignmentSelection(entries);
  const counts = ready
    ? { cars: identities.length, stints: entries.length }
    : result;
  const label = (id: string) => vehicleLabel(byId.get(id));
  const photoPath = (id: string) => path + "/photos/" + id;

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
      row.revision +
      "&shell_revision=" +
      shell;
    setNotice("");
    if (await save("DELETE", undefined, url)) {
      setNotice("Saved photo deleted. Assignments and laps are unchanged.");
      pick([]);
    }
  }

  async function move(changes: Change[], restore = false) {
    if (busy || !changes.length) return;
    setNotice("");
    const result = await save("PATCH", { changes });
    if (!result) return;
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
    clearNameError();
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
    setNotice("");
    const saved = await save("POST", {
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
    if (matchesRevisions(saved.entries, selected)) {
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
    error,
    busy,
    selected,
    chosen,
    filter,
    filterBy,
    toggle(row: Stint) {
      setNotice("");
      toggle(row);
    },
    draft,
    current: draft?.car && byId.get(draft.car.id),
    edit,
    setDraft,
    saveIdentity,
    load: () => requestDetails(true),
    refresh,
    photo: (id: string) => "/api" + photoPath(id),
    deletePhoto,
    clear: () => pick([]),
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
