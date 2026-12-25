import { useMemo, useState } from "react";
import { api } from "../api";
import { useResource } from "../useResource";
import { indexLibrary, type Change, type Identity, type Library, type Stint, type Summary } from "./library";
import { matchesRevisions, useAssignmentSelection } from "./selection";
import { useVehicles } from "./useVehicles";
import { vehicleLabel } from "./VehicleOptions";

type IdentityDraft = {
  car: Identity | null;
  name: string;
  crossSession: boolean;
  newShell: boolean;
};

const empty: Pick<Library, "entries" | "identities" | "vehicles" | "pairs"> = { entries: [], identities: [], vehicles: [] };
export type VehicleLibrary = ReturnType<typeof useVehicleLibrary>;

/** The vehicles of a Session with all its Stints, their photos and local training. */
export function useVehicleLibrary(session: string) {
  const path = `/activities/${session}/vehicles`;
  const vehicles = useVehicles<Library>(session, "live");
  const { send, busy, requested, clearNameError } = vehicles;
  // The closed library needs only its counts.
  const summary = useResource(!requested && ((signal) => api<Summary>(path + "/summary", { signal })));
  const [filter, setFilter] = useState("");
  const [notice, setNotice] = useState("");
  const [draft, setDraft] = useState<IdentityDraft>();

  const data = vehicles.data ?? empty;
  const { entries, identities } = data;
  const { groups, byId } = useMemo(() => indexLibrary(data), [data]);
  const { selected, chosen, toggle, pick } = useAssignmentSelection<Stint>(entries);
  const ready = !!vehicles.data;
  const error = requested ? vehicles.error : summary.error?.message;
  const counts = ready ? { cars: identities.length, stints: entries.length } : summary.data;

  function filterBy(id: string) {
    setNotice("");
    setFilter(id);
    pick([]);
  }

  function refresh() {
    filterBy("");
    if (requested) vehicles.refresh();
    else summary.retry();
  }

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
    if (await send("DELETE", undefined, url)) {
      setNotice("Saved photo deleted. Assignments and laps are unchanged.");
      pick([]);
    }
  }

  // The saved cars stay selected, so Undo applies to them.
  async function submit(changes: Change[], name?: string) {
    setNotice("");
    const saved = await vehicles.submit(changes, name);
    if (!saved) return;
    const moved = new Set(changes.map((change) => change.car));
    setFilter("");
    pick(saved.filter((row) => moved.has(row.id)));
    setNotice(changes[0].undo ? "Previous assignments restored." : "Car assignments saved.");
    return saved;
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
    const named = await send("POST", {
      vehicle: car?.id ?? null,
      previous: car?.name ?? "",
      previous_cross_session: car?.cross_session,
      previous_shell_revision: car?.shell_revision,
      new_shell: draft.newShell || undefined,
      name: name.trim(),
      cross_session: crossSession,
    });
    if (!named) return;
    setDraft(undefined);
    if (matchesRevisions(named.entries, selected)) {
      setNotice("Identity saved.");
    } else {
      filterBy("");
      setNotice("Identity saved. Selected stints changed. Select them again.");
    }
  }

  return {
    data: vehicles.data,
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
    load: vehicles.load,
    refresh,
    photo: (id: string) => "/api" + photoPath(id),
    deletePhoto,
    clear: () => pick([]),
    submit,
  };
}
