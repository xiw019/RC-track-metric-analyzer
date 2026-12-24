import { useMemo, useState } from "react";

type Row = { id: string | number; revision: number };

// A write and its directory read can straddle another window's edit.
// Any missing or superseded row invalidates the whole batch.
export function matchesRevisions(rows: Row[], expected: Iterable<[Row["id"], number]>) {
  const pending = new Map(expected);
  if (!pending.size) return true;
  for (const row of rows)
    if (pending.get(row.id) === row.revision) pending.delete(row.id);
  return pending.size === 0;
}

// A draft remembers the revisions the driver saw. Labels and assignments
// always come from the current directory, including after another panel saves.
export function useAssignmentSelection<T extends Row>(
  rows: T[], single = false,
) {
  function revisions(items: T[]) {
    return new Map(items.map((item) => [item.id, item.revision]));
  }
  const [selected, setSelected] = useState(() => revisions(single ? rows : []));
  const chosen = useMemo(() => rows.filter((row) => selected.has(row.id)), [rows, selected]);
  function toggle(row: T) {
    setSelected((current) => {
      const next = new Map(current);
      if (!next.delete(row.id)) next.set(row.id, row.revision);
      return next;
    });
  }
  return { selected, chosen, toggle, pick: (items: T[]) => setSelected(revisions(items)) };
}
