import { useRef, useState } from "react";
import { useModalDialog } from "./useModalDialog";

export function useSaveDialog(onClose: () => void) {
  const dialog = useModalDialog();
  const pending = useRef(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  // A successful write closes the editor. On failure keep its draft for retry.
  async function save<T>(write: (draft: T) => void | Promise<void>, draft: T, fallback?: string) {
    if (pending.current) return;
    pending.current = true;
    setSaving(true);
    setError("");
    try {
      await write(draft);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : fallback ?? String(err));
      pending.current = false;
      setSaving(false);
    }
  }

  return { dialog, saving, error, setError, save };
}
