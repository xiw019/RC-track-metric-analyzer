import { useLayoutEffect, useRef, useState } from "react";

export function useCalibrationDialog(onClose: () => void) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useLayoutEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    return () => modal.close();
  }, []);

  // A successful write closes the editor. On failure keep its draft for retry.
  async function save<T>(write: (draft: T) => void | Promise<void>, draft: T, fallback?: string) {
    setSaving(true);
    setError("");
    try {
      await write(draft);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : fallback ?? String(err));
      setSaving(false);
    }
  }

  return { dialog, saving, error, setError, save };
}
