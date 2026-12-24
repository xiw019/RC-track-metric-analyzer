import { useLayoutEffect, useRef } from "react";

export function useModalDialog() {
  const dialog = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    // Close before DOM removal so the browser can restore focus to the opener.
    return () => modal.close();
  }, []);
  return dialog;
}
