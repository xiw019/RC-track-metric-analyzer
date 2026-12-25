import type { DialogHTMLAttributes, ReactNode, RefObject } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";

type Props = {
  dialog: RefObject<HTMLDialogElement | null>;
  name: string;
  title: ReactNode;
  note?: ReactNode;
  closeLabel: string;
  busy: boolean;
  onClose: () => void;
} & Omit<DialogHTMLAttributes<HTMLDialogElement>, "title">;

// The native modal shell of a calibration editor. Escape never closes it during a write.
export default function EditorDialog({ dialog, name, title, note, closeLabel, busy, onClose, children, ...rest }: Props) {
  return createPortal(
    <dialog
      ref={dialog}
      className={name + "-modal"}
      aria-labelledby={name + "-title"}
      onCancel={(e) => {
        e.preventDefault();
        // A nested editor is a React child even when rendered through a portal.
        e.stopPropagation();
        if (!busy) onClose();
      }}
      {...rest}
    >
      <header>
        <h2 id={name + "-title"}>{title}</h2>
        {note && <small>{note}</small>}
        <button type="button" aria-label={closeLabel} title="Close (Esc)" disabled={busy} onClick={onClose}>
          <X size={18} />
        </button>
      </header>
      {children}
    </dialog>,
    document.body,
  );
}
