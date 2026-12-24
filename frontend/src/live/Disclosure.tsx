import { type ReactNode, useState } from "react";

// Keep closed panels out of the DOM, including each Stint's car picker.
export default function Disclosure({
  className,
  title,
  children,
  onOpen,
}: {
  className?: string;
  title: ReactNode;
  children: ReactNode;
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className={className}
      onToggle={(event) => {
        if (event.target !== event.currentTarget) return;
        setOpen(event.currentTarget.open);
        if (event.currentTarget.open) onOpen?.();
      }}
    >
      <summary>{title}</summary>
      {open && children}
    </details>
  );
}
