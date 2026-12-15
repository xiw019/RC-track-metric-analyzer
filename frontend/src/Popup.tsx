import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";

export default function Popup({
  label,
  children,
  name,
  disabled = false,
}: {
  label: ReactNode;
  children: ReactNode;
  name: string;
  disabled?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [open, toggle] = useState(false);
  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) toggle(false);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        toggle(false);
        ref.current?.querySelector("button")?.focus();
      }
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  return (
    <div
      ref={ref}
      className={"pop " + name}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) toggle(false);
      }}
    >
      <button
        className="pop-btn"
        type="button"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => toggle(!open)}
      >
        {label}
        <ChevronDown size={15} />
      </button>
      {open && (
        <div
          className="menu"
          onClick={(e) => {
            if ((e.target as Element).closest("button, a")) toggle(false);
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
}
