import { useRef } from "react";
import { Upload } from "lucide-react";
import { videoAccept } from "./videoUpload";

type Props = {
  children: string;
  onPick: (file: File) => void;
  className?: string;
  title?: string;
  disabled?: boolean;
  size?: number;
};

export default function VideoPicker({
  children,
  onPick,
  size = 16,
  ...button
}: Props) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button type="button" {...button} onClick={() => input.current?.click()}>
        <Upload size={size} />
        {children}
      </button>
      <input
        hidden
        type="file"
        ref={input}
        accept={videoAccept}
        disabled={button.disabled}
        onChange={({ currentTarget }) => {
          const file = currentTarget.files?.[0];
          currentTarget.value = "";
          if (file && !currentTarget.matches(":disabled")) onPick(file);
        }}
      />
    </>
  );
}
