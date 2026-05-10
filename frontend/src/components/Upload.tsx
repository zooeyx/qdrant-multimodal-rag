import { useRef, useState } from "react";
import { api } from "../api";

interface Status {
  name: string;
  state: "uploading" | "done" | "error";
  detail?: string;
}

export default function Upload({ onUploaded }: { onUploaded?: () => void }) {
  const [items, setItems] = useState<Status[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  async function handleFiles(files: FileList | null) {
    if (!files?.length) return;
    const initial: Status[] = Array.from(files).map((f) => ({ name: f.name, state: "uploading" }));
    setItems((prev) => [...initial, ...prev]);

    for (const file of Array.from(files)) {
      try {
        const res = await api.upload(file);
        setItems((prev) =>
          prev.map((it) =>
            it.name === file.name && it.state === "uploading"
              ? { name: file.name, state: "done", detail: `${res.type} • ${res.pages} page(s)` }
              : it,
          ),
        );
      } catch (e) {
        setItems((prev) =>
          prev.map((it) =>
            it.name === file.name && it.state === "uploading"
              ? { name: file.name, state: "error", detail: String(e) }
              : it,
          ),
        );
      }
    }
    onUploaded?.();
  }

  return (
    <div className="max-w-2xl mx-auto">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-colors ${
          dragOver ? "border-emerald-400 bg-emerald-400/5" : "border-white/15 hover:border-white/30"
        }`}
      >
        <p className="text-lg font-medium">Drop files here</p>
        <p className="text-sm text-white/50 mt-1">images (jpg, png, webp) or PDFs</p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/*,application/pdf"
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />
      </div>

      {items.length > 0 && (
        <ul className="mt-6 space-y-1">
          {items.map((it, i) => (
            <li
              key={i}
              className="flex items-center justify-between text-sm px-3 py-2 rounded-md bg-white/5"
            >
              <span className="truncate">{it.name}</span>
              <span
                className={
                  it.state === "done"
                    ? "text-emerald-400"
                    : it.state === "error"
                    ? "text-rose-400"
                    : "text-white/60"
                }
              >
                {it.state === "done" ? it.detail : it.state === "error" ? "error" : "…"}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
