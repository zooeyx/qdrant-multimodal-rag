import { useRef, useState } from "react";
import { api, type SearchHit } from "../api";

export default function SearchBar({ onResults }: { onResults: (hits: SearchHit[]) => void }) {
  const [q, setQ] = useState("");
  const [crossModal, setCrossModal] = useState(true);
  const [tagsCsv, setTagsCsv] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const imageInput = useRef<HTMLInputElement>(null);

  async function runText() {
    if (!q.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const tags = tagsCsv.trim() ? tagsCsv.split(",").map((t) => t.trim()).filter(Boolean) : undefined;
      const res = await api.searchText({ query: q, cross_modal: crossModal, tags, limit: 20 });
      onResults(res.results);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runImage(file: File) {
    setBusy(true);
    setError(null);
    try {
      const tags = tagsCsv.trim() ? tagsCsv.split(",").map((t) => t.trim()).filter(Boolean) : undefined;
      const res = await api.searchImage(file, tags);
      onResults(res.results);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex gap-2">
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && runText()}
          placeholder="search text or describe an image (cross-modal on by default)"
          className="flex-1 bg-white/5 border border-white/10 rounded-lg px-3 py-2 outline-none focus:border-white/30"
        />
        <button
          onClick={runText}
          disabled={busy}
          className="px-4 py-2 rounded-lg bg-emerald-500 text-black font-medium disabled:opacity-50"
        >
          {busy ? "…" : "search"}
        </button>
      </div>

      <div className="flex items-center gap-4 text-sm text-white/70">
        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={crossModal} onChange={(e) => setCrossModal(e.target.checked)} />
          cross-modal (text → image)
        </label>
        <input
          value={tagsCsv}
          onChange={(e) => setTagsCsv(e.target.value)}
          placeholder="filter tags (csv)"
          className="bg-white/5 border border-white/10 rounded-md px-2 py-1 text-sm w-56"
        />
        <button
          onClick={() => imageInput.current?.click()}
          className="ml-auto text-emerald-400 hover:text-emerald-300"
        >
          search by image →
        </button>
        <input
          ref={imageInput}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => e.target.files?.[0] && runImage(e.target.files[0])}
        />
      </div>

      {error && <div className="text-sm text-rose-400">{error}</div>}
    </div>
  );
}
