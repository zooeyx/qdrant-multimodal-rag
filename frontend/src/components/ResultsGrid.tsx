import { useState } from "react";
import { api, type SearchHit } from "../api";

export default function ResultsGrid({
  hits,
  loading,
  showScore = false,
  onTagsSaved,
}: {
  hits: SearchHit[];
  loading?: boolean;
  showScore?: boolean;
  onTagsSaved?: () => void;
}) {
  if (loading) return <div className="text-white/50">loading…</div>;
  if (!hits.length) return <div className="text-white/40">no results</div>;

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4">
      {hits.map((h) => (
        <Card key={h.id} hit={h} showScore={showScore} onTagsSaved={onTagsSaved} />
      ))}
    </div>
  );
}

function Card({
  hit,
  showScore,
  onTagsSaved,
}: {
  hit: SearchHit;
  showScore: boolean;
  onTagsSaved?: () => void;
}) {
  const { payload } = hit;
  const [tagsCsv, setTagsCsv] = useState(payload.tags.join(", "));
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);

  async function save() {
    setSaving(true);
    try {
      const tags = tagsCsv.split(",").map((t) => t.trim()).filter(Boolean);
      await api.setTags(hit.id, tags);
      setEditing(false);
      onTagsSaved?.();
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="bg-white/5 rounded-lg overflow-hidden flex flex-col">
      <a href={api.rawUrl(hit.id)} target="_blank" rel="noreferrer" className="block aspect-square bg-black/40">
        <img
          src={api.thumbUrl(hit.id)}
          alt={payload.filename}
          loading="lazy"
          className="w-full h-full object-cover"
        />
      </a>
      <div className="p-2 flex flex-col gap-1 text-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate" title={payload.filename}>
            {payload.filename}
          </span>
          {payload.page !== null && (
            <span className="px-1.5 py-0.5 rounded bg-white/10 text-white/70 shrink-0">
              p.{payload.page + 1}
            </span>
          )}
        </div>
        {showScore && (
          <div className="text-white/40">
            score {hit.score.toFixed(3)}
            {hit.fusion_score != null && ` · rrf ${hit.fusion_score.toFixed(3)}`}
          </div>
        )}

        {editing ? (
          <div className="flex gap-1 mt-1">
            <input
              autoFocus
              value={tagsCsv}
              onChange={(e) => setTagsCsv(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && save()}
              className="flex-1 bg-black/30 border border-white/10 rounded px-1 py-0.5 text-xs"
            />
            <button onClick={save} disabled={saving} className="text-emerald-400 px-1">
              ✓
            </button>
          </div>
        ) : (
          <div
            onClick={() => setEditing(true)}
            className="flex flex-wrap gap-1 mt-1 cursor-text min-h-[18px]"
            title="click to edit tags"
          >
            {payload.tags.length ? (
              payload.tags.map((t) => (
                <span key={t} className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                  {t}
                </span>
              ))
            ) : (
              <span className="text-white/30">+ tags</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
