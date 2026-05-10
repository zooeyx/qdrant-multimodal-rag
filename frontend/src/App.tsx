import { useState } from "react";
import Upload from "./components/Upload";
import SearchBar from "./components/SearchBar";
import ResultsGrid from "./components/ResultsGrid";
import { api, type SearchHit } from "./api";
import { useQuery } from "@tanstack/react-query";

type Tab = "library" | "upload" | "search";

export default function App() {
  const [tab, setTab] = useState<Tab>("library");
  const [results, setResults] = useState<SearchHit[] | null>(null);

  const library = useQuery({
    queryKey: ["library"],
    queryFn: () => api.list({ limit: 60 }),
    enabled: tab === "library",
  });

  const libraryHits: SearchHit[] = (library.data?.items ?? []).map((it) => ({
    id: it.id,
    score: 0,
    fusion_score: null,
    payload: it.payload,
  }));

  return (
    <div className="min-h-full flex flex-col">
      <header className="border-b border-white/10 px-6 py-3 flex items-center gap-4">
        <h1 className="font-semibold tracking-tight">rag</h1>
        <nav className="flex gap-1 ml-4">
          {(["library", "upload", "search"] as Tab[]).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`px-3 py-1 rounded-md text-sm capitalize transition-colors ${
                tab === t ? "bg-white/10 text-white" : "text-white/60 hover:text-white hover:bg-white/5"
              }`}
            >
              {t}
            </button>
          ))}
        </nav>
        <div className="ml-auto text-xs text-white/40">qdrant • bge-m3 • siglip 2 • cohere rerank-v4</div>
      </header>

      <main className="flex-1 p-6">
        {tab === "library" && (
          <ResultsGrid hits={libraryHits} loading={library.isLoading} onTagsSaved={() => library.refetch()} />
        )}

        {tab === "upload" && <Upload onUploaded={() => library.refetch()} />}

        {tab === "search" && (
          <div className="flex flex-col gap-6">
            <SearchBar onResults={(r) => setResults(r)} />
            <ResultsGrid hits={results ?? []} loading={false} onTagsSaved={() => library.refetch()} showScore />
          </div>
        )}
      </main>
    </div>
  );
}
