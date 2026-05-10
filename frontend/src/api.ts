export interface MediaPayload {
  type: "image" | "pdf_page";
  filename: string;
  path: string;
  thumb_path: string;
  parent_id: string;
  page: number | null;
  text: string | null;
  tags: string[];
  auto_tags: string[];
  caption: string | null;
  created_at: string;
}

export interface SearchHit {
  id: string;
  score: number;
  fusion_score: number | null;
  payload: MediaPayload;
}

export interface ListResponse {
  items: { id: string; payload: MediaPayload }[];
  next_offset: string | null;
}

const base = "/api";

async function asJson<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  upload: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return asJson<{ id: string; type: string; pages: number }>(
      await fetch(`${base}/media/upload`, { method: "POST", body: fd }),
    );
  },

  list: async (opts: { tag?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (opts.tag) qs.set("tag", opts.tag);
    qs.set("limit", String(opts.limit ?? 60));
    return asJson<ListResponse>(await fetch(`${base}/media?${qs}`));
  },

  searchText: async (body: { query: string; cross_modal: boolean; tags?: string[]; limit?: number }) =>
    asJson<{ results: SearchHit[] }>(
      await fetch(`${base}/search/text`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ limit: 10, ...body }),
      }),
    ),

  searchImage: async (file: File, tags?: string[]) => {
    const fd = new FormData();
    fd.append("file", file);
    if (tags?.length) fd.append("tags", tags.join(","));
    fd.append("limit", "20");
    return asJson<{ results: SearchHit[] }>(
      await fetch(`${base}/search/image`, { method: "POST", body: fd }),
    );
  },

  setTags: async (id: string, tags: string[]) =>
    asJson<{ id: string; tags: string[] }>(
      await fetch(`${base}/tags/${id}`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ tags }),
      }),
    ),

  thumbUrl: (id: string) => `${base}/media/${id}/thumb`,
  rawUrl: (id: string) => `${base}/media/${id}/raw`,
};
