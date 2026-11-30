"""Vector index + search features.

``VectorIndex`` does exact cosine search with NumPy (fast enough for ~100k frames on a
laptop) and switches to FAISS automatically when it is installed and the collection is
large. On top of it:

* text search with metadata filters ("night", "rainy", ...)
* image-to-image search ("find more frames like this one")
* **negative prompts** ("a pedestrian, but NOT a crosswalk")
* **near-duplicate removal** so the top results are not 10 frames of the same clip
* **weirdness score**: how isolated a frame is in embedding space (rare scenarios)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Hit:
    row: int
    score: float


class VectorIndex:
    def __init__(self, embeddings: np.ndarray, meta: pd.DataFrame, use_faiss: bool | None = None):
        if len(embeddings) != len(meta):
            raise ValueError("embeddings and metadata must have the same length")
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.meta = meta.reset_index(drop=True)
        self._faiss = None
        if use_faiss or (use_faiss is None and len(self.emb) > 200_000):
            try:
                import faiss

                self._faiss = faiss.IndexFlatIP(self.emb.shape[1])
                self._faiss.add(self.emb)
            except ImportError:
                self._faiss = None

    def __len__(self) -> int:
        return len(self.emb)

    # ---------------------------------------------------------------------------------
    def scores(self, query_vec: np.ndarray, negative_vec: np.ndarray | None = None,
               neg_weight: float = 0.5) -> np.ndarray:
        s = self.emb @ query_vec.astype(np.float32)
        if negative_vec is not None:
            s = s - neg_weight * (self.emb @ negative_vec.astype(np.float32))
        return s

    def mask(self, filters: dict[str, str | list[str]] | None) -> np.ndarray:
        m = np.ones(len(self), dtype=bool)
        for col, val in (filters or {}).items():
            vals = val if isinstance(val, (list, tuple, set)) else [val]
            m &= self.meta[col].isin(vals).to_numpy()
        return m

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 12,
        filters: dict | None = None,
        negative_vec: np.ndarray | None = None,
        dedup_threshold: float | None = 0.95,
    ) -> list[Hit]:
        if self._faiss is not None and negative_vec is None and not filters and not dedup_threshold:
            dist, ids = self._faiss.search(query_vec[None].astype(np.float32), k)
            return [Hit(int(i), float(d)) for d, i in zip(dist[0], ids[0]) if i >= 0]

        s = self.scores(query_vec, negative_vec)
        s = np.where(self.mask(filters), s, -np.inf)
        order = np.argsort(-s)
        hits: list[Hit] = []
        for i in order:
            if not np.isfinite(s[i]) or len(hits) >= k:
                break
            if dedup_threshold is not None and hits:
                sims = self.emb[[h.row for h in hits]] @ self.emb[i]
                if np.max(sims) >= dedup_threshold:
                    continue
            hits.append(Hit(int(i), float(s[i])))
        return hits

    def similar_to(self, row: int, k: int = 12, **kw) -> list[Hit]:
        hits = self.search(self.emb[row], k=k + 1, **kw)
        return [h for h in hits if h.row != row][:k]

    # ---------------------------------------------------------------------------------
    def weirdness(self, k: int = 10, batch: int = 4096) -> np.ndarray:
        """Mean cosine *distance* to the k nearest neighbours. High = rare scenario."""
        n = len(self)
        k = min(k, n - 1)
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, batch):
            sims = self.emb[i : i + batch] @ self.emb.T
            rows = np.arange(sims.shape[0])
            sims[rows, rows + i] = -np.inf  # ignore self
            topk = np.partition(sims, -k, axis=1)[:, -k:]
            out[i : i + batch] = 1.0 - topk.mean(axis=1)
        return out
