"""Minimal REST API so other tools (labelling queue, notebooks) can query the index.

    uvicorn scenario_search.api:app --port 8000
    curl "localhost:8000/search?q=a%20cyclist%20at%20night&k=5"
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Query

from .embedders import HFEmbedder, embed_queries, load_embeddings
from .index import VectorIndex

INDEX = Path(os.environ.get("SCENARIO_INDEX", "artifacts"))
_info = json.loads((INDEX / "index.json").read_text())
_model_id = _info["models"][0]
_meta = pd.read_csv(INDEX / "frames.csv")
_idx = VectorIndex(load_embeddings(INDEX, _model_id.split("/")[-1]), _meta)
_emb = HFEmbedder(_model_id)

app = FastAPI(title="Weird Scenario Search", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "frames": len(_idx), "model": _model_id}


@app.get("/search")
def search(
    q: str = Query(..., description="natural-language scenario"),
    k: int = Query(10, ge=1, le=100),
    not_: str | None = Query(None, alias="not", description="what to exclude"),
) -> list[dict]:
    qv = embed_queries(_emb, [q])[0]
    nv = embed_queries(_emb, [not_])[0] if not_ else None
    hits = _idx.search(qv, k=k, negative_vec=nv)
    return [
        {"score": round(h.score, 4), **json.loads(_meta.iloc[h.row].dropna().to_json())}
        for h in hits
    ]
