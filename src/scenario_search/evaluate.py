"""Measure search quality with labels the search engine never saw.

BDD100K labels every frame with weather / scene / time of day and the objects in it.
We turn those labels into a benchmark of natural-language queries with known relevant
frames, then report standard retrieval metrics:

* **P@10, P@50** - how many of the top results are actually relevant
* **AP**         - average precision over the full ranking (mAP = mean over queries)

Plus **zero-shot classification**: pick the best-matching prompt among
"clear / rainy / snowy / foggy ..." and compare with the label (accuracy, macro-F1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .embedders import DEFAULT_TEMPLATES, Embedder, embed_queries


def _has(obj: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda m: m.get(f"n_{obj.replace(' ', '_')}", pd.Series(0, index=m.index)) > 0


@dataclass
class BenchmarkQuery:
    text: str
    relevant: Callable[[pd.DataFrame], pd.Series]
    kind: str  # attribute | object | compound


BDD_BENCHMARK = [
    BenchmarkQuery("driving at night", lambda m: m.timeofday == "night", "attribute"),
    BenchmarkQuery("driving at dawn or dusk", lambda m: m.timeofday == "dawn/dusk", "attribute"),
    BenchmarkQuery("a rainy road", lambda m: m.weather == "rainy", "attribute"),
    BenchmarkQuery("a snowy road", lambda m: m.weather == "snowy", "attribute"),
    BenchmarkQuery("a foggy road", lambda m: m.weather == "foggy", "attribute"),
    BenchmarkQuery("a highway", lambda m: m.scene == "highway", "attribute"),
    BenchmarkQuery("a tunnel", lambda m: m.scene == "tunnel", "attribute"),
    BenchmarkQuery("a parking lot", lambda m: m.scene == "parking lot", "attribute"),
    BenchmarkQuery("a gas station", lambda m: m.scene == "gas stations", "attribute"),
    BenchmarkQuery("a quiet residential street", lambda m: m.scene == "residential", "attribute"),
    BenchmarkQuery("a bus on the road", _has("bus"), "object"),
    BenchmarkQuery("a train or tram", _has("train"), "object"),
    BenchmarkQuery("a cyclist", lambda m: _has("bicycle")(m) & _has("rider")(m), "object"),
    BenchmarkQuery("a motorcycle", _has("motorcycle"), "object"),
    BenchmarkQuery("pedestrians on the street", _has("pedestrian"), "object"),
    BenchmarkQuery(
        "a rainy night", lambda m: (m.weather == "rainy") & (m.timeofday == "night"), "compound"
    ),
    BenchmarkQuery(
        "a snowy night", lambda m: (m.weather == "snowy") & (m.timeofday == "night"), "compound"
    ),
    BenchmarkQuery(
        "a highway at night", lambda m: (m.scene == "highway") & (m.timeofday == "night"),
        "compound",
    ),
]

ZERO_SHOT_TASKS = {
    "weather": {
        "clear": "clear weather",
        "overcast": "an overcast grey sky",
        "partly cloudy": "a partly cloudy sky",
        "rainy": "rain",
        "snowy": "snow",
        "foggy": "fog",
    },
    "timeofday": {
        "daytime": "daytime",
        "night": "night time",
        "dawn/dusk": "dawn or dusk",
    },
}


# --------------------------------------------------------------------------------------

def precision_at_k(rel_sorted: np.ndarray, k: int) -> float:
    return float(rel_sorted[:k].mean()) if len(rel_sorted) else 0.0


def average_precision(rel_sorted: np.ndarray) -> float:
    n_rel = rel_sorted.sum()
    if n_rel == 0:
        return float("nan")
    hits = np.cumsum(rel_sorted)
    prec = hits / np.arange(1, len(rel_sorted) + 1)
    return float((prec * rel_sorted).sum() / n_rel)


def retrieval_benchmark(
    embedder: Embedder,
    emb: np.ndarray,
    meta: pd.DataFrame,
    queries: list[BenchmarkQuery] = BDD_BENCHMARK,
    templates=DEFAULT_TEMPLATES,
    min_relevant: int = 5,
) -> pd.DataFrame:
    qv = embed_queries(embedder, [q.text for q in queries], templates)
    scores = emb @ qv.T  # (n_frames, n_queries)
    rows = []
    for j, q in enumerate(queries):
        rel = q.relevant(meta).to_numpy().astype(bool)
        if rel.sum() < min_relevant:
            continue
        order = np.argsort(-scores[:, j])
        r = rel[order].astype(float)
        rows.append(
            {
                "query": q.text,
                "kind": q.kind,
                "n_relevant": int(rel.sum()),
                "base_rate": float(rel.mean()),
                "P@10": precision_at_k(r, 10),
                "P@50": precision_at_k(r, 50),
                "AP": average_precision(r),
            }
        )
    return pd.DataFrame(rows)


def zero_shot(
    embedder: Embedder, emb: np.ndarray, meta: pd.DataFrame, templates=DEFAULT_TEMPLATES
) -> pd.DataFrame:
    rows = []
    for col, classes in ZERO_SHOT_TASKS.items():
        if col not in meta:
            continue
        keep = meta[col].isin(classes).to_numpy()
        if keep.sum() == 0:
            continue
        labels = list(classes)
        cv = embed_queries(embedder, [classes[c] for c in labels], templates)
        pred = np.array(labels)[np.argmax(emb[keep] @ cv.T, axis=1)]
        true = meta.loc[keep, col].to_numpy()
        majority = pd.Series(true).value_counts(normalize=True).iloc[0]
        rows.append(
            {
                "task": col,
                "n_frames": int(keep.sum()),
                "accuracy": accuracy_score(true, pred),
                "macro_F1": f1_score(true, pred, average="macro"),
                "majority_baseline_acc": float(majority),
            }
        )
    return pd.DataFrame(rows)
