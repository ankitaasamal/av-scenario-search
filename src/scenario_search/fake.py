"""A deterministic stand-in embedder + synthetic labelled frames.

Lets the whole pipeline (index, search, benchmark, app) run in tests and CI without
downloading a 600 MB model. Concept words in a text get mapped to fixed directions;
synthetic frames are built from the same directions plus noise, so "search" works.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .embedders import l2norm

CONCEPTS = [
    "night", "dawn", "dusk", "rain", "snow", "fog", "clear", "overcast", "cloudy",
    "highway", "tunnel", "parking", "gas", "residential", "city",
    "bus", "train", "tram", "cyclist", "motorcycle", "pedestrians", "daytime",
]


class FakeEmbedder:
    name = "fake"

    def __init__(self, dim: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.basis = {c: l2norm(rng.normal(size=dim)) for c in CONCEPTS}
        self.noise = l2norm(rng.normal(size=dim))

    def _text(self, t: str) -> np.ndarray:
        t = t.lower()
        v = sum((b for c, b in self.basis.items() if c in t), 0.05 * self.noise)
        return l2norm(np.asarray(v, dtype=float))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._text(t) for t in texts]).astype(np.float32)

    def embed_images(self, paths, batch_size: int = 64):  # pragma: no cover - not used
        raise NotImplementedError("FakeEmbedder works on synthetic frames only")


def synthetic_frames(fe: FakeEmbedder, n: int = 600, seed: int = 0):
    """Frames with BDD100K-style labels and matching fake embeddings."""
    rng = np.random.default_rng(seed)
    tod = rng.choice(["daytime", "night", "dawn/dusk"], n, p=[0.55, 0.38, 0.07])
    weather = rng.choice(["clear", "overcast", "rainy", "snowy", "foggy"], n,
                         p=[0.5, 0.2, 0.15, 0.12, 0.03])
    scene = rng.choice(["city street", "highway", "residential", "parking lot", "tunnel"], n,
                       p=[0.55, 0.25, 0.12, 0.05, 0.03])
    word = {"dawn/dusk": "dawn", "rainy": "rain", "snowy": "snow", "foggy": "fog",
            "city street": "city", "parking lot": "parking"}
    objs = {o: rng.random(n) < p for o, p in [("bus", 0.1), ("pedestrian", 0.4), ("train", 0.03)]}
    vecs = []
    for i in range(n):
        v = sum(fe.basis[word.get(x, x)] for x in (tod[i], weather[i], scene[i]))
        if objs["bus"][i]:
            v = v + fe.basis["bus"]
        if objs["pedestrian"][i]:
            v = v + 0.6 * fe.basis["pedestrians"]
        if objs["train"][i]:
            v = v + fe.basis["train"]
        vecs.append(v + rng.normal(0, 0.35, fe.dim))
    meta = pd.DataFrame({
        "frame_id": [f"f{i:05d}" for i in range(n)],
        "path": "",
        "source": "synthetic",
        "timeofday": tod, "weather": weather, "scene": scene,
        "n_bus": objs["bus"].astype(int),
        "n_pedestrian": objs["pedestrian"].astype(int),
        "n_train": objs["train"].astype(int),
    })
    return l2norm(np.stack(vecs)).astype(np.float32), meta
