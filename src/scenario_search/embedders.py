"""Image and text encoders that map into one shared vector space.

``HFEmbedder`` wraps any Hugging Face vision-language model with
``get_image_features`` / ``get_text_features``. Tested choices:

* ``openai/clip-vit-base-patch32``      (CLIP, OpenAI 2021, fast)
* ``openai/clip-vit-large-patch14``     (CLIP, bigger + slower)
* ``google/siglip-base-patch16-224``    (SigLIP, Google 2023, sigmoid loss)

All vectors are L2-normalised, so cosine similarity == dot product.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

DEFAULT_TEMPLATES = (
    "a dashcam photo of {}.",
    "a photo taken from a car of {}.",
    "{}",
)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, paths: list[str], batch_size: int = 64) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def _as_tensor(out):
    """transformers versions differ: some return a tensor, newer ones an output object."""
    if hasattr(out, "shape"):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    return out[0]


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def embed_queries(
    embedder: Embedder, queries: list[str], templates: Iterable[str] = DEFAULT_TEMPLATES
) -> np.ndarray:
    """Prompt ensembling: average the embeddings of several phrasings of each query."""
    templates = list(templates)
    flat = [t.format(q) for q in queries for t in templates]
    e = embedder.embed_texts(flat).reshape(len(queries), len(templates), -1)
    return l2norm(e.mean(axis=1))


class HFEmbedder:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.name = model_id.split("/")[-1]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.is_siglip = "siglip" in model_id.lower()
        cfg = self.model.config
        self.dim = int(getattr(cfg, "projection_dim", None) or cfg.text_config.hidden_size)

    def embed_images(self, paths: list[str], batch_size: int = 64) -> np.ndarray:
        from PIL import Image
        from tqdm.auto import tqdm

        out = []
        for i in tqdm(range(0, len(paths), batch_size), desc=f"embedding ({self.name})"):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
            with self.torch.no_grad():
                f = _as_tensor(self.model.get_image_features(**inputs))
            out.append(f.float().cpu().numpy())
        return l2norm(np.concatenate(out)).astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        kw = {"padding": "max_length", "max_length": 64} if self.is_siglip else {"padding": True}
        inputs = self.processor(text=texts, return_tensors="pt", truncation=True, **kw)
        inputs = inputs.to(self.device)
        with self.torch.no_grad():
            f = _as_tensor(self.model.get_text_features(**inputs))
        return l2norm(f.float().cpu().numpy()).astype(np.float32)


def save_embeddings(folder: Path, model_name: str, emb: np.ndarray) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"emb_{model_name}.npy"
    np.save(path, emb.astype(np.float16))  # half precision: 2x smaller, no measurable loss
    return path


def load_embeddings(folder: Path, model_name: str) -> np.ndarray:
    return np.load(folder / f"emb_{model_name}.npy").astype(np.float32)
