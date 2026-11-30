"""Command line entry points.

    # 1) embed a dataset (GPU recommended; ~2 min for 10k frames on a Kaggle T4)
    python -m scenario_search.cli build --source bdd100k \\
        --images /path/bdd100k/images/100k/val \\
        --labels /path/bdd100k/labels/det_20/det_val.json \\
        --model openai/clip-vit-base-patch32 --out artifacts/

    # 2) search from the terminal
    python -m scenario_search.cli search --index artifacts/ "a cyclist at night in the rain"

    # 3) benchmark one or more models (uses BDD100K labels as ground truth)
    python -m scenario_search.cli benchmark --index artifacts/ \\
        --models openai/clip-vit-base-patch32 google/siglip-base-patch16-224
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import load_bdd100k, load_folder, load_nuscenes
from .embedders import DEFAULT_TEMPLATES, embed_queries, load_embeddings, save_embeddings
from .index import VectorIndex


def _short(model_id: str) -> str:
    return model_id.split("/")[-1]


def cmd_build(a: argparse.Namespace) -> None:
    from .embedders import HFEmbedder

    if a.source == "bdd100k":
        meta = load_bdd100k(a.images, a.labels)
    elif a.source == "nuscenes":
        meta = load_nuscenes(a.images, a.version)
    else:
        meta = load_folder(a.images)
    if a.limit:
        meta = meta.sample(n=min(a.limit, len(meta)), random_state=0).reset_index(drop=True)
    print(f"{len(meta)} frames")
    a.out.mkdir(parents=True, exist_ok=True)
    meta.to_csv(a.out / "frames.csv", index=False)

    for model_id in a.model:
        emb = HFEmbedder(model_id).embed_images(meta["path"].tolist(), a.batch_size)
        save_embeddings(a.out, _short(model_id), emb)
        print(f"saved {emb.shape} embeddings for {model_id}")

    if a.model:
        idx = VectorIndex(load_embeddings(a.out, _short(a.model[0])), meta)
        meta.assign(weirdness=idx.weirdness()).to_csv(a.out / "frames.csv", index=False)
    (a.out / "index.json").write_text(json.dumps({"models": a.model, "source": a.source}))


def cmd_search(a: argparse.Namespace) -> None:
    from .embedders import HFEmbedder

    info = json.loads((a.index / "index.json").read_text())
    model_id = a.model or info["models"][0]
    meta = pd.read_csv(a.index / "frames.csv")
    idx = VectorIndex(load_embeddings(a.index, _short(model_id)), meta)
    emb = HFEmbedder(model_id)
    q = embed_queries(emb, [a.query])[0]
    neg = embed_queries(emb, [a.negative])[0] if a.negative else None
    for h in idx.search(q, k=a.k, negative_vec=neg):
        r = meta.iloc[h.row]
        print(f"{h.score:.3f}  {r['path']}")


def cmd_benchmark(a: argparse.Namespace) -> None:
    from .embedders import HFEmbedder
    from .evaluate import retrieval_benchmark, zero_shot

    meta = pd.read_csv(a.index / "frames.csv")
    a.results.mkdir(parents=True, exist_ok=True)
    ret_all, zs_all = [], []
    for model_id in a.models:
        emb_model = HFEmbedder(model_id)
        emb = load_embeddings(a.index, _short(model_id))
        for tname, templates in {"ensemble": DEFAULT_TEMPLATES, "plain": ("{}",)}.items():
            r = retrieval_benchmark(emb_model, emb, meta, templates=templates)
            ret_all.append(r.assign(model=_short(model_id), prompts=tname))
            z = zero_shot(emb_model, emb, meta, templates=templates)
            zs_all.append(z.assign(model=_short(model_id), prompts=tname))
            print(f"{_short(model_id):<28} prompts={tname:<9} mAP={r.AP.mean():.3f} "
                  f"P@10={r['P@10'].mean():.3f}")
    ret = pd.concat(ret_all, ignore_index=True)
    zs = pd.concat(zs_all, ignore_index=True)
    ret.to_csv(a.results / "retrieval.csv", index=False)
    zs.to_csv(a.results / "zero_shot.csv", index=False)
    (a.results / "run.json").write_text(
        json.dumps({"n_frames": len(meta), "models": a.models, "synthetic": False})
    )
    print(f"wrote {a.results}/retrieval.csv and zero_shot.csv")


def cmd_demo(a: argparse.Namespace) -> None:
    """Whole benchmark on synthetic frames with a fake embedder: no downloads, no GPU."""
    from .evaluate import retrieval_benchmark, zero_shot
    from .fake import FakeEmbedder, synthetic_frames

    fe = FakeEmbedder()
    emb, meta = synthetic_frames(fe, n=2000)
    out = a.results / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    retrieval_benchmark(fe, emb, meta).assign(model="fake", prompts="ensemble").to_csv(
        out / "retrieval.csv", index=False
    )
    zero_shot(fe, emb, meta).assign(model="fake", prompts="ensemble").to_csv(
        out / "zero_shot.csv", index=False
    )
    (out / "run.json").write_text(json.dumps({"n_frames": len(meta), "synthetic": True}))
    print(f"!! SYNTHETIC demo written to {out}/ (pipeline check only, not real results) !!")


def cmd_gallery(a: argparse.Namespace) -> None:
    from .embedders import HFEmbedder
    from .report import contact_sheet

    info = json.loads((a.index / "index.json").read_text())
    model_id = info["models"][0]
    meta = pd.read_csv(a.index / "frames.csv")
    idx = VectorIndex(load_embeddings(a.index, _short(model_id)), meta)
    emb = HFEmbedder(model_id)
    a.results.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(a.queries):
        hits = idx.search(embed_queries(emb, [q])[0], k=8)
        contact_sheet([meta.path[h.row] for h in hits], q, a.results / f"gallery_{i}.jpg")
    if "weirdness" in meta:
        top = meta.sort_values("weirdness", ascending=False).path.head(8).tolist()
        contact_sheet(top, "weirdest frames (no query)", a.results / "gallery_weird.jpg")
    print(f"galleries written to {a.results}/")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="embed a dataset")
    b.add_argument("--source", choices=["bdd100k", "nuscenes", "folder"], required=True)
    b.add_argument("--images", type=Path, required=True,
                   help="image folder (nuscenes: the dataroot)")
    b.add_argument("--labels", type=Path, help="BDD100K label json")
    b.add_argument("--version", default="v1.0-mini", help="nuScenes version")
    b.add_argument("--model", nargs="+", default=["openai/clip-vit-base-patch32"])
    b.add_argument("--limit", type=int, default=None, help="random subset size")
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--out", type=Path, default=Path("artifacts"))
    b.set_defaults(fn=cmd_build)

    s = sub.add_parser("search", help="text search from the terminal")
    s.add_argument("query")
    s.add_argument("--index", type=Path, default=Path("artifacts"))
    s.add_argument("--model", default=None)
    s.add_argument("--negative", default=None, help="what the frames should NOT show")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(fn=cmd_search)

    e = sub.add_parser("benchmark", help="retrieval + zero-shot metrics on BDD100K labels")
    e.add_argument("--index", type=Path, default=Path("artifacts"))
    e.add_argument("--models", nargs="+", default=["openai/clip-vit-base-patch32"])
    e.add_argument("--results", type=Path, default=Path("results"))
    e.set_defaults(fn=cmd_benchmark)

    d = sub.add_parser("demo", help="synthetic end-to-end run, no downloads")
    d.add_argument("--results", type=Path, default=Path("results"))
    d.set_defaults(fn=cmd_demo)

    g = sub.add_parser("gallery", help="save result grids for the README")
    g.add_argument("queries", nargs="+")
    g.add_argument("--index", type=Path, default=Path("artifacts"))
    g.add_argument("--results", type=Path, default=Path("results"))
    g.set_defaults(fn=cmd_gallery)

    a = p.parse_args(argv)
    np.set_printoptions(precision=3)
    a.fn(a)


if __name__ == "__main__":
    main()
