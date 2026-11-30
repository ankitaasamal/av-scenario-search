"""Weird Scenario Search - interactive demo.

    streamlit run app/streamlit_app.py -- --index artifacts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scenario_search.embedders import HFEmbedder, embed_queries, l2norm, load_embeddings  # noqa: E402
from scenario_search.index import VectorIndex  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--index", default=str(ROOT / "artifacts"))
args, _ = parser.parse_known_args()
INDEX = Path(args.index)

st.set_page_config(page_title="Weird Scenario Search", page_icon="🔍", layout="wide")

EXAMPLES = [
    "a cyclist at night in the rain",
    "a truck carrying a ladder",
    "a road blocked by construction cones",
    "a person crossing outside a crosswalk",
    "a car driving the wrong way",
    "a snowy highway with low visibility",
    "an animal on the road",
    "sun glare blinding the camera",
]


@st.cache_resource
def load():
    info = json.loads((INDEX / "index.json").read_text())
    model_id = info["models"][0]
    meta = pd.read_csv(INDEX / "frames.csv")
    idx = VectorIndex(load_embeddings(INDEX, model_id.split("/")[-1]), meta)
    return idx, HFEmbedder(model_id), model_id


if not (INDEX / "index.json").exists():
    st.error(f"No index found in `{INDEX}`. Build one first: see the README.")
    st.stop()

idx, embedder, model_id = load()
meta = idx.meta

st.title("🔍 Weird Scenario Search")
st.caption(
    f"Natural-language search over {len(idx):,} driving frames · model `{model_id}` · "
    "no labels were used to build this index"
)

tab_search, tab_weird = st.tabs(["Search", "Weirdest frames"])


def show_grid(rows: list[int], scores: list[float] | None = None, cols: int = 4, key: str = "g"):
    cs = st.columns(cols)
    for i, r in enumerate(rows):
        with cs[i % cols]:
            st.image(meta.path[r], use_container_width=True)
            info = [f"{meta[c][r]}" for c in ("timeofday", "weather", "scene") if c in meta]
            label = (f"{scores[i]:.3f} · " if scores else "") + " · ".join(info)
            st.caption(label)
            st.button(
                "more like this",
                key=f"{key}_{r}",
                on_click=lambda r=r: st.session_state.update(similar_to=r),
            )


with tab_search:
    c1, c2 = st.columns([3, 2])
    query = c1.text_input("Describe the scenario", EXAMPLES[0])
    negative = c2.text_input("…but NOT (optional)", "")
    st.caption("Try: " + " · ".join(f"`{e}`" for e in EXAMPLES[1:]))

    filters = {}
    fcols = st.columns(4)
    for col, fc in zip(("timeofday", "weather", "scene"), fcols):
        if col in meta:
            opts = sorted(meta[col].dropna().unique())
            sel = fc.multiselect(col, opts)
            if sel:
                filters[col] = sel
    k = fcols[3].slider("results", 4, 40, 12, step=4)

    upload = st.file_uploader("…or search with an image", type=["jpg", "jpeg", "png"])

    if "similar_to" in st.session_state:
        r = st.session_state.pop("similar_to")
        st.subheader("Frames similar to the selected one")
        hits = idx.similar_to(r, k=k, filters=filters or None)
    elif upload is not None:
        tmp = INDEX / "_upload.jpg"
        tmp.write_bytes(upload.getvalue())
        q = l2norm(embedder.embed_images([str(tmp)])[0])
        hits = idx.search(q, k=k, filters=filters or None)
    else:
        q = embed_queries(embedder, [query])[0]
        neg = embed_queries(embedder, [negative])[0] if negative.strip() else None
        hits = idx.search(q, k=k, filters=filters or None, negative_vec=neg)

    if not hits:
        st.info("Nothing matches these filters.")
    else:
        show_grid([h.row for h in hits], [h.score for h in hits], key="s")

with tab_weird:
    st.write(
        "Frames that are far from everything else in embedding space: no query, no labels. "
        "These are candidates for edge cases worth labelling first."
    )
    if "weirdness" not in meta:
        meta["weirdness"] = idx.weirdness()
    top = np.argsort(-meta["weirdness"].to_numpy())[:24]
    show_grid(top.tolist(), meta["weirdness"].to_numpy()[top].tolist(), key="w")
