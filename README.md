# 🔍 Weird Scenario Search

**Type "a cyclist at night in the rain" and find those moments in hours of dashcam footage, with no labels needed.**

![tests](https://github.com/ankitaasamal/av-scenario-search/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-CLIP%20%7C%20SigLIP-ee4c2c)
![streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b)

Self-driving and ADAS fleets record far more video than anyone can label. The common cases (sunny highway, car ahead) are plentiful. The cases that break perception models are rare: a ladder falling off a truck, a pedestrian in a costume, snow plus sun glare. Engineers spend a lot of time **finding those edge cases** so they can label them, test against them and retrain.

This project builds a **search engine for driving scenarios**:

* 🔤 **Text search:** describe a scene in plain English, get the best-matching frames
* 🖼️ **Image search:** "find more frames like this one"
* 🚫 **Negative prompts:** "pedestrians, *but not* at a crosswalk"
* 🎛️ **Metadata filters:** combine free text with structured fields (night, rainy, highway)
* 👽 **Weirdness score:** with no query at all, rank frames by how isolated they are in embedding space, to surface unknown unknowns worth labelling first
* 📏 **Measured, not eyeballed:** retrieval quality is benchmarked against human labels the engine never saw

## How it works

```
dashcam frames ──► vision-language model ──► 512/768-d vectors ──► vector index
 (BDD100K,          (CLIP or SigLIP,            (L2-normalised,        (NumPy exact search,
  nuScenes,          image encoder)              float16 on disk)       FAISS for >200k)
  your folder)                                                              │
                                                                            ▼
 "a cyclist at night" ──► same model, text encoder ──► query vector ──► cosine top-k
                          (prompt ensembling:                            + filters
                           3 phrasings averaged)                         + negative prompt
                                                                         + near-duplicate removal
```

CLIP and SigLIP were trained on hundreds of millions of image–caption pairs, so pictures and sentences land in **the same vector space**. A sentence's nearest images are the frames that match it. No training and no labels are needed, and new queries work instantly.

## Evaluation

BDD100K (Berkeley DeepDrive) labels each frame with weather, scene type, time of day and every object in it. The search engine **never sees these labels**; they are only used as an answer key:

* **18 benchmark queries** in three groups: attribute ("a tunnel"), object ("a cyclist") and compound ("a rainy night")
* **mAP, P@10, P@50** for each query, against the random baseline (the share of relevant frames)
* **Zero-shot classification** of weather and time of day, against the majority-class baseline
* **Model comparison:** OpenAI CLIP ViT-B/32 vs. Google SigLIP B/16
* **Prompt ablation:** prompt ensembling vs. the plain query

<!-- RESULTS:START -->
_Not filled in yet. Run `notebooks/kaggle_full_run.ipynb` (free Kaggle GPU, ~20 min) and this section is generated automatically from `results/`._
<!-- RESULTS:END -->

## Run it

```bash
git clone https://github.com/ankitaasamal/av-scenario-search.git
cd av-scenario-search
pip install -e ".[all]"

make demo      # synthetic end-to-end check (fake embedder), no downloads
make test

# real data: BDD100K val images + detection labels under data/bdd100k/
make build     # embed with CLIP + SigLIP -> artifacts/
make benchmark # -> results/retrieval.csv, results/zero_shot.csv
make gallery   # result grids for this README
make report    # tables + charts pasted into this README
make app       # Streamlit UI
make api       # REST API: GET /search?q=...&k=10&not=...
```

Other data sources: `--source nuscenes` (reads the nuScenes JSON tables directly; scene descriptions such as "Night, rain, peds crossing" become metadata) or `--source folder` for any folder of images, e.g. your own dashcam clips.

## Project structure

```
src/scenario_search/
  datasets.py    BDD100K / nuScenes / folder -> one frame table
  embedders.py   Hugging Face CLIP & SigLIP wrapper, prompt ensembling
  index.py       vector index: filters, negative prompts, dedup, weirdness
  evaluate.py    benchmark queries, P@k, AP, zero-shot classification
  cli.py         build · search · benchmark · gallery · demo
  report.py      leaderboard, charts, README update
  api.py         FastAPI service
  fake.py        deterministic fake embedder for tests / CI
app/streamlit_app.py
notebooks/kaggle_full_run.ipynb
Dockerfile       CPU image serving the API
tests/           pytest, runs in GitHub Actions
```

## Limitations and next steps

* CLIP-style models struggle with **counting, small distant objects and spatial relations** ("a car *left of* a bus"). The per-query chart shows where it fails.
* Label-based relevance is strict: a frame that clearly shows rain but is labelled "overcast" counts as a miss.
* Next steps: region-level search (embed object crops), temporal search over clips, and fine-tuning the text tower on driving captions. Also active learning: send the highest-weirdness frames to a labelling queue.

## Data and licences

BDD100K and nuScenes have their own non-commercial licences; this repository contains **no images**, only code. Result galleries in `results/` are small thumbnails generated for illustration.

---
MIT License (code) · Ankita Samal
