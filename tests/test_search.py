import json

import numpy as np
import pandas as pd
import pytest

from scenario_search.datasets import load_bdd100k, load_folder, load_nuscenes
from scenario_search.embedders import embed_queries, l2norm
from scenario_search.evaluate import (
    BDD_BENCHMARK,
    average_precision,
    precision_at_k,
    retrieval_benchmark,
    zero_shot,
)
from scenario_search.fake import FakeEmbedder, synthetic_frames
from scenario_search.index import VectorIndex


@pytest.fixture(scope="module")
def setup():
    fe = FakeEmbedder()
    emb, meta = synthetic_frames(fe, n=800)
    return fe, emb, meta, VectorIndex(emb, meta)


# ---------------------------------------------------------------- metrics
def test_average_precision_known_values():
    assert average_precision(np.array([1, 0, 1, 0.0])) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision(np.array([1, 1, 0, 0.0])) == 1.0
    assert np.isnan(average_precision(np.zeros(4)))


def test_precision_at_k():
    assert precision_at_k(np.array([1, 0, 1, 1.0]), 2) == 0.5


# ---------------------------------------------------------------- index
def test_search_finds_night_frames(setup):
    fe, _, meta, idx = setup
    q = embed_queries(fe, ["driving at night"])[0]
    hits = idx.search(q, k=20, dedup_threshold=None)
    night = meta.timeofday.iloc[[h.row for h in hits]]
    assert (night == "night").mean() >= 0.9
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_filters(setup):
    fe, _, meta, idx = setup
    q = embed_queries(fe, ["a bus"])[0]
    hits = idx.search(q, k=15, filters={"weather": ["snowy"]})
    assert hits and all(meta.weather[h.row] == "snowy" for h in hits)


def test_negative_prompt_pushes_concept_out(setup):
    fe, _, meta, idx = setup
    q = embed_queries(fe, ["rain"])[0]
    neg = embed_queries(fe, ["night"])[0]
    with_neg = idx.search(q, k=30, negative_vec=neg, dedup_threshold=None)
    without = idx.search(q, k=30, dedup_threshold=None)
    frac = lambda hs: (meta.timeofday.iloc[[h.row for h in hs]] == "night").mean()  # noqa: E731
    assert frac(with_neg) < frac(without)


def test_dedup_removes_near_duplicates():
    v = l2norm(np.array([[1, 0, 0], [1, 0.01, 0], [0, 1, 0], [0.7, 0.7, 0]], dtype=float))
    idx = VectorIndex(v.astype(np.float32), pd.DataFrame({"i": range(4)}))
    rows = [h.row for h in idx.search(np.array([1, 0, 0], np.float32), k=3, dedup_threshold=0.99)]
    assert 0 in rows and 1 not in rows


def test_similar_to_excludes_itself(setup):
    _, _, _, idx = setup
    hits = idx.similar_to(5, k=5)
    assert len(hits) == 5 and all(h.row != 5 for h in hits)


def test_weirdness_flags_outlier():
    rng = np.random.default_rng(0)
    base = l2norm(np.array([1.0, 0, 0, 0]) + rng.normal(0, 0.05, (50, 4)))
    outlier = l2norm(np.array([[0, 0, 0, 1.0]]))
    emb = np.vstack([base, outlier]).astype(np.float32)
    w = VectorIndex(emb, pd.DataFrame({"i": range(51)})).weirdness(k=5, batch=7)
    assert int(np.argmax(w)) == 50


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        VectorIndex(np.zeros((3, 2), np.float32), pd.DataFrame({"a": [1, 2]}))


# ---------------------------------------------------------------- benchmark
def test_benchmark_beats_random(setup):
    fe, emb, meta, _ = setup
    res = retrieval_benchmark(fe, emb, meta, BDD_BENCHMARK)
    assert len(res) >= 5
    assert (res.AP > res.base_rate).mean() > 0.8


def test_zero_shot_runs(setup):
    fe, emb, meta, _ = setup
    z = zero_shot(fe, emb, meta)
    assert set(z.task) == {"weather", "timeofday"}
    assert (z.accuracy > 0.6).all()


# ---------------------------------------------------------------- loaders
def _img(path):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)


def test_load_bdd100k(tmp_path):
    _img(tmp_path / "img" / "a.jpg")
    labels = [
        {"name": "a.jpg", "attributes": {"weather": "rainy", "scene": "highway",
                                         "timeofday": "night"},
         "labels": [{"category": "person"}, {"category": "car"}, {"category": "car"}]},
        {"name": "missing.jpg", "attributes": {}, "labels": []},
    ]
    (tmp_path / "l.json").write_text(json.dumps(labels))
    df = load_bdd100k(tmp_path / "img", tmp_path / "l.json")
    assert len(df) == 1
    r = df.iloc[0]
    assert r.weather == "rainy" and r.n_car == 2 and r.n_pedestrian == 1


def test_load_nuscenes(tmp_path):
    v = tmp_path / "v1.0-mini"
    v.mkdir()
    tables = {
        "scene": [{"token": "s1", "name": "scene-0001", "description": "Night, rain, peds"}],
        "sample": [{"token": "x1", "scene_token": "s1"}],
        "sensor": [{"token": "sen1", "channel": "CAM_FRONT"}, {"token": "sen2", "channel": "LIDAR_TOP"}],
        "calibrated_sensor": [{"token": "c1", "sensor_token": "sen1"},
                              {"token": "c2", "sensor_token": "sen2"}],
        "sample_data": [
            {"token": "d1", "sample_token": "x1", "calibrated_sensor_token": "c1",
             "is_key_frame": True, "filename": "samples/CAM_FRONT/a.jpg", "timestamp": 1},
            {"token": "d2", "sample_token": "x1", "calibrated_sensor_token": "c2",
             "is_key_frame": True, "filename": "samples/LIDAR_TOP/a.bin", "timestamp": 1},
        ],
    }
    for k, t in tables.items():
        (v / f"{k}.json").write_text(json.dumps(t))
    df = load_nuscenes(tmp_path)
    assert len(df) == 1 and df.timeofday[0] == "night" and df.weather[0] == "rainy"


def test_load_folder(tmp_path):
    _img(tmp_path / "x" / "1.png")
    _img(tmp_path / "2.jpg")
    (tmp_path / "notes.txt").write_text("hi")
    assert len(load_folder(tmp_path)) == 2


# ---------------------------------------------------------------- demo + report
def test_demo_and_report(tmp_path):
    from scenario_search.cli import main as cli
    from scenario_search.report import main as report

    cli(["demo", "--results", str(tmp_path)])
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\ny\n")
    report(["--results", str(tmp_path / "synthetic"), "--readme", str(readme)])
    assert (tmp_path / "synthetic" / "per_query_ap.png").exists()
    assert "old" in readme.read_text()  # synthetic runs must never overwrite the README
