"""Turn a driving dataset into a flat table of frames + metadata.

Supported sources:

* ``bdd100k``  - BDD100K images + a detection label JSON (2018 or 2020 format). The
  per-image attributes (weather, scene, time of day) and object categories are used
  as *ground truth* for evaluating search quality.
* ``nuscenes`` - nuScenes (e.g. v1.0-mini): front-camera key frames + the human-written
  scene description ("Night, rain, peds crossing") read straight from the JSON tables,
  no devkit needed.
* ``folder``   - any folder of images (your own dashcam clips, for example).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# BDD100K changed category names between the 2018 and 2020 label releases.
CATEGORY_ALIASES = {
    "person": "pedestrian",
    "bike": "bicycle",
    "motor": "motorcycle",
}


def _norm_cat(c: str) -> str:
    return CATEGORY_ALIASES.get(c, c)


def load_folder(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    return pd.DataFrame(
        {"frame_id": [p.stem for p in paths], "path": [str(p) for p in paths], "source": "folder"}
    )


def load_bdd100k(images_dir: str | Path, labels_json: str | Path) -> pd.DataFrame:
    images_dir = Path(images_dir)
    labels = json.loads(Path(labels_json).read_text())
    rows = []
    for item in labels:
        path = images_dir / item["name"]
        if not path.exists():
            continue
        attrs = item.get("attributes", {}) or {}
        cats = Counter(_norm_cat(lab["category"]) for lab in item.get("labels", []) or [])
        rows.append(
            {
                "frame_id": Path(item["name"]).stem,
                "path": str(path),
                "source": "bdd100k",
                "weather": attrs.get("weather", "undefined"),
                "scene": attrs.get("scene", "undefined"),
                "timeofday": attrs.get("timeofday", "undefined"),
                "objects": ";".join(sorted(cats)),
                **{f"n_{c.replace(' ', '_')}": n for c, n in cats.items()},
            }
        )
    df = pd.DataFrame(rows)
    count_cols = [c for c in df.columns if c.startswith("n_")]
    df[count_cols] = df[count_cols].fillna(0).astype(int)
    return df


def load_nuscenes(dataroot: str | Path, version: str = "v1.0-mini", channel: str = "CAM_FRONT"):
    dataroot = Path(dataroot)
    tables = {
        name: json.loads((dataroot / version / f"{name}.json").read_text())
        for name in ("scene", "sample", "sample_data", "calibrated_sensor", "sensor")
    }
    sensor_by_token = {s["token"]: s["channel"] for s in tables["sensor"]}
    cs_channel = {
        c["token"]: sensor_by_token[c["sensor_token"]] for c in tables["calibrated_sensor"]
    }
    scene_by_token = {s["token"]: s for s in tables["scene"]}
    sample_scene = {s["token"]: s["scene_token"] for s in tables["sample"]}

    rows = []
    for sd in tables["sample_data"]:
        if not sd["is_key_frame"] or cs_channel.get(sd["calibrated_sensor_token"]) != channel:
            continue
        scene = scene_by_token[sample_scene[sd["sample_token"]]]
        desc = scene["description"]
        rows.append(
            {
                "frame_id": sd["token"],
                "path": str(dataroot / sd["filename"]),
                "source": "nuscenes",
                "scene_name": scene["name"],
                "description": desc,
                "timeofday": "night" if "night" in desc.lower() else "daytime",
                "weather": "rainy" if "rain" in desc.lower() else "undefined",
                "timestamp": sd["timestamp"],
            }
        )
    return pd.DataFrame(rows).sort_values(["scene_name", "timestamp"]).reset_index(drop=True)
