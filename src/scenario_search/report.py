"""Leaderboard, charts and result galleries; pastes the summary into README.md.

    python -m scenario_search.report --results results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def summary_table(ret: pd.DataFrame, zs: pd.DataFrame) -> str:
    g = ret.groupby(["model", "prompts"]).agg(
        mAP=("AP", "mean"), P10=("P@10", "mean"), P50=("P@50", "mean"), base=("base_rate", "mean")
    )
    lines = [
        "| Model | Prompts | mAP | P@10 | P@50 | Random baseline (mean base rate) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (m, p), r in g.sort_values("mAP", ascending=False).iterrows():
        lines.append(f"| `{m}` | {p} | {r.mAP:.3f} | {r.P10:.2f} | {r.P50:.2f} | {r.base:.3f} |")
    if not zs.empty:
        lines += ["", "| Model | Prompts | Zero-shot task | Accuracy | Macro-F1 | Majority-class acc. |",
                  "|---|---|---|---:|---:|---:|"]
        for _, r in zs.iterrows():
            lines.append(
                f"| `{r.model}` | {r.prompts} | {r.task} | {r.accuracy:.2f} | {r.macro_F1:.2f} "
                f"| {r.majority_baseline_acc:.2f} |"
            )
    return "\n".join(lines)


def plot_per_query(ret: pd.DataFrame, out: Path) -> None:
    d = ret[ret.prompts == "ensemble"].pivot_table(index="query", columns="model", values="AP")
    d = d.loc[d.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(d) + 1.2))
    h = 0.8 / max(1, d.shape[1])
    y = np.arange(len(d))
    for i, m in enumerate(d.columns):
        ax.barh(y + i * h, d[m], height=h, label=m)
    ax.set_yticks(y + h * (d.shape[1] - 1) / 2, d.index, fontsize=8)
    ax.set_xlabel("Average precision")
    ax.set_title("Search quality per query (BDD100K labels as ground truth)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def contact_sheet(paths: list[str], title: str, out: Path, cols: int = 4) -> None:
    from PIL import Image

    rows = int(np.ceil(len(paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 1.9 + 0.4))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p in zip(np.atleast_1d(axes).ravel(), paths):
        img = Image.open(p).convert("RGB")
        img.thumbnail((480, 270))
        ax.imshow(img)
    fig.suptitle(f'"{title}"', fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    a = p.parse_args(argv)

    run = json.loads((a.results / "run.json").read_text())
    ret = pd.read_csv(a.results / "retrieval.csv")
    zs = pd.read_csv(a.results / "zero_shot.csv")
    plot_per_query(ret, a.results / "per_query_ap.png")
    parts = [
        f"_{run['n_frames']:,} frames, {len(ret['query'].unique())} benchmark queries._",
        "",
        summary_table(ret, zs),
        "",
        f"![AP per query]({a.results.as_posix()}/per_query_ap.png)",
    ]
    for g in sorted(a.results.glob("gallery_*.jpg")):
        parts += ["", f"![{g.stem}]({a.results.as_posix()}/{g.name})"]
    block = "\n".join(parts)
    (a.results / "leaderboard.md").write_text(block + "\n")
    print(block)

    if run.get("synthetic"):
        print("\nSynthetic run: README not updated.")
        return
    text = a.readme.read_text()
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        a.readme.write_text(f"{head}{START}\n{block}\n{END}{tail}")
        print(f"\nUpdated {a.readme}")


if __name__ == "__main__":
    main()
