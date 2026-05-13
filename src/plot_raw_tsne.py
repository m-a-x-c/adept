"""Sanity-check plot: 2D t-SNE of raw 1536-dim OpenAI embeddings, colored
by next-day movement class. Reproduces the left panel of Figure 7 in the
paper (App. I).

We plot every (sample, chunk) slot from the train/val split (not just unique
chunks) -- 2809 x 5 = 14,045 points. Each chunk inherits its sample's label.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

M = 5
COLORS = {"positive": "#8b3a3a", "negative": "#5a86c4", "stable":   "#a8c4dc"}


def main() -> None:
    samples = pd.read_parquet(DATA / "btc_samples_train_val.parquet")
    cache = np.load(DATA / "embeddings.npz", allow_pickle=False)
    cache = {k: cache[k] for k in cache.files}
    print(f"samples: {len(samples)},  unique embedded chunks: {len(cache)}")

    vecs = []
    labels = []
    for _, row in samples.iterrows():
        for j in range(1, M + 1):
            vecs.append(cache[row[f"chunk_{j}_text_hash"]])
            labels.append(row["label"])
    X = np.stack(vecs).astype(np.float32)
    y = np.array(labels)
    print(f"points to plot: {len(X)}  (dim {X.shape[1]})")
    print(f"class counts:   {dict(zip(*np.unique(y, return_counts=True)))}")

    print("running t-SNE (this takes ~1-2 min)...")
    Z = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=0,
        verbose=1,
    ).fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 8))
    for cls in ("stable", "negative", "positive"):
        m = y == cls
        ax.scatter(Z[m, 0], Z[m, 1], s=6, c=COLORS[cls], alpha=0.6, label=cls, edgecolors="none")
    ax.set_title("t-SNE 2D: text-embedding-3-small  (train/val, raw, pre-VIB)")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(markerscale=2, loc="best")
    fig.tight_layout()

    out = DATA / "raw_tsne_train_val.png"
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
