"""Sanity-check plot: 2D t-SNE of post-VIB 256-dim latent codes, colored by
next-day movement class. The post-VIB analogue of plot_raw_tsne.py --
together they reproduce the left vs right panels of Figure 7 in the paper
(App. I).

Reads z_train_val.npz (saved by step4_vib.py): z of shape (N, 5, 256),
label of shape (N,). Flattens to one point per (sample, chunk) -- same 14045
points as the raw plot -- so the two figures are directly comparable.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

COLORS = {"positive": "#8b3a3a", "negative": "#5a86c4", "stable": "#a8c4dc"}


def main() -> None:
    f = np.load(DATA / "z_train_val.npz", allow_pickle=True)
    z = f["z"]                # (N, 5, 256)
    sample_labels = f["label"].astype(str)  # (N,)
    n_samples, m_chunks, d = z.shape
    print(f"z shape: {z.shape}  (N={n_samples}, M={m_chunks}, d={d})")

    # one row per (sample, chunk); each chunk inherits its sample's label
    X = z.reshape(n_samples * m_chunks, d).astype(np.float32)
    y = np.repeat(sample_labels, m_chunks)
    print(f"points to plot: {len(X)}  (dim {X.shape[1]})")
    print(f"class counts:   {dict(zip(*np.unique(y, return_counts=True)))}")

    print("running t-SNE (this takes ~30-60s on 256-dim)...")
    Z = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=0,
        verbose=1,
    ).fit_transform(X)

    # shuffle so colors don't overpaint each other in draw order
    rng = np.random.default_rng(0)
    order = rng.permutation(len(Z))
    Z_s, y_s = Z[order], y[order]

    fig, ax = plt.subplots(figsize=(8, 8))
    for cls in ("stable", "negative", "positive"):
        m = y_s == cls
        ax.scatter(Z_s[m, 0], Z_s[m, 1], s=6, c=COLORS[cls], alpha=0.6,
                   label=cls, edgecolors="none")
    ax.set_title("t-SNE 2D: text-embedding-3-small -> VIB  (train/val, post-VIB)")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(markerscale=2, loc="best")
    fig.tight_layout()

    out = DATA / "vib_tsne_train_val.png"
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
