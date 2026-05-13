"""ADEPT step 7: Evaluate the fine-tuned classifier on the 2023 test set.

Reproduces the per-application reporting block the paper uses (App. E /
App. I of the OpenReview version, App. G of the arXiv preprint):

  - Overall test accuracy
  - Per-class precision / recall / F1 (with macro and weighted averages)
  - Normalized confusion matrix (saved as PNG)
  - t-SNE 2D projection of the post-classifier encoder representations on
    the test set, colored by true class (the right-panel analogue of the
    raw-embedding t-SNE from step3's plot_raw_tsne.py)

Also dumps every test-set prediction (top-1 class and full softmax
probabilities) to a CSV so we can dig into individual mistakes later.

No retraining happens here. We load the epoch-200 checkpoint from step 6
and the VIB latents from step 4, and run one forward pass over the test
parquet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score,
)

# share architecture + constants with step 6
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step6_finetune import (  # noqa: E402
    DATA, TransformerClassifier,
    LABEL_MAP, INV_LABEL_MAP, N_CLASSES, M_CHUNKS, E_DIM,
)

CLASS_ORDER = ["negative", "stable", "positive"]  # display + plot order
COLORS = {"positive": "#8b3a3a", "negative": "#5a86c4", "stable": "#a8c4dc"}


def load_test():
    f = np.load(DATA / "z_test.npz", allow_pickle=True)
    Z = f["z"].astype(np.float32)
    y_str = f["label"].astype(str)
    y = np.asarray([LABEL_MAP[s] for s in y_str], dtype=np.int64)
    sid = f["sample_id"].astype(str)
    tgt = f["target_date"].astype(str)
    return Z, y, y_str, sid, tgt


@torch.no_grad()
def forward_all(model: TransformerClassifier, Z: np.ndarray, device: torch.device,
                batch_size: int = 256):
    """Returns (logits, probs, h_pooled) over the whole array, on CPU."""
    model.eval()
    logits_all, h_all = [], []
    for s in range(0, len(Z), batch_size):
        z_batch = torch.from_numpy(Z[s:s + batch_size]).to(device)
        h0 = model.input_proj(z_batch) + model.pos_enc
        h_enc = model.encoder(h0)              # (B, M, h)
        h_bar = h_enc.mean(dim=1)              # (B, h)
        logits = model.classifier(h_bar)       # (B, C)
        logits_all.append(logits.cpu().numpy())
        h_all.append(h_bar.cpu().numpy())
    logits = np.concatenate(logits_all, axis=0)
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    h_pooled = np.concatenate(h_all, axis=0)
    return logits, probs, h_pooled


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path) -> None:
    """Normalized (row-wise) confusion matrix, paper-style green/red colormap."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cmap = plt.get_cmap("RdYlGn_r")
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=11)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Normalized Confusion Matrix (2023 test set)")
    fig.colorbar(im, ax=ax, label="Proportion")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tsne(h_pooled: np.ndarray, y_str: np.ndarray, out_path: Path) -> None:
    """2D t-SNE of the post-classifier pooled representations (test set)."""
    print(f"running t-SNE on {len(h_pooled)} points of dim {h_pooled.shape[1]} ...")
    perplexity = min(30, max(5, len(h_pooled) // 4))
    Z2 = TSNE(
        n_components=2, perplexity=perplexity, learning_rate="auto",
        init="pca", random_state=0, verbose=0,
    ).fit_transform(h_pooled.astype(np.float32))

    rng = np.random.default_rng(0)
    order = rng.permutation(len(Z2))
    Z_s, y_s = Z2[order], y_str[order]

    fig, ax = plt.subplots(figsize=(7, 6))
    for cls in ("stable", "negative", "positive"):
        m = y_s == cls
        ax.scatter(Z_s[m, 0], Z_s[m, 1], s=18, c=COLORS[cls], alpha=0.75,
                   label=cls, edgecolors="none")
    ax.set_title("t-SNE 2D: post-classifier pooled features  (2023 test)")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(markerscale=1.4, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    Z_test, y_test, y_test_str, sid, tgt = load_test()
    print(f"Z_test: {Z_test.shape}    label counts: "
          f"{dict(zip(*np.unique(y_test_str, return_counts=True)))}")

    # ---- load classifier
    model = TransformerClassifier().to(device)
    state = torch.load(DATA / "clf_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded {DATA / 'clf_model.pt'}")

    # ---- forward pass
    logits, probs, h_pooled = forward_all(model, Z_test, device)
    y_pred = probs.argmax(axis=1)

    # ---- overall metrics
    acc = accuracy_score(y_test, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print()
    print(f"{'='*60}")
    print(f"Test accuracy: {acc:.4f}  ({(y_pred == y_test).sum()}/{len(y_test)})")
    print(f"Macro    P/R/F1: {p_macro:.4f} / {r_macro:.4f} / {f1_macro:.4f}")
    print(f"Weighted P/R/F1: {p_weighted:.4f} / {r_weighted:.4f} / {f1_weighted:.4f}")
    print(f"{'='*60}")

    # ---- per-class table (in fixed class order, not sklearn's sorted-by-id)
    cls_ids = [LABEL_MAP[c] for c in CLASS_ORDER]
    p, r, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=cls_ids, zero_division=0
    )
    print(f"\n{'class':<10} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>9}")
    for cls, pi, ri, fi, si in zip(CLASS_ORDER, p, r, f1, support):
        print(f"{cls:<10} {pi:>10.4f} {ri:>8.4f} {fi:>8.4f} {si:>9d}")

    # ---- full sklearn report (saved to JSON for reuse)
    report = classification_report(
        y_test, y_pred,
        labels=cls_ids,
        target_names=CLASS_ORDER,
        zero_division=0,
        output_dict=True,
    )

    # ---- confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=cls_ids)
    print("\nConfusion matrix (rows = true, cols = pred), class order:",
          CLASS_ORDER)
    print(cm)

    # ---- save everything
    summary = {
        "accuracy": acc,
        "macro_precision":    p_macro,
        "macro_recall":       r_macro,
        "macro_f1":           f1_macro,
        "weighted_precision": p_weighted,
        "weighted_recall":    r_weighted,
        "weighted_f1":        f1_weighted,
        "class_order":        CLASS_ORDER,
        "confusion_matrix":   cm.tolist(),
        "classification_report": report,
        "test_size":          int(len(y_test)),
        "test_class_counts":  {c: int(np.sum(y_test_str == c)) for c in CLASS_ORDER},
    }
    (DATA / "test_metrics.json").write_text(json.dumps(summary, indent=2))

    pred_df = pd.DataFrame({
        "sample_id":   sid,
        "target_date": tgt,
        "true_label":  y_test_str,
        "pred_label":  [INV_LABEL_MAP[i] for i in y_pred],
        "p_negative":  probs[:, LABEL_MAP["negative"]],
        "p_stable":    probs[:, LABEL_MAP["stable"]],
        "p_positive":  probs[:, LABEL_MAP["positive"]],
        "correct":     (y_pred == y_test),
    })
    pred_df.to_csv(DATA / "test_predictions.csv", index=False)

    # ---- plots
    plot_confusion_matrix(cm, CLASS_ORDER, DATA / "test_confusion_matrix.png")
    plot_tsne(h_pooled, y_test_str, DATA / "test_tsne.png")

    print(f"\nsaved:")
    print(f"  {DATA / 'test_metrics.json'}")
    print(f"  {DATA / 'test_predictions.csv'}")
    print(f"  {DATA / 'test_confusion_matrix.png'}")
    print(f"  {DATA / 'test_tsne.png'}")


if __name__ == "__main__":
    main()
