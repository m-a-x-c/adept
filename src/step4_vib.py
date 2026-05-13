"""ADEPT step 4: Variational Information Bottleneck training.

Implements section 3.3 / Algorithm 2 lines 16-25 of the paper.

For Bitcoin (K=1 view), train ONE VIB encoder + linear classifier head on the
1536-dim OpenAI chunk embeddings, with the per-view loss of Eq. 9:

    L_k = (1/NM) sum_{i,j} [ -log p_theta(y_i | z_{i,k}^{(j)}) ]
        + beta * (1/NM) sum_{i,j} D_KL[ q_phi(z|e) || N(0, I_d) ]

Stochastic encoder (Eq. 5):
    mu        = W_mu  @ e + b_mu
    log sigma^2 = W_ls @ e + b_ls          (clipped to [-10, 10])
    sigma     = exp(0.5 * log sigma^2)
    z         = mu + sigma * eps,  eps ~ N(0, I_d)         (Eq. 7)

Classification head (Eq. 8):
    logits = W_y @ z + b_y

Hyperparameters (App. F, Bitcoin Price Trend):
    d = 256, beta = 1e-4, epochs = 100, batch_size = 4, lr = 1e-4, optimizer = Adam.

Each chunk inherits its sample's label (Eq. 9 sums over both i and j with one
y_i shared across the M chunks). Total chunk-label pairs in train/val:
    2809 samples * 5 chunks = 14,045.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Paper-specified hyperparameters (App. F, Bitcoin Price Trend).
EMB_DIM = 1536           # text-embedding-3-small
D_BOTTLENECK = 256       # paper: d = 256
BETA = 1e-4              # paper: beta = 1e-4
EPOCHS = 100             # paper: epochs = 100
BATCH_SIZE = 4           # paper: batch size = 4
LR = 1e-4                # paper: lr = 1e-4
LOGSIGMA_CLIP = (-10.0, 10.0)

M_CHUNKS = 5
LABEL_MAP = {"negative": 0, "stable": 1, "positive": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
N_CLASSES = 3


class VIB(nn.Module):
    """Single-view VIB encoder + linear classifier head (Eqs. 5, 7, 8)."""

    def __init__(self, in_dim: int = EMB_DIM, d: int = D_BOTTLENECK, n_classes: int = N_CLASSES):
        super().__init__()
        self.encoder = nn.Linear(in_dim, 2 * d)  # outputs [mu | log_sigma2]
        self.classifier = nn.Linear(d, n_classes)
        self.d = d

    def encode(self, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(e)
        mu, log_sigma2 = h.chunk(2, dim=-1)
        log_sigma2 = log_sigma2.clamp(LOGSIGMA_CLIP[0], LOGSIGMA_CLIP[1])
        return mu, log_sigma2

    def reparam(self, mu: torch.Tensor, log_sigma2: torch.Tensor) -> torch.Tensor:
        sigma = torch.exp(0.5 * log_sigma2)
        eps = torch.randn_like(sigma)
        return mu + sigma * eps

    def forward(self, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_sigma2 = self.encode(e)
        z = self.reparam(mu, log_sigma2)
        logits = self.classifier(z)
        return logits, mu, log_sigma2


def kl_to_standard_normal(mu: torch.Tensor, log_sigma2: torch.Tensor) -> torch.Tensor:
    """KL[N(mu, diag(sigma^2)) || N(0, I)] per sample, summed over latent dims.

    D_KL = 0.5 * sum( mu^2 + sigma^2 - log sigma^2 - 1 )
    """
    return 0.5 * (mu.pow(2) + log_sigma2.exp() - log_sigma2 - 1.0).sum(dim=-1)


def load_split(split: str, cache: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Returns (E, y, samples_df) where E is (N*M, 1536) and y is (N*M,)."""
    samples = pd.read_parquet(DATA / f"btc_samples_{split}.parquet")
    vecs, labels = [], []
    for _, row in samples.iterrows():
        for j in range(1, M_CHUNKS + 1):
            vecs.append(cache[row[f"chunk_{j}_text_hash"]])
            labels.append(LABEL_MAP[row["label"]])
    return np.stack(vecs).astype(np.float32), np.asarray(labels, dtype=np.int64), samples


def encode_all(model: VIB, E: np.ndarray, device: torch.device) -> np.ndarray:
    """Run the trained encoder on every chunk embedding to obtain z = mu + sigma*eps.

    The paper uses the stochastic z (Eq. 7) downstream, so we sample once per chunk.
    """
    model.eval()
    out = np.empty((len(E), D_BOTTLENECK), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(E), 256):
            batch = torch.from_numpy(E[start:start + 256]).to(device)
            mu, log_sigma2 = model.encode(batch)
            z = model.reparam(mu, log_sigma2)
            out[start:start + 256] = z.cpu().numpy()
    return out


def main() -> None:
    # ------------------------------------------------------------------ device
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        print(f"  torch version: {torch.__version__}")
        print(f"  torch built with CUDA: {torch.version.cuda}")
        print("  Install a CUDA-enabled torch build, then re-run.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA {torch.version.cuda}, torch {torch.__version__})")

    # ------------------------------------------------------------------ data
    cache_npz = np.load(DATA / "embeddings.npz", allow_pickle=False)
    cache = {k: cache_npz[k] for k in cache_npz.files}

    E_train, y_train, samples_train = load_split("train_val", cache)
    E_test,  y_test,  samples_test  = load_split("test", cache)
    print(f"train/val chunk-label pairs: {len(E_train)}")
    print(f"test chunk-label pairs:      {len(E_test)}")

    train_ds = TensorDataset(torch.from_numpy(E_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # ------------------------------------------------------------------ model
    torch.manual_seed(0)
    model = VIB().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nVIB hyperparams: d={D_BOTTLENECK}, beta={BETA}, epochs={EPOCHS}, "
          f"batch={BATCH_SIZE}, lr={LR}")
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    # ------------------------------------------------------------------ train
    import time
    log = []
    n_batches_per_epoch = len(train_loader)
    print(f"batches per epoch: {n_batches_per_epoch}")
    print(f"{'='*78}")
    print(f"{'epoch':>5} {'time(s)':>8} {'nll':>9} {'kl':>9} {'beta*kl':>10} "
          f"{'loss':>9} {'acc':>7} {'best_acc':>9}")
    print(f"{'='*78}")

    best_acc = 0.0
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        epoch_nll = 0.0
        epoch_kl  = 0.0
        epoch_correct = 0
        n_seen = 0
        for e_batch, y_batch in train_loader:
            e_batch = e_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits, mu, log_sigma2 = model(e_batch)
            nll = F.cross_entropy(logits, y_batch, reduction="mean")
            kl  = kl_to_standard_normal(mu, log_sigma2).mean()
            loss = nll + BETA * kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = e_batch.size(0)
            epoch_nll += nll.item() * bs
            epoch_kl  += kl.item()  * bs
            epoch_correct += (logits.argmax(dim=-1) == y_batch).sum().item()
            n_seen += bs

        avg_nll = epoch_nll / n_seen
        avg_kl  = epoch_kl  / n_seen
        avg_acc = epoch_correct / n_seen
        avg_beta_kl = BETA * avg_kl
        avg_loss = avg_nll + avg_beta_kl
        best_acc = max(best_acc, avg_acc)
        elapsed = time.time() - epoch_start
        log.append({"epoch": epoch, "nll": avg_nll, "kl": avg_kl, "acc": avg_acc,
                    "loss": avg_loss, "time_sec": elapsed})

        print(f"{epoch:>5d} {elapsed:>8.2f} {avg_nll:>9.4f} {avg_kl:>9.3f} "
              f"{avg_beta_kl:>10.6f} {avg_loss:>9.4f} {avg_acc:>7.4f} {best_acc:>9.4f}",
              flush=True)

    total = time.time() - t0
    print(f"{'='*78}")
    print(f"training done in {total:.1f}s  ({total/EPOCHS:.2f}s/epoch avg)")
    print(f"final chunk-acc: {avg_acc:.4f}   best chunk-acc: {best_acc:.4f}")

    # ------------------------------------------------------------------ encode + save
    print("\nencoding all chunks to latent z ...")
    z_train = encode_all(model, E_train, device).reshape(len(samples_train), M_CHUNKS, D_BOTTLENECK)
    z_test  = encode_all(model, E_test,  device).reshape(len(samples_test),  M_CHUNKS, D_BOTTLENECK)
    print(f"  z_train shape: {z_train.shape}")
    print(f"  z_test  shape: {z_test.shape}")

    np.savez(DATA / "z_train_val.npz",
             z=z_train,
             sample_id=samples_train["sample_id"].to_numpy(),
             target_date=samples_train["target_date"].astype(str).to_numpy(),
             label=samples_train["label"].to_numpy())
    np.savez(DATA / "z_test.npz",
             z=z_test,
             sample_id=samples_test["sample_id"].to_numpy(),
             target_date=samples_test["target_date"].astype(str).to_numpy(),
             label=samples_test["label"].to_numpy())
    torch.save(model.state_dict(), DATA / "vib_model.pt")
    (DATA / "vib_training_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nsaved:")
    print(f"  {DATA / 'vib_model.pt'}")
    print(f"  {DATA / 'z_train_val.npz'}")
    print(f"  {DATA / 'z_test.npz'}")
    print(f"  {DATA / 'vib_training_log.json'}")


if __name__ == "__main__":
    main()
