"""ADEPT step 5 — VARIANT C: encoder-as-decoder (self-attention mirror).

The most literal reading of §3.4: 'Stacked multi-head self-attention layers
encode the sequence into H_L, then a decoder reconstructs F_hat'. If the
authors meant cross-attention they almost certainly would have said so;
this variant takes them at face value and uses a second stack of self-
attention layers (no cross-attn, no learned queries) on top of H_L.

Architecture:
    Z (M, E)
      -> input_proj (E -> h) + pos_enc
      -> encoder: L-layer self-attn stack    -> H_L (M, h)
      -> decoder: L-layer self-attn stack    -> H_dec (M, h)
      -> output_proj (h -> E)                -> Z_hat (M, E)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

M_CHUNKS = 5
E_DIM = 256
K_VIEWS = 1

H_MODEL = 128
N_HEAD = 16
N_LAYERS = 2
DIM_FF = 128
AE_EPOCHS = 100
AE_LR = 1e-4
AE_BATCH = 4
SEED = 0

VARIANT = "selfattn"


class TransformerAE(nn.Module):
    def __init__(self, e_dim: int = E_DIM, h: int = H_MODEL, n_head: int = N_HEAD,
                 n_layers: int = N_LAYERS, dim_ff: int = DIM_FF, m_chunks: int = M_CHUNKS):
        super().__init__()
        self.m_chunks = m_chunks
        self.e_dim = e_dim
        self.h = h

        self.input_proj = nn.Linear(e_dim, h)
        self.output_proj = nn.Linear(h, e_dim)

        self.pos_enc = nn.Parameter(torch.zeros(1, m_chunks, h))
        nn.init.normal_(self.pos_enc, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=n_layers)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        h0 = self.input_proj(z) + self.pos_enc
        return self.encoder(h0)

    def decode(self, h_enc: torch.Tensor) -> torch.Tensor:
        h_dec = self.decoder(h_enc)
        return self.output_proj(h_dec)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_enc = self.encode(z)
        z_hat = self.decode(h_enc)
        return z_hat, h_enc


def build_model() -> TransformerAE:
    return TransformerAE()


def ae_loss(z_hat: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    m, e = z.shape[-2], z.shape[-1]
    per_sample = 0.5 * ((z_hat - z) ** 2).sum(dim=(-2, -1)) / (m * e)
    return per_sample.mean()


def encode_all(model: TransformerAE, Z: np.ndarray, device: torch.device,
               batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = np.empty((len(Z), model.m_chunks, model.h), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(Z), batch_size):
            batch = torch.from_numpy(Z[s:s + batch_size]).to(device)
            h_enc = model.encode(batch)
            out[s:s + batch_size] = h_enc.cpu().numpy()
    return out


def train_ae(
    Z_train: np.ndarray,
    Z_eval: np.ndarray,
    device: torch.device,
    *,
    epochs: int = AE_EPOCHS,
    batch_size: int = AE_BATCH,
    lr: float = AE_LR,
    seed: int = SEED,
    verbose: bool = True,
) -> tuple[TransformerAE, list[dict]]:
    """Train a fresh TransformerAE. `Z_eval` is used for per-epoch eval only
    (no checkpoint selection happens inside this function)."""
    torch.manual_seed(seed)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(torch.from_numpy(Z_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    Z_eval_t = torch.from_numpy(Z_eval).to(device)

    log: list[dict] = []
    best_eval = float("inf")
    prev_eval = float("nan")

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[variant={VARIANT}] h={H_MODEL}, n_head={N_HEAD}, L={N_LAYERS}, "
              f"dim_ff={DIM_FF}, epochs={epochs}, batch={batch_size}, lr={lr}, "
              f"params={n_params:,}, batches/epoch={len(train_loader)}")
        header = (f"{'epoch':>5} {'time(s)':>8} {'samp/s':>8} {'train_loss':>12} "
                  f"{'eval_loss':>11} {'best_eval':>11} {'delta':>10} "
                  f"{'grad_norm':>10} {'lr':>9} {'gpu_mb':>8}")
        bar = "=" * len(header)
        print(bar); print(header); print(bar)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        ep_loss = 0.0
        n_seen = 0
        grad_norm_sum = 0.0
        grad_norm_count = 0
        for (z_batch,) in train_loader:
            z_batch = z_batch.to(device, non_blocking=True)
            z_hat, _ = model(z_batch)
            loss = ae_loss(z_hat, z_batch)

            optimizer.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            optimizer.step()

            bs = z_batch.size(0)
            ep_loss += loss.item() * bs
            n_seen += bs
            grad_norm_sum += float(gn)
            grad_norm_count += 1

        avg_train = ep_loss / n_seen
        avg_grad_norm = grad_norm_sum / max(grad_norm_count, 1)

        model.eval()
        with torch.no_grad():
            z_hat_te, _ = model(Z_eval_t)
            eval_loss = ae_loss(z_hat_te, Z_eval_t).item()
        delta = eval_loss - prev_eval if epoch > 1 else 0.0
        best_eval = min(best_eval, eval_loss)
        prev_eval = eval_loss
        elapsed = time.time() - ep_t0
        samples_per_sec = n_seen / max(elapsed, 1e-9)
        cur_lr = optimizer.param_groups[0]["lr"]
        gpu_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                  if device.type == "cuda" else 0.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        log.append({
            "epoch": epoch, "train_loss": avg_train, "eval_loss": eval_loss,
            "best_eval_loss": best_eval, "eval_delta": delta,
            "grad_norm": avg_grad_norm, "lr": cur_lr,
            "samples_per_sec": samples_per_sec, "gpu_peak_mb": gpu_mb,
            "time_sec": elapsed,
        })
        if verbose:
            print(f"{epoch:>5d} {elapsed:>8.2f} {samples_per_sec:>8.1f} "
                  f"{avg_train:>12.6f} {eval_loss:>11.6f} {best_eval:>11.6f} "
                  f"{delta:>+10.2e} {avg_grad_norm:>10.4f} {cur_lr:>9.2e} "
                  f"{gpu_mb:>8.1f}", flush=True)

    return model, log


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"[variant={VARIANT}] Using GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA {torch.version.cuda}, torch {torch.__version__})")

    f_tr = np.load(DATA / "z_train_val.npz", allow_pickle=True)
    f_te = np.load(DATA / "z_test.npz",      allow_pickle=True)
    Z_train = f_tr["z"].astype(np.float32)
    Z_test  = f_te["z"].astype(np.float32)
    assert Z_train.shape[1:] == (M_CHUNKS, E_DIM)
    assert Z_test.shape[1:]  == (M_CHUNKS, E_DIM)
    print(f"Z_train: {Z_train.shape}    Z_test: {Z_test.shape}")

    t0 = time.time()
    model, log = train_ae(Z_train, Z_test, device,
                          epochs=AE_EPOCHS, batch_size=AE_BATCH, lr=AE_LR, seed=SEED)
    total = time.time() - t0
    avg_train = log[-1]["train_loss"]; test_loss = log[-1]["eval_loss"]; best_test = log[-1]["best_eval_loss"]
    print(f"[variant={VARIANT}] AE pretraining done in {total:.1f}s  ({total/AE_EPOCHS:.2f}s/epoch avg)")
    print(f"final train_loss: {avg_train:.6f}   final test_loss: {test_loss:.6f}   "
          f"best test_loss: {best_test:.6f}")

    print("\nencoding all samples to H_L bottleneck codes ...")
    H_train = encode_all(model, Z_train, device)
    H_test  = encode_all(model, Z_test,  device)
    print(f"  H_train shape: {H_train.shape}")
    print(f"  H_test  shape: {H_test.shape}")

    np.savez(DATA / f"h_train_val_{VARIANT}.npz",
             h=H_train,
             sample_id=f_tr["sample_id"],
             target_date=f_tr["target_date"],
             label=f_tr["label"])
    np.savez(DATA / f"h_test_{VARIANT}.npz",
             h=H_test,
             sample_id=f_te["sample_id"],
             target_date=f_te["target_date"],
             label=f_te["label"])
    torch.save(model.state_dict(), DATA / f"ae_model_{VARIANT}.pt")
    (DATA / f"ae_training_log_{VARIANT}.json").write_text(json.dumps(log, indent=2))

    print(f"\nsaved:")
    print(f"  {DATA / f'ae_model_{VARIANT}.pt'}")
    print(f"  {DATA / f'h_train_val_{VARIANT}.npz'}")
    print(f"  {DATA / f'h_test_{VARIANT}.npz'}")
    print(f"  {DATA / f'ae_training_log_{VARIANT}.json'}")


if __name__ == "__main__":
    main()
