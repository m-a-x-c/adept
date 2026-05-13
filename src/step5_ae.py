"""ADEPT step 5: Transformer-AE pretraining (baseline + variants + sweep).

Implements §3.4 / Algorithm 2 lines 27-30 of the paper: pretrain a Transformer
encoder-decoder as a joint autoencoder over the per-sample sequence of VIB
latents Z_{i,k} in R^{M x E}, minimising Eq. 10:

    L_AE = (1 / (K * N)) sum_{i,k}  (1 / (2 * M * E)) * || Z_hat - Z ||_F^2

For Bitcoin we have K=1, M=5, E=256. Architectural hyperparams (App. F):
    h = 128, n_head = 16, L = 2, dim_ff = 128, epochs = 100

The paper does NOT specify batch size or learning rate for the AE phase. This
script therefore runs a small lr * batch sweep PER decoder variant, picks the
winner on a chronological 90/10 val carve-out of z_train_val, and refits the
winner on the full train_val for 100 epochs.

----------------------------------------------------------------------
Decoder variants (§3.4 says only "a decoder reconstructs F_hat"):

    baseline       cross-attn decoder + learned dec_queries bank   (this file)
    tied           baseline + tied input/output projection         (step5_ae_tied)
    selfattn       second self-attn stack on H_L, no cross-attn    (step5_ae_selfattn)
    xattn_hquery   cross-attn with queries=memory=H_L              (step5_ae_xattn_hquery)

The baseline class TransformerAE is exported for step 6 to import.

----------------------------------------------------------------------
Sweep settings (per variant):
    epochs (sweep)  = SWEEP_EPOCHS   (default 30; refit uses AE_EPOCHS = 100)
    lr grid         = SWEEP_LRS      (default 1e-3, 1e-4, 1e-5)
    batch grid      = SWEEP_BATCHES  (default 4, 16, 64)
    val split       = last 10% of z_train_val by target_date
    selection       = min val reconstruction loss at the final sweep epoch

Outputs (DATA/):
    ae_model_<variant>.pt
    h_train_val_<variant>.npz, h_test_<variant>.npz
    ae_training_log_<variant>.json     (refit log, 100 epochs)
    ae_sweep_log_<variant>.json        (sweep log, 9 cells x 30 epochs)
    step5_sweep_summary.json           (combined: grid + winners)
    ae_model.pt + h_train_val.npz + h_test.npz + ae_training_log.json
        (= the baseline winner's outputs, so step 6 picks them up unchanged)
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

# ---- shape constants
M_CHUNKS = 5
E_DIM = 256
K_VIEWS = 1

# ---- paper architectural hyperparameters (App. F, Bitcoin)
H_MODEL = 128
N_HEAD = 16
N_LAYERS = 2
DIM_FF = 128

# ---- training hyperparameters
AE_EPOCHS = 100   # paper-specified
AE_LR = 1e-4      # default; overridden per variant by the sweep
AE_BATCH = 4      # default; overridden per variant by the sweep
SEED = 0

# ---- sweep grid (paper-unspecified axes only: lr and batch)
SWEEP_EPOCHS = 30
SWEEP_LRS = (1e-3, 1e-4, 1e-5)
SWEEP_BATCHES = (4, 16, 64)
VAL_FRACTION = 0.10  # chronological tail of z_train_val held out for selection

VARIANT = "baseline"


class TransformerAE(nn.Module):
    """Baseline: cross-attn decoder + learned dec_queries bank, separate output_proj."""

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

        self.dec_queries = nn.Parameter(torch.zeros(1, m_chunks, h))
        nn.init.normal_(self.dec_queries, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=h, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        h0 = self.input_proj(z) + self.pos_enc
        return self.encoder(h0)

    def decode(self, h_enc: torch.Tensor) -> torch.Tensor:
        b = h_enc.size(0)
        queries = self.dec_queries.expand(b, -1, -1)
        h_dec = self.decoder(tgt=queries, memory=h_enc)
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


def encode_all(model: nn.Module, Z: np.ndarray, device: torch.device,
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
    build_fn,
    Z_train: np.ndarray,
    Z_eval: np.ndarray,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = SEED,
    verbose: bool = True,
    label: str = "",
) -> tuple[nn.Module, list[dict]]:
    """Generic train loop: builds a fresh model via `build_fn()`, runs `epochs`
    of Adam over Z_train, evaluates reconstruction loss on Z_eval each epoch.
    Returns (trained_model, per_epoch_log).
    """
    torch.manual_seed(seed)
    model = build_fn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(torch.from_numpy(Z_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    Z_eval_t = torch.from_numpy(Z_eval).to(device)

    log: list[dict] = []
    best_eval = float("inf")
    prev_eval = float("nan")

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[{label}] epochs={epochs}, batch={batch_size}, lr={lr}, "
              f"params={n_params:,}, batches/epoch={len(train_loader)}")
        header = (f"{'epoch':>5} {'time(s)':>8} {'samp/s':>8} {'train_loss':>12} "
                  f"{'eval_loss':>11} {'best_eval':>11} {'delta':>10} "
                  f"{'grad_norm':>10} {'gpu_mb':>8}")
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
        gpu_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                  if device.type == "cuda" else 0.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        log.append({
            "epoch": epoch, "train_loss": avg_train, "eval_loss": eval_loss,
            "best_eval_loss": best_eval, "eval_delta": delta,
            "grad_norm": avg_grad_norm, "lr": lr,
            "samples_per_sec": samples_per_sec, "gpu_peak_mb": gpu_mb,
            "time_sec": elapsed,
        })
        if verbose:
            print(f"{epoch:>5d} {elapsed:>8.2f} {samples_per_sec:>8.1f} "
                  f"{avg_train:>12.6f} {eval_loss:>11.6f} {best_eval:>11.6f} "
                  f"{delta:>+10.2e} {avg_grad_norm:>10.4f} {gpu_mb:>8.1f}", flush=True)

    return model, log


# ----------------------------------------------------------------------------
# Variant registry (imported lazily so this file still works standalone)
# ----------------------------------------------------------------------------

def _variant_registry() -> dict:
    import step5_ae_tied
    import step5_ae_selfattn
    import step5_ae_xattn_hquery
    return {
        "baseline":     build_model,
        "tied":         step5_ae_tied.build_model,
        "selfattn":     step5_ae_selfattn.build_model,
        "xattn_hquery": step5_ae_xattn_hquery.build_model,
    }


# ----------------------------------------------------------------------------
# Sweep + refit driver
# ----------------------------------------------------------------------------

def _chronological_split(f_tr: np.lib.npyio.NpzFile, val_fraction: float
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort z_train_val by target_date and slice off the last `val_fraction`
    as the validation set. Returns (train_idx, val_idx, sorted_dates)."""
    target_date = f_tr["target_date"].astype(str)
    order = np.argsort(target_date, kind="stable")
    n = len(order)
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val
    train_idx = order[:n_train]
    val_idx = order[n_train:]
    return train_idx, val_idx, target_date[order]


def _sweep_variant(name: str, build_fn,
                   Z_tr_sweep: np.ndarray, Z_val: np.ndarray,
                   device: torch.device) -> tuple[dict, list[dict]]:
    """Run the (lr x batch) grid for one variant at SWEEP_EPOCHS. Returns
    (winner_dict, list_of_cell_results)."""
    cells = []
    print()
    print("#" * 78)
    print(f"# SWEEP  variant={name}   ({len(SWEEP_LRS) * len(SWEEP_BATCHES)} cells)")
    print("#" * 78)
    for lr in SWEEP_LRS:
        for batch in SWEEP_BATCHES:
            label = f"sweep/{name}/lr={lr:.0e}/bs={batch}"
            t0 = time.time()
            _, log = train_ae(
                build_fn, Z_tr_sweep, Z_val, device,
                epochs=SWEEP_EPOCHS, batch_size=batch, lr=lr, seed=SEED,
                verbose=True, label=label,
            )
            dt = time.time() - t0
            cells.append({
                "variant": name, "lr": lr, "batch": batch,
                "final_train_loss": log[-1]["train_loss"],
                "final_val_loss":   log[-1]["eval_loss"],
                "best_val_loss":    log[-1]["best_eval_loss"],
                "sweep_seconds":    dt,
            })
            print(f"  -> [{label}] final_val={log[-1]['eval_loss']:.6f}  "
                  f"best_val={log[-1]['best_eval_loss']:.6f}  ({dt:.1f}s)")

    winner = min(cells, key=lambda c: c["final_val_loss"])
    print()
    print(f"[{name}] WINNER  lr={winner['lr']:.0e}  batch={winner['batch']}  "
          f"final_val_loss={winner['final_val_loss']:.6f}")
    return winner, cells


def _refit_and_save(name: str, build_fn,
                    Z_train_all: np.ndarray, Z_test: np.ndarray,
                    f_tr: np.lib.npyio.NpzFile, f_te: np.lib.npyio.NpzFile,
                    device: torch.device,
                    lr: float, batch: int) -> dict:
    """Refit the winning (lr, batch) on the full train_val for AE_EPOCHS and
    save model + bottleneck codes + training log under <variant>-suffixed names.
    Returns a summary dict."""
    print()
    print("#" * 78)
    print(f"# REFIT  variant={name}   lr={lr:.0e}  batch={batch}  epochs={AE_EPOCHS}")
    print("#" * 78)
    t0 = time.time()
    model, log = train_ae(
        build_fn, Z_train_all, Z_test, device,
        epochs=AE_EPOCHS, batch_size=batch, lr=lr, seed=SEED,
        verbose=True, label=f"refit/{name}",
    )
    elapsed = time.time() - t0

    print("\nencoding all samples to H_L bottleneck codes ...")
    H_train = encode_all(model, Z_train_all, device)
    H_test  = encode_all(model, Z_test,      device)
    print(f"  H_train: {H_train.shape}    H_test: {H_test.shape}")

    np.savez(DATA / f"h_train_val_{name}.npz",
             h=H_train, sample_id=f_tr["sample_id"],
             target_date=f_tr["target_date"], label=f_tr["label"])
    np.savez(DATA / f"h_test_{name}.npz",
             h=H_test, sample_id=f_te["sample_id"],
             target_date=f_te["target_date"], label=f_te["label"])
    torch.save(model.state_dict(), DATA / f"ae_model_{name}.pt")
    (DATA / f"ae_training_log_{name}.json").write_text(json.dumps(log, indent=2))

    # The baseline winner is also written under the un-suffixed names so step 6
    # picks it up via its existing `torch.load(DATA / "ae_model.pt")` call.
    if name == "baseline":
        np.savez(DATA / "h_train_val.npz",
                 h=H_train, sample_id=f_tr["sample_id"],
                 target_date=f_tr["target_date"], label=f_tr["label"])
        np.savez(DATA / "h_test.npz",
                 h=H_test, sample_id=f_te["sample_id"],
                 target_date=f_te["target_date"], label=f_te["label"])
        torch.save(model.state_dict(), DATA / "ae_model.pt")
        (DATA / "ae_training_log.json").write_text(json.dumps(log, indent=2))

    return {
        "variant": name, "lr": lr, "batch": batch,
        "epochs": AE_EPOCHS,
        "final_train_loss": log[-1]["train_loss"],
        "final_test_loss":  log[-1]["eval_loss"],
        "best_test_loss":   log[-1]["best_eval_loss"],
        "refit_seconds":    elapsed,
    }


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA {torch.version.cuda}, torch {torch.__version__})")

    # ---- data
    f_tr = np.load(DATA / "z_train_val.npz", allow_pickle=True)
    f_te = np.load(DATA / "z_test.npz",      allow_pickle=True)
    Z_train_all = f_tr["z"].astype(np.float32)
    Z_test      = f_te["z"].astype(np.float32)
    assert Z_train_all.shape[1:] == (M_CHUNKS, E_DIM)
    assert Z_test.shape[1:]      == (M_CHUNKS, E_DIM)
    print(f"Z_train_val: {Z_train_all.shape}    Z_test: {Z_test.shape}")

    train_idx, val_idx, sorted_dates = _chronological_split(f_tr, VAL_FRACTION)
    Z_tr_sweep = Z_train_all[train_idx]
    Z_val      = Z_train_all[val_idx]
    print(f"chronological split: train={len(train_idx)} ({sorted_dates[0]} .. "
          f"{sorted_dates[len(train_idx)-1]})   "
          f"val={len(val_idx)} ({sorted_dates[len(train_idx)]} .. {sorted_dates[-1]})")

    variants = _variant_registry()
    print(f"\nvariants to sweep: {list(variants.keys())}")
    print(f"grid: lrs={SWEEP_LRS}   batches={SWEEP_BATCHES}   "
          f"sweep_epochs={SWEEP_EPOCHS}   refit_epochs={AE_EPOCHS}")

    summary: dict = {
        "sweep_grid": {
            "lrs": list(SWEEP_LRS),
            "batches": list(SWEEP_BATCHES),
            "sweep_epochs": SWEEP_EPOCHS,
            "refit_epochs": AE_EPOCHS,
            "val_fraction": VAL_FRACTION,
            "n_train_sweep": int(len(train_idx)),
            "n_val_sweep":   int(len(val_idx)),
        },
        "variants": {},
    }

    overall_t0 = time.time()
    for name, build_fn in variants.items():
        winner, cells = _sweep_variant(name, build_fn, Z_tr_sweep, Z_val, device)
        (DATA / f"ae_sweep_log_{name}.json").write_text(json.dumps(cells, indent=2))

        refit = _refit_and_save(name, build_fn, Z_train_all, Z_test, f_tr, f_te,
                                device, lr=winner["lr"], batch=winner["batch"])

        summary["variants"][name] = {
            "sweep_cells": cells,
            "winner":      {"lr": winner["lr"], "batch": winner["batch"],
                            "final_val_loss": winner["final_val_loss"]},
            "refit":       refit,
        }

    (DATA / "step5_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    total = time.time() - overall_t0

    print()
    print("=" * 78)
    print(f"all variants done in {total/60:.1f} min")
    print("=" * 78)
    print(f"{'variant':<14} {'best_lr':>9} {'best_batch':>10} "
          f"{'val(sweep)':>11} {'test(refit)':>12} {'best_test':>11}")
    for name, v in summary["variants"].items():
        w = v["winner"]; r = v["refit"]
        print(f"{name:<14} {w['lr']:>9.0e} {w['batch']:>10d} "
              f"{w['final_val_loss']:>11.6f} {r['final_test_loss']:>12.6f} "
              f"{r['best_test_loss']:>11.6f}")
    print()
    print(f"saved sweep summary: {DATA / 'step5_sweep_summary.json'}")
    print(f"step 6 will load {DATA / 'ae_model.pt'} = baseline-variant winner")


if __name__ == "__main__":
    main()
