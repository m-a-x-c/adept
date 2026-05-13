"""ADEPT step 6: NLL classification fine-tune, one classifier per AE variant.

Implements §3.4 / Algorithm 2 lines 31-37 of the paper. For each Transformer-
AE variant produced by step 5 (baseline, tied, selfattn, xattn_hquery), we
load its encoder weights into a TransformerClassifier (mean-pool + linear
head) and fine-tune end-to-end against the next-day label via NLL.

For each variant we sweep (lr, batch) on a chronological 90/10 val carve-out
of z_train_val at SWEEP_EPOCHS (short) epochs per cell, tracking the best
per-epoch val accuracy. The winning (lr, batch) per variant is then refit
fresh for CL_EPOCHS (= 200 per App. F) and the best-val-acc checkpoint
from that refit is the saved classifier.

Grid:
    lr    in {1e-4, 1e-5, 1e-6}      (paper does not specify eta'' for Bitcoin)
    batch in {4, 16, 64}              (paper does not specify B'' for Bitcoin)
    sweep_epochs = 50                 (cheap ranking pass)
    final_epochs = 200                (App. F, Bitcoin -- used only for the winner)

Outputs (DATA/):
    clf_model_<variant>.pt          best-val-acc checkpoint of the refit
    clf_training_log_<variant>.json full per-epoch refit log
    clf_sweep_log_<variant>.json    9-cell sweep summary
    step6_sweep_summary.json        combined: per-variant winners + grid
    clf_model.pt + clf_training_log.json
        (= baseline variant's refit checkpoint, so step 7 keeps working)
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# share architecture constants with step 5
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step5_ae import (  # noqa: E402
    DATA, TransformerAE,
    E_DIM, H_MODEL, N_HEAD, N_LAYERS, DIM_FF, M_CHUNKS,
)

# ---- paper hyperparameters (App. F, Bitcoin)
CL_EPOCHS = 200
SEED = 0

# ---- sweep grid (paper-unspecified lr and batch)
SWEEP_EPOCHS = 50          # cheap ranking pass; winner gets the full 200 below
SWEEP_LRS = (1e-4, 1e-5, 1e-6)
SWEEP_BATCHES = (4, 16, 64)
VAL_FRACTION = 0.10  # last 10% of train_val by target_date

VARIANTS = ("baseline", "tied", "selfattn", "xattn_hquery")

LABEL_MAP = {"negative": 0, "stable": 1, "positive": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
N_CLASSES = 3


class TransformerClassifier(nn.Module):
    """Pretrained Transformer-AE encoder + mean-pool + linear classification head.

    The encoder modules (input_proj, pos_enc, encoder stack) are loaded from
    a step-5 variant checkpoint. AE decoder weights in the checkpoint are
    ignored regardless of which variant produced them.
    """

    def __init__(self, e_dim: int = E_DIM, h: int = H_MODEL, n_head: int = N_HEAD,
                 n_layers: int = N_LAYERS, dim_ff: int = DIM_FF,
                 m_chunks: int = M_CHUNKS, n_classes: int = N_CLASSES):
        super().__init__()
        self.input_proj = nn.Linear(e_dim, h)
        self.pos_enc = nn.Parameter(torch.zeros(1, m_chunks, h))
        nn.init.normal_(self.pos_enc, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.classifier = nn.Linear(h, n_classes)
        self.h = h
        self.m_chunks = m_chunks

    @torch.no_grad()
    def load_ae_weights(self, ae_state: dict) -> int:
        """Copy input_proj, pos_enc, encoder.* tensors from any TransformerAE
        variant state_dict. Decoder/output_proj/dec_queries are ignored.
        """
        own = self.state_dict()
        copied = 0
        for k, v in ae_state.items():
            if k in own and own[k].shape == v.shape and (
                k.startswith("input_proj.") or k == "pos_enc" or k.startswith("encoder.")
            ):
                own[k].copy_(v)
                copied += 1
        self.load_state_dict(own)
        return copied

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, M, E) -> logits: (B, C)."""
        h0 = self.input_proj(z) + self.pos_enc
        h_enc = self.encoder(h0)
        h_bar = h_enc.mean(dim=1)
        return self.classifier(h_bar)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_split(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (Z, y, sample_id, target_date) for the requested split."""
    f = np.load(DATA / f"z_{split}.npz", allow_pickle=True)
    Z = f["z"].astype(np.float32)
    y = np.asarray([LABEL_MAP[s] for s in f["label"]], dtype=np.int64)
    sid = f["sample_id"]
    tgt = f["target_date"].astype(str)
    return Z, y, sid, tgt


def chronological_split(target_date: np.ndarray, val_fraction: float
                        ) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(target_date, kind="stable")
    n = len(order)
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val
    return order[:n_train], order[n_train:]


# ---------------------------------------------------------------------------
# train + eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: TransformerClassifier, Z: torch.Tensor, y: torch.Tensor
             ) -> tuple[float, float]:
    model.eval()
    logits = model(Z)
    nll = F.cross_entropy(logits, y, reduction="mean").item()
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return nll, acc


def train_clf_cell(
    ae_state: dict,
    Z_train: np.ndarray, y_train: np.ndarray,
    Z_val: np.ndarray,   y_val: np.ndarray,
    Z_test: np.ndarray,  y_test: np.ndarray,
    device: torch.device,
    *,
    epochs: int, batch_size: int, lr: float, seed: int = SEED,
    label: str = "",
    keep_best_state: bool = False,
) -> tuple[dict, list[dict], dict | None]:
    """Train one (lr, batch) cell.

    Always tracks per-epoch val accuracy. If keep_best_state=True, also keeps
    a CPU copy of the best-val-acc state_dict so the caller can save it as
    a checkpoint (used in the refit pass). The sweep pass sets it to False
    to save memory + time. Returns (cell_result_dict, per_epoch_log, state).
    """
    torch.manual_seed(seed)
    model = TransformerClassifier().to(device)
    n_copied = model.load_ae_weights(ae_state)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_ds = TensorDataset(torch.from_numpy(Z_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    Z_val_t  = torch.from_numpy(Z_val).to(device)
    y_val_t  = torch.from_numpy(y_val).to(device)
    Z_test_t = torch.from_numpy(Z_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{label}] copied={n_copied} encoder tensors  epochs={epochs}  "
          f"batch={batch_size}  lr={lr}  params={n_params:,}  "
          f"batches/epoch={len(train_loader)}")
    header = (f"{'epoch':>5} {'time(s)':>7} {'tr_nll':>8} {'tr_acc':>7} "
              f"{'val_nll':>8} {'val_acc':>8} {'best_val':>9} "
              f"{'te_nll':>8} {'te_acc':>8} {'gn':>7} {'gpu_mb':>7}")
    bar = "-" * len(header)
    print(bar); print(header); print(bar)

    log: list[dict] = []
    best_val_acc = -1.0
    best_val_epoch = -1
    best_state: dict | None = None
    best_test_at_best_val = 0.0

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        ep_nll = 0.0; ep_correct = 0; n_seen = 0
        gn_sum = 0.0; gn_n = 0
        for z_batch, y_batch in train_loader:
            z_batch = z_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(z_batch)
            loss = F.cross_entropy(logits, y_batch, reduction="mean")
            optimizer.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            optimizer.step()
            bs = z_batch.size(0)
            ep_nll += loss.item() * bs
            ep_correct += (logits.argmax(dim=-1) == y_batch).sum().item()
            n_seen += bs
            gn_sum += float(gn); gn_n += 1

        train_nll = ep_nll / n_seen
        train_acc = ep_correct / n_seen
        val_nll, val_acc = evaluate(model, Z_val_t, y_val_t)
        test_nll, test_acc = evaluate(model, Z_test_t, y_test_t)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            best_test_at_best_val = test_acc
            if keep_best_state:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - ep_t0
        gpu_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                  if device.type == "cuda" else 0.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        log.append({
            "epoch": epoch, "train_nll": train_nll, "train_acc": train_acc,
            "val_nll": val_nll, "val_acc": val_acc,
            "best_val_acc": best_val_acc, "best_val_epoch": best_val_epoch,
            "test_nll": test_nll, "test_acc": test_acc,
            "grad_norm": gn_sum / max(gn_n, 1),
            "lr": lr, "time_sec": elapsed, "gpu_peak_mb": gpu_mb,
        })
        # print every 10th epoch + the first to keep the log readable
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{epoch:>5d} {elapsed:>7.2f} {train_nll:>8.4f} {train_acc:>7.4f} "
                  f"{val_nll:>8.4f} {val_acc:>8.4f} {best_val_acc:>9.4f} "
                  f"{test_nll:>8.4f} {test_acc:>8.4f} "
                  f"{gn_sum / max(gn_n, 1):>7.3f} {gpu_mb:>7.1f}", flush=True)

    cell = {
        "lr": lr, "batch": batch_size,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch,
        "test_acc_at_best_val": best_test_at_best_val,
        "final_val_acc": val_acc,
        "final_test_acc": test_acc,
        "final_train_acc": train_acc,
    }
    return cell, log, best_state


# ---------------------------------------------------------------------------
# per-variant driver
# ---------------------------------------------------------------------------

def run_variant(name: str,
                Z_tr_sweep: np.ndarray, y_tr_sweep: np.ndarray,
                Z_val: np.ndarray,      y_val: np.ndarray,
                Z_test: np.ndarray,     y_test: np.ndarray,
                device: torch.device) -> dict:
    ae_path = DATA / f"ae_model_{name}.pt"
    if not ae_path.exists():
        if name == "baseline" and (DATA / "ae_model.pt").exists():
            ae_path = DATA / "ae_model.pt"
        else:
            raise FileNotFoundError(
                f"missing AE checkpoint for variant '{name}': {ae_path}. "
                f"Run step5_ae.py first to produce it.")
    print()
    print("#" * 78)
    print(f"# VARIANT {name}   AE ckpt: {ae_path.name}   "
          f"sweep: {len(SWEEP_LRS)} lrs x {len(SWEEP_BATCHES)} batches "
          f"x {SWEEP_EPOCHS} epochs;  refit: {CL_EPOCHS} epochs")
    print("#" * 78)
    ae_state = torch.load(ae_path, map_location=device, weights_only=True)

    # ----- sweep pass: 50 epochs each, no state kept
    cells: list[dict] = []
    for lr in SWEEP_LRS:
        for batch in SWEEP_BATCHES:
            label = f"sweep/{name}/lr={lr:.0e}/bs={batch}"
            t0 = time.time()
            cell, _log, _ = train_clf_cell(
                ae_state,
                Z_tr_sweep, y_tr_sweep, Z_val, y_val, Z_test, y_test,
                device, epochs=SWEEP_EPOCHS, batch_size=batch, lr=lr,
                label=label, keep_best_state=False,
            )
            cell["sweep_seconds"] = time.time() - t0
            cells.append(cell)
            print(f"  -> [{label}] best_val_acc={cell['best_val_acc']:.4f} "
                  f"@epoch {cell['best_val_epoch']}   "
                  f"test_at_best_val={cell['test_acc_at_best_val']:.4f}   "
                  f"({cell['sweep_seconds']:.1f}s)")

    winner = max(cells, key=lambda c: c["best_val_acc"])
    print()
    print(f"[{name}] SWEEP WINNER  lr={winner['lr']:.0e}  batch={winner['batch']}  "
          f"best_val_acc={winner['best_val_acc']:.4f} @ epoch "
          f"{winner['best_val_epoch']}  (over {SWEEP_EPOCHS}-epoch sweep)")

    # ----- refit: fresh train at winner's (lr, batch) for the full CL_EPOCHS
    print(f"\n[{name}] REFIT  lr={winner['lr']:.0e}  batch={winner['batch']}  "
          f"epochs={CL_EPOCHS}")
    t0 = time.time()
    refit_cell, refit_log, best_state = train_clf_cell(
        ae_state,
        Z_tr_sweep, y_tr_sweep, Z_val, y_val, Z_test, y_test,
        device, epochs=CL_EPOCHS, batch_size=winner["batch"], lr=winner["lr"],
        label=f"refit/{name}", keep_best_state=True,
    )
    refit_cell["refit_seconds"] = time.time() - t0
    print(f"[{name}] REFIT DONE  best_val_acc={refit_cell['best_val_acc']:.4f} "
          f"@epoch {refit_cell['best_val_epoch']}   "
          f"test_at_best_val={refit_cell['test_acc_at_best_val']:.4f}   "
          f"({refit_cell['refit_seconds']:.1f}s)")

    torch.save(best_state, DATA / f"clf_model_{name}.pt")
    (DATA / f"clf_training_log_{name}.json").write_text(json.dumps(refit_log, indent=2))
    (DATA / f"clf_sweep_log_{name}.json").write_text(json.dumps(cells, indent=2))

    if name == "baseline":
        torch.save(best_state, DATA / "clf_model.pt")
        (DATA / "clf_training_log.json").write_text(json.dumps(refit_log, indent=2))

    return {
        "variant": name,
        "ae_ckpt": ae_path.name,
        "sweep_cells": cells,
        "winner": winner,
        "refit":  refit_cell,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA {torch.version.cuda}, torch {torch.__version__})")

    Z_train_all, y_train_all, _, tgt_train = load_split("train_val")
    Z_test,      y_test,      _, _         = load_split("test")
    assert Z_train_all.shape[1:] == (M_CHUNKS, E_DIM)
    print(f"Z_train_val: {Z_train_all.shape}    "
          f"class counts: {np.bincount(y_train_all, minlength=N_CLASSES).tolist()}")
    print(f"Z_test:      {Z_test.shape}    "
          f"class counts: {np.bincount(y_test, minlength=N_CLASSES).tolist()}")

    train_idx, val_idx = chronological_split(tgt_train, VAL_FRACTION)
    Z_tr_sweep = Z_train_all[train_idx]; y_tr_sweep = y_train_all[train_idx]
    Z_val      = Z_train_all[val_idx];   y_val      = y_train_all[val_idx]
    print(f"chronological split: train={len(train_idx)} ({tgt_train[train_idx[0]]} "
          f".. {tgt_train[train_idx[-1]]})   "
          f"val={len(val_idx)} ({tgt_train[val_idx[0]]} .. {tgt_train[val_idx[-1]]})")
    print(f"\nvariants: {list(VARIANTS)}")
    print(f"sweep grid: lrs={SWEEP_LRS}  batches={SWEEP_BATCHES}  "
          f"epochs={SWEEP_EPOCHS}")
    print(f"refit:      winner per variant at {CL_EPOCHS} epochs")
    n_sweep_runs = len(VARIANTS) * len(SWEEP_LRS) * len(SWEEP_BATCHES)
    total_epochs = n_sweep_runs * SWEEP_EPOCHS + len(VARIANTS) * CL_EPOCHS
    print(f"total cell-epochs: {n_sweep_runs} * {SWEEP_EPOCHS} (sweep) + "
          f"{len(VARIANTS)} * {CL_EPOCHS} (refit) = {total_epochs}")

    summary = {
        "grid": {
            "lrs": list(SWEEP_LRS),
            "batches": list(SWEEP_BATCHES),
            "sweep_epochs": SWEEP_EPOCHS,
            "refit_epochs": CL_EPOCHS,
            "val_fraction": VAL_FRACTION,
            "n_train_sweep": int(len(train_idx)),
            "n_val_sweep":   int(len(val_idx)),
        },
        "variants": {},
    }
    overall_t0 = time.time()
    for name in VARIANTS:
        try:
            summary["variants"][name] = run_variant(
                name, Z_tr_sweep, y_tr_sweep, Z_val, y_val, Z_test, y_test, device,
            )
        except FileNotFoundError as e:
            print(f"  SKIP variant '{name}': {e}")
            summary["variants"][name] = {"skipped": str(e)}

    (DATA / "step6_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    total = time.time() - overall_t0

    print()
    print("=" * 78)
    print(f"all variants done in {total/60:.1f} min")
    print("=" * 78)
    print(f"{'variant':<14} {'best_lr':>9} {'best_batch':>10} "
          f"{'sweep_val':>10} {'refit_val':>10} {'refit_ep':>9} "
          f"{'refit_test':>11}")
    for name in VARIANTS:
        v = summary["variants"].get(name, {})
        if "winner" not in v:
            print(f"{name:<14} (skipped)")
            continue
        w = v["winner"]; r = v["refit"]
        print(f"{name:<14} {w['lr']:>9.0e} {w['batch']:>10d} "
              f"{w['best_val_acc']:>10.4f} {r['best_val_acc']:>10.4f} "
              f"{r['best_val_epoch']:>9d} {r['test_acc_at_best_val']:>11.4f}")
    print()
    print(f"saved: {DATA / 'step6_sweep_summary.json'}")
    print(f"step 7 will load {DATA / 'clf_model.pt'} = baseline-variant winner")


if __name__ == "__main__":
    main()
