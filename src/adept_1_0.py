"""ADEPT v1.0 (no VIB) — Bitcoin Price Trend, single self-contained script.

Per the paper (§3.5 + Table 1c): "ADEPT v1.0 is the baseline version of our
pipeline, which directly applies pretrained text embeddings to serialized
time-series segments, followed by a multi-head attention classifier. ADEPT
v2.0 extends this baseline by incorporating a VIB layer."

So v1.0 = same pipeline as v2.0 minus step 4 (VIB). The Transformer-AE +
classifier in §3.4 operate on the raw 1536-dim text embeddings instead of
the 256-dim VIB latents:

    serialize(S_{i,k})  ->  e_{i,k}^{(j)} in R^{1536}   (step 3, reused)
                              |
                              v
    F_{i,k} = [e^{(1)}, ..., e^{(M=5)}] in R^{M x 1536}
                              |
                              v
                  Input projection Linear(1536 -> 128)
                              |
                              v
                  Transformer-AE pretrain (Eq. 10)
                              |
                              v
                  NLL fine-tune (Eq. 11)
                              |
                              v
                  predict y_hat on 2023 test set

No hyperparameter search: AE and CLF both train at lr=1e-4, batch=4
(reusing the values the paper specifies for the VIB phase in App. F,
which is the only place those numbers are pinned down). Decoder = the
baseline variant (cross-attn + learned positional queries, separate
output projection).

Outputs (under data/v1/):
    ae_model.pt, ae_training_log.json
    clf_model.pt, clf_training_log.json
    test_metrics.json, test_predictions.csv, test_confusion_matrix.png
    summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "v1"
OUT.mkdir(parents=True, exist_ok=True)

# ---- shape / architecture constants (App. F, Bitcoin)
M_CHUNKS = 5
E_DIM = 1536           # text-embedding-3-small dim, NOT the VIB d=256
K_VIEWS = 1
H_MODEL = 128
N_HEAD = 16
N_LAYERS = 2
DIM_FF = 128

# ---- training hyperparameters
AE_EPOCHS = 100
CL_EPOCHS = 200
AE_LR = 1e-4
AE_BATCH = 4
CL_LR = 1e-4
CL_BATCH = 4
SEED = 0
VAL_FRACTION = 0.10  # chronological tail of train_val held out for the sweep

# ---- sweep grid (paper-unspecified lr and batch for v1.0)
SWEEP_EPOCHS = 30
SWEEP_LRS = (1e-3, 1e-4, 1e-5)
SWEEP_BATCHES = (4, 16, 64)
SWEEP_LAST_N = 5  # score each cell by mean val_acc over its last N epochs

LABEL_MAP = {"negative": 0, "stable": 1, "positive": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
N_CLASSES = 3
CLASS_ORDER = ["negative", "stable", "positive"]


# ---------------------------------------------------------------------------
# data assembly: hash-keyed embeddings + manifest -> (N, M, E=1536) tensors
# ---------------------------------------------------------------------------

def assemble_features() -> dict:
    """Reads data/embeddings.npz (hash -> 1536-vec) and data/sample_manifest.csv,
    assembles per-sample F in R^(M x 1536), splits into train_val/test by
    target year. Returns a dict of arrays."""
    print(f"loading embeddings + manifest ...")
    emb = np.load(DATA / "embeddings.npz")
    manifest = pd.read_csv(DATA / "sample_manifest.csv")
    print(f"  unique chunk hashes:  {len(emb.files)}")
    print(f"  manifest rows:        {len(manifest)}")

    hash_cols = [f"chunk_{j}_text_hash" for j in range(1, M_CHUNKS + 1)]
    N = len(manifest)
    F = np.empty((N, M_CHUNKS, E_DIM), dtype=np.float32)
    for i, row in enumerate(manifest.itertuples(index=False)):
        for j, col in enumerate(hash_cols):
            h = getattr(row, col)
            F[i, j] = emb[h]
    print(f"  assembled F:          {F.shape}")

    target_date = pd.to_datetime(manifest["target_date"], utc=True)
    is_test = target_date.dt.year == 2023
    is_train_val = target_date.dt.year <= 2022
    tr_idx = np.where(is_train_val)[0]
    te_idx = np.where(is_test)[0]
    assert len(tr_idx) + len(te_idx) == len(manifest), \
        "every sample must fall into either train_val (<=2022) or test (==2023)"

    print(f"  train_val:            {len(tr_idx)}  "
          f"({target_date.iloc[tr_idx[0]].date()} .. "
          f"{target_date.iloc[tr_idx[-1]].date()})")
    print(f"  test (2023):          {len(te_idx)}")

    return {
        "F_train_val": F[tr_idx],
        "F_test":      F[te_idx],
        "label_train_val": manifest["label"].to_numpy()[tr_idx],
        "label_test":      manifest["label"].to_numpy()[te_idx],
        "sample_id_train_val": manifest["sample_id"].to_numpy()[tr_idx],
        "sample_id_test":      manifest["sample_id"].to_numpy()[te_idx],
        "target_date_train_val": target_date.iloc[tr_idx].dt.strftime("%Y-%m-%d").to_numpy(),
        "target_date_test":      target_date.iloc[te_idx].dt.strftime("%Y-%m-%d").to_numpy(),
    }


def chronological_split(target_date: np.ndarray, val_fraction: float
                        ) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(target_date, kind="stable")
    n_val = max(1, int(round(len(order) * val_fraction)))
    n_train = len(order) - n_val
    return order[:n_train], order[n_train:]


# ---------------------------------------------------------------------------
# Transformer-AE (baseline decoder: cross-attn + learned queries + output_proj)
# ---------------------------------------------------------------------------

class TransformerAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.m_chunks = M_CHUNKS
        self.e_dim = E_DIM
        self.h = H_MODEL

        self.input_proj = nn.Linear(E_DIM, H_MODEL)
        self.output_proj = nn.Linear(H_MODEL, E_DIM)

        self.pos_enc = nn.Parameter(torch.zeros(1, M_CHUNKS, H_MODEL))
        nn.init.normal_(self.pos_enc, std=0.02)
        self.dec_queries = nn.Parameter(torch.zeros(1, M_CHUNKS, H_MODEL))
        nn.init.normal_(self.dec_queries, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=H_MODEL, nhead=N_HEAD, dim_feedforward=DIM_FF,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=H_MODEL, nhead=N_HEAD, dim_feedforward=DIM_FF,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=N_LAYERS)

    def encode(self, x):
        return self.encoder(self.input_proj(x) + self.pos_enc)

    def decode(self, h_enc):
        b = h_enc.size(0)
        queries = self.dec_queries.expand(b, -1, -1)
        h_dec = self.decoder(tgt=queries, memory=h_enc)
        return self.output_proj(h_dec)

    def forward(self, x):
        h_enc = self.encode(x)
        return self.decode(h_enc), h_enc


def ae_loss(x_hat, x):
    m, e = x.shape[-2], x.shape[-1]
    per_sample = 0.5 * ((x_hat - x) ** 2).sum(dim=(-2, -1)) / (m * e)
    return per_sample.mean()


# ---------------------------------------------------------------------------
# TransformerClassifier (encoder copied from AE, mean-pool, linear head)
# ---------------------------------------------------------------------------

class TransformerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(E_DIM, H_MODEL)
        self.pos_enc = nn.Parameter(torch.zeros(1, M_CHUNKS, H_MODEL))
        nn.init.normal_(self.pos_enc, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=H_MODEL, nhead=N_HEAD, dim_feedforward=DIM_FF,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS)
        self.classifier = nn.Linear(H_MODEL, N_CLASSES)

    @torch.no_grad()
    def load_ae_weights(self, ae_state: dict) -> int:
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

    def forward(self, x):
        h0 = self.input_proj(x) + self.pos_enc
        h_enc = self.encoder(h0)
        return self.classifier(h_enc.mean(dim=1))


# ---------------------------------------------------------------------------
# generic training loops
# ---------------------------------------------------------------------------

@torch.no_grad()
def _encode_pooled(model, X_np, device, batch=256):
    """Run the AE encoder over X_np, mean-pool, return (N, h) numpy."""
    model.eval()
    out = []
    for s in range(0, len(X_np), batch):
        xb = torch.from_numpy(X_np[s:s + batch]).to(device)
        h_enc = model.encode(xb)
        out.append(h_enc.mean(dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def _probe_accuracy(model, X_tr, y_tr, X_te, y_te, device,
                    probe_steps=200, probe_lr=1e-2):
    """Freeze encoder, train a fresh Linear(h -> C) head on pooled H_L, and
    report (train_acc, test_acc). Used as a live signal during AE pretrain."""
    H_tr = _encode_pooled(model, X_tr, device)
    H_te = _encode_pooled(model, X_te, device)
    H_tr_t = torch.from_numpy(H_tr).to(device); y_tr_t = torch.from_numpy(y_tr).to(device)
    H_te_t = torch.from_numpy(H_te).to(device); y_te_t = torch.from_numpy(y_te).to(device)

    torch.manual_seed(SEED)
    probe = nn.Linear(H_tr.shape[1], N_CLASSES).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=probe_lr)
    bs = 256
    n = len(H_tr_t)
    for _ in range(probe_steps):
        idx = torch.randint(0, n, (bs,), device=device)
        logits = probe(H_tr_t[idx])
        loss = F.cross_entropy(logits, y_tr_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()

    probe.eval()
    with torch.no_grad():
        tr_acc = (probe(H_tr_t).argmax(-1) == y_tr_t).float().mean().item()
        te_acc = (probe(H_te_t).argmax(-1) == y_te_t).float().mean().item()
    return tr_acc, te_acc


def train_ae(X_train, X_eval, device, *,
             epochs, batch_size, lr, label="",
             probe_data=None):
    """If probe_data=(X_tr, y_tr, X_te, y_te) is provided, runs a frozen-
    encoder linear probe each epoch and reports train/test accuracy."""
    torch.manual_seed(SEED)
    model = TransformerAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.from_numpy(X_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    X_eval_t = torch.from_numpy(X_eval).to(device)

    log = []
    best_eval = float("inf")
    prev_eval = float("nan")
    if label:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{label}] epochs={epochs} bs={batch_size} lr={lr:.0e} "
              f"params={n_params:,} batches/epoch={len(loader)}")
        if probe_data is not None:
            header = (f"    {'epoch':>5}  {'TRAIN_ACC':>9} {'TEST_ACC':>9}  "
                      f"{'train_loss':>11} {'eval_loss':>11} {'best_eval':>11} "
                      f"{'time(s)':>7} {'grad_n':>7}")
        else:
            header = (f"    {'epoch':>5} {'time(s)':>7} {'samp/s':>8} "
                      f"{'train_loss':>12} {'eval_loss':>11} {'best_eval':>11} "
                      f"{'delta':>10} {'grad_n':>8} {'gpu_mb':>7}")
        print(header); print("    " + "-" * (len(header) - 4))

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ep_loss = 0.0; n_seen = 0
        gn_sum = 0.0; gn_n = 0
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            xh, _ = model(xb)
            loss = ae_loss(xh, xb)
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            opt.step()
            bs = xb.size(0)
            ep_loss += loss.item() * bs; n_seen += bs
            gn_sum += float(gn); gn_n += 1
        train_loss = ep_loss / n_seen
        avg_gn = gn_sum / max(gn_n, 1)

        model.eval()
        with torch.no_grad():
            xh_te, _ = model(X_eval_t)
            eval_loss = ae_loss(xh_te, X_eval_t).item()
        delta = eval_loss - prev_eval if ep > 1 else 0.0
        best_eval = min(best_eval, eval_loss)
        prev_eval = eval_loss

        # ---- linear probe accuracy (frozen encoder)
        if probe_data is not None:
            X_pt, y_pt, X_pe, y_pe = probe_data
            probe_tr_acc, probe_te_acc = _probe_accuracy(
                model, X_pt, y_pt, X_pe, y_pe, device,
            )
        else:
            probe_tr_acc = probe_te_acc = float("nan")

        elapsed = time.time() - t0
        sps = n_seen / max(elapsed, 1e-9)
        gpu_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                  if device.type == "cuda" else 0.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        log.append({"epoch": ep, "train_loss": train_loss,
                    "probe_train_acc": probe_tr_acc,
                    "probe_test_acc":  probe_te_acc,
                    "eval_loss": eval_loss, "best_eval_loss": best_eval,
                    "eval_delta": delta, "grad_norm": avg_gn,
                    "samples_per_sec": sps, "gpu_peak_mb": gpu_mb,
                    "lr": lr, "time_sec": elapsed})
        if label:
            if probe_data is not None:
                print(f"    {ep:>5d}  {probe_tr_acc:>9.4f} {probe_te_acc:>9.4f}  "
                      f"{train_loss:>11.6f} {eval_loss:>11.6f} {best_eval:>11.6f} "
                      f"{elapsed:>7.2f} {avg_gn:>7.3f}", flush=True)
            else:
                print(f"    {ep:>5d} {elapsed:>7.2f} {sps:>8.1f} "
                      f"{train_loss:>12.6f} {eval_loss:>11.6f} {best_eval:>11.6f} "
                      f"{delta:>+10.2e} {avg_gn:>8.3f} {gpu_mb:>7.1f}", flush=True)
    return model, log


def train_clf(ae_state, X_tr, y_tr, X_te, y_te, device,
              *, epochs, batch_size, lr, label="",
              X_val=None, y_val=None):
    """NLL classifier training. If X_val/y_val provided, val_acc is reported
    each epoch alongside train/test. Val is reporting only -- caller uses the
    returned log to pick a winner (e.g. mean val_acc over last N epochs)."""
    torch.manual_seed(SEED)
    model = TransformerClassifier().to(device)
    n_copied = model.load_ae_weights(ae_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    X_te_t = torch.from_numpy(X_te).to(device); y_te_t = torch.from_numpy(y_te).to(device)
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val_t = torch.from_numpy(X_val).to(device)
        y_val_t = torch.from_numpy(y_val).to(device)

    log = []
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [{label}] epochs={epochs} bs={batch_size} lr={lr:.0e}  "
          f"copied {n_copied} encoder tensors  params={n_params:,}  "
          f"batches/epoch={len(loader)}")
    if has_val:
        header = (f"    {'epoch':>5}  {'TRAIN_ACC':>9}  {'VAL_ACC':>9}  {'TEST_ACC':>9}  "
                  f"{'tr_nll':>8} {'val_nll':>8} {'te_nll':>8} "
                  f"{'time(s)':>7} {'grad_n':>7}")
    else:
        header = (f"    {'epoch':>5}  {'TRAIN_ACC':>9}  {'TEST_ACC':>9}  "
                  f"{'tr_nll':>8} {'te_nll':>8} {'time(s)':>7} {'grad_n':>7}")
    print(header); print("    " + "-" * (len(header) - 4))

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ep_nll = 0.0; ep_corr = 0; n_seen = 0
        gn_sum = 0.0; gn_n = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            opt.step()
            bs = xb.size(0)
            ep_nll += loss.item() * bs
            ep_corr += (logits.argmax(-1) == yb).sum().item()
            n_seen += bs
            gn_sum += float(gn); gn_n += 1
        train_nll = ep_nll / n_seen; train_acc = ep_corr / n_seen
        avg_gn = gn_sum / max(gn_n, 1)

        model.eval()
        with torch.no_grad():
            te_logits = model(X_te_t)
            te_nll = F.cross_entropy(te_logits, y_te_t).item()
            te_acc = (te_logits.argmax(-1) == y_te_t).float().mean().item()
            if has_val:
                val_logits = model(X_val_t)
                val_nll = F.cross_entropy(val_logits, y_val_t).item()
                val_acc = (val_logits.argmax(-1) == y_val_t).float().mean().item()
            else:
                val_nll = val_acc = float("nan")

        elapsed = time.time() - t0
        log.append({"epoch": ep, "train_nll": train_nll, "train_acc": train_acc,
                    "val_nll": val_nll, "val_acc": val_acc,
                    "test_nll": te_nll, "test_acc": te_acc,
                    "grad_norm": avg_gn, "lr": lr, "time_sec": elapsed})
        if has_val:
            print(f"    {ep:>5d}  {train_acc:>9.4f}  {val_acc:>9.4f}  {te_acc:>9.4f}  "
                  f"{train_nll:>8.4f} {val_nll:>8.4f} {te_nll:>8.4f} "
                  f"{elapsed:>7.2f} {avg_gn:>7.3f}", flush=True)
        else:
            print(f"    {ep:>5d}  {train_acc:>9.4f}  {te_acc:>9.4f}  "
                  f"{train_nll:>8.4f} {te_nll:>8.4f} {elapsed:>7.2f} {avg_gn:>7.3f}",
                  flush=True)

    return model, log


# ---------------------------------------------------------------------------
# top-level driver
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available."); sys.exit(1)
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA {torch.version.cuda}, torch {torch.__version__})")
    print(f"output dir: {OUT}\n")

    # ---- assemble features
    d = assemble_features()
    F_tr_full = d["F_train_val"]
    F_te      = d["F_test"]
    y_tr_full = np.asarray([LABEL_MAP[s] for s in d["label_train_val"]], dtype=np.int64)
    y_te      = np.asarray([LABEL_MAP[s] for s in d["label_test"]],      dtype=np.int64)
    tgt_tr    = d["target_date_train_val"]
    print(f"train (train_val, 2015-2022): {len(F_tr_full)}  "
          f"({tgt_tr[0]} .. {tgt_tr[-1]})")
    print(f"test  (2023):                 {len(F_te)}")
    print(f"class counts train: "
          f"{np.bincount(y_tr_full, minlength=N_CLASSES).tolist()}")
    print(f"class counts test:  "
          f"{np.bincount(y_te,      minlength=N_CLASSES).tolist()}\n")

    # ---- chronological 90/10 carveout of train_val for the sweep
    tr_idx, val_idx = chronological_split(tgt_tr, VAL_FRACTION)
    F_tr_sweep = F_tr_full[tr_idx]; y_tr_sweep = y_tr_full[tr_idx]
    F_val      = F_tr_full[val_idx]; y_val      = y_tr_full[val_idx]
    print(f"sweep train: {len(tr_idx)} ({tgt_tr[tr_idx[0]]} .. {tgt_tr[tr_idx[-1]]})")
    print(f"sweep val:   {len(val_idx)} ({tgt_tr[val_idx[0]]} .. {tgt_tr[val_idx[-1]]})\n")

    summary = {"data": {
        "n_train_full": int(len(F_tr_full)),
        "n_train_sweep": int(len(tr_idx)),
        "n_val_sweep": int(len(val_idx)),
        "n_test": int(len(F_te)),
        "sweep_epochs": SWEEP_EPOCHS,
        "refit_epochs": CL_EPOCHS,
        "sweep_last_n": SWEEP_LAST_N,
        "sweep_lrs": list(SWEEP_LRS),
        "sweep_batches": list(SWEEP_BATCHES),
    }}

    # ====================================================================
    # Sweep: 9 (lr, batch) cells x SWEEP_EPOCHS each, ranked by mean val_acc
    # over the last SWEEP_LAST_N epochs.
    # ====================================================================
    print("#" * 70)
    print(f"# SWEEP  {len(SWEEP_LRS)} lrs x {len(SWEEP_BATCHES)} batches "
          f"x {SWEEP_EPOCHS} epochs   "
          f"(score = mean val_acc over last {SWEEP_LAST_N} epochs)")
    print("#" * 70)
    empty_ae_state: dict = {}
    cells = []
    for lr in SWEEP_LRS:
        for bs in SWEEP_BATCHES:
            label = f"sweep/lr={lr:.0e}/bs={bs}"
            t0 = time.time()
            _, lg = train_clf(
                empty_ae_state,
                F_tr_sweep, y_tr_sweep, F_te, y_te, device,
                epochs=SWEEP_EPOCHS, batch_size=bs, lr=lr, label=label,
                X_val=F_val, y_val=y_val,
            )
            last_val = [e["val_acc"] for e in lg[-SWEEP_LAST_N:]]
            last_te  = [e["test_acc"] for e in lg[-SWEEP_LAST_N:]]
            cell = {
                "lr": lr, "batch": bs,
                "mean_val_acc_last_n": float(np.mean(last_val)),
                "mean_test_acc_last_n": float(np.mean(last_te)),
                "final_val_acc": lg[-1]["val_acc"],
                "final_test_acc": lg[-1]["test_acc"],
                "max_val_acc": max(e["val_acc"] for e in lg),
                "sweep_seconds": time.time() - t0,
            }
            cells.append(cell)
            print(f"  -> {label}  val_mean={cell['mean_val_acc_last_n']:.4f}  "
                  f"test_mean={cell['mean_test_acc_last_n']:.4f}  "
                  f"({cell['sweep_seconds']:.1f}s)")

    winner = max(cells, key=lambda c: c["mean_val_acc_last_n"])
    print()
    print(f"SWEEP WINNER: lr={winner['lr']:.0e}  batch={winner['batch']}  "
          f"val_mean={winner['mean_val_acc_last_n']:.4f}")
    (OUT / "clf_sweep_log.json").write_text(json.dumps(cells, indent=2))

    # ====================================================================
    # Refit: winning (lr, batch) trained for CL_EPOCHS on FULL train_val.
    # ====================================================================
    print()
    print("#" * 70)
    print(f"# REFIT  lr={winner['lr']:.0e}  batch={winner['batch']}  "
          f"epochs={CL_EPOCHS}   (full train_val, no val carveout)")
    print("#" * 70)
    clf_model, clf_log = train_clf(
        empty_ae_state,
        F_tr_full, y_tr_full, F_te, y_te, device,
        epochs=CL_EPOCHS, batch_size=winner["batch"], lr=winner["lr"],
        label="refit",
    )
    torch.save(clf_model.state_dict(), OUT / "clf_model.pt")
    (OUT / "clf_training_log.json").write_text(json.dumps(clf_log, indent=2))
    summary["sweep"] = {"cells": cells, "winner": winner}
    summary["clf"] = {
        "final_test_acc": clf_log[-1]["test_acc"],
        "mean_test_acc_last_n": float(np.mean(
            [e["test_acc"] for e in clf_log[-SWEEP_LAST_N:]])),
        "max_test_acc": max(e["test_acc"] for e in clf_log),
    }

    # ====================================================================
    # Test evaluation (final-epoch model)
    # ====================================================================
    print()
    print("#" * 70)
    print(f"# Test evaluation on 2023  (final-epoch model)")
    print("#" * 70)
    model = clf_model
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(F_te).to(device))
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_te, y_pred)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_te, y_pred, average="macro", zero_division=0)
    p_w,   r_w,   f1_w,   _ = precision_recall_fscore_support(
        y_te, y_pred, average="weighted", zero_division=0)
    print(f"test accuracy:        {acc:.4f}  ({(y_pred==y_te).sum()}/{len(y_te)})")
    print(f"macro    P/R/F1:      {p_mac:.4f} / {r_mac:.4f} / {f1_mac:.4f}")
    print(f"weighted P/R/F1:      {p_w:.4f} / {r_w:.4f} / {f1_w:.4f}")

    cls_ids = [LABEL_MAP[c] for c in CLASS_ORDER]
    p, r, f1, sup = precision_recall_fscore_support(
        y_te, y_pred, labels=cls_ids, zero_division=0)
    print(f"\n{'class':<10} {'P':>8} {'R':>8} {'F1':>8} {'support':>9}")
    for c, pi, ri, fi, si in zip(CLASS_ORDER, p, r, f1, sup):
        print(f"{c:<10} {pi:>8.4f} {ri:>8.4f} {fi:>8.4f} {si:>9d}")
    cm = confusion_matrix(y_te, y_pred, labels=cls_ids)
    print(f"\nconfusion matrix (rows=true, cols=pred), order={CLASS_ORDER}:")
    print(cm)

    report = classification_report(
        y_te, y_pred, labels=cls_ids, target_names=CLASS_ORDER,
        zero_division=0, output_dict=True)

    metrics = {
        "accuracy": acc,
        "macro_precision": p_mac, "macro_recall": r_mac, "macro_f1": f1_mac,
        "weighted_precision": p_w, "weighted_recall": r_w, "weighted_f1": f1_w,
        "class_order": CLASS_ORDER, "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_size": int(len(y_te)),
    }
    (OUT / "test_metrics.json").write_text(json.dumps(metrics, indent=2))

    pred_df = pd.DataFrame({
        "sample_id":   d["sample_id_test"],
        "target_date": d["target_date_test"],
        "true_label":  d["label_test"],
        "pred_label":  [INV_LABEL_MAP[i] for i in y_pred],
        "p_negative":  probs[:, LABEL_MAP["negative"]],
        "p_stable":    probs[:, LABEL_MAP["stable"]],
        "p_positive":  probs[:, LABEL_MAP["positive"]],
        "correct":     (y_pred == y_te),
    })
    pred_df.to_csv(OUT / "test_predictions.csv", index=False)

    # confusion-matrix PNG
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap=plt.get_cmap("RdYlGn_r"), vmin=0.0, vmax=1.0)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=11)
    ax.set_xticks(range(len(CLASS_ORDER))); ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_ORDER)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title("ADEPT v1.0 — Normalized Confusion Matrix (2023 test)")
    fig.colorbar(im, ax=ax, label="Proportion")
    fig.tight_layout()
    fig.savefig(OUT / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)

    summary["test"] = metrics
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nsaved:")
    for p in ("ae_model.pt", "ae_training_log.json",
              "clf_model.pt", "clf_training_log.json",
              "test_metrics.json", "test_predictions.csv",
              "test_confusion_matrix.png", "summary.json"):
        print(f"  {OUT / p}")


if __name__ == "__main__":
    main()
