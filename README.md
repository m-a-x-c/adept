# ADEPT — Bitcoin reproduction

Reproducing the Bitcoin Price Trend experiment from *"An Automated Data
Engineering Pipeline for Time Series Classification via Text Embeddings"*
(ADEPT — OpenReview 2026 / arXiv:2505.14802).

The goal is to replicate the paper's pipeline while keeping the code
reusable on other coins / time periods that may have dirtier data
(missing days, duplicates, malformed rows).

## Pipeline overview

```
raw CSV  ->  step1_clean.py  ->  cleaned daily table + 14 indicators + label
                                          |
                                          v
                            step2_chunk.py
                                          |
                                          v
                      15-day samples, each split into 5 x 3-day chunks,
                      serialized as CSV-like text, with per-chunk SHA-256
                          |
                          v
                            step3_embed.py
                                          |
                                          v
                      OpenAI text-embedding-3-small (1536-dim) per unique chunk,
                      hash-keyed cache in data/embeddings.npz
                          |
                          v
                            step4_vib.py
                                          |
                                          v
                      Variational Information Bottleneck: per-chunk 1536-d
                      embedding -> stochastic 256-d latent z, trained with
                      cross-entropy + beta*KL to N(0, I). Each chunk inherits
                      its sample's next-day label.
                          |
                          v
                            step5_ae.py
                                          |
                                          v
                      Transformer encoder-decoder autoencoder over per-sample
                      sequences Z in R^(5 x 256). Input proj -> 2-layer
                      encoder (M, h=128) -> 2-layer decoder over M learned
                      queries -> output proj reconstructs Z. MSE loss (Eq. 10),
                      100 epochs.
                          |
                          v
                 (TODO) step6 classification fine-tune, step7 evaluate on 2023.
```

## Source files

### `XBTUSD_1440.csv`
Kraken daily BTC/USD bars, no header, columns:
`timestamp(unix-s,UTC,period-start), open, high, low, close, volume, trades`.
4,457 rows, 2013-10-06 -> 2025-12-31. Step 1 trims to the paper's
2015-01-01 -> 2023-12-31 window.

### `src/step1_clean.py`
Cleans the raw CSV into the final per-day table the rest of the pipeline
consumes. The paper does not prescribe a cleaning recipe, so we use the
robust default below — this is what makes the code reusable on other
datasets:

1. Load CSV, numeric-coerce OHLCV, drop rows with missing date or close.
2. Deduplicate timestamps (last wins; flag survivors with
   `source_duplicate_resolved=1`).
3. Validate OHLCV invariants (positivity; `low <= {open,close} <= high`;
   `volume >= 0`) — drop violators, do not repair.
4. Trim to 2015-01-01 .. 2023-12-31 (paper window).
5. **Reindex to a complete daily UTC calendar.** Gap-aware imputation:
   - 1-day gap -> flat candle `o=h=l=c=prev_close, v=0, imputed_ohlcv=1`.
   - >=2-day gap -> leave NaN; mark `gap_after_this_row=1` on the row
     preceding the gap so step 2 can reject windows that would touch it.
6. Compute the 14 paper-named indicators (causal; past+current only):
   RSI-7, RSI-14, CCI-7, CCI-14, SMA-50, SMA-100, EMA-50, EMA-100,
   MACD (12/26/9 -> `macd`, `macd_signal`, `macd_hist`),
   Bollinger Bands (20/2 sigma -> `bb_mid`, `bb_upper`, `bb_lower`),
   True Range (`tr`), ATR-7, ATR-14.
7. Drop indicator warm-up rows (any NaN/inf in OHLCV or indicators).
8. Build next-day label at +/-1%: `positive` / `negative` / `stable`.
   Also emit `label_is_truly_next_day` (0 if t+1 is not the genuine next
   calendar day, e.g. across a multi-day gap).
9. Drop the final row (no t+1 available).
10. Chronological split: train/val = year <= 2022, test = year == 2023.

**Outputs (under `data/`):**
- `cleaned_btc_ohlcv_indicators.csv` — full cleaned table, human-readable
- `btc_clean_2015_2023.parquet`     — same content, parquet for fast reads
- `btc_train_val.parquet`           — rows with target year <= 2022
- `btc_test.parquet`                — rows with target year == 2023
- `cleaning_report.json`            — audit counts (raw rows, duplicates,
  invalid OHLC drops, missing days, single-day imputations, multi-day
  gaps, warmup drop, final row count, train/test sizes, class balance)

### `src/step2_chunk.py`
Reads the cleaned table and emits **15-day samples** with 5 non-overlapping
3-day chunks each (§3.1 / App. D-F of the paper).

Window policy:
- The 15 rows ending at target day t must be 15 contiguous calendar days
  (1-day delta between every consecutive pair).
- Label must be "truly next day" (`label_is_truly_next_day == 1`).
- `--no-allow-imputed` flag rejects any sample whose 15-day window contains
  an imputed flat candle. Default keeps them and exposes
  `contains_imputed_day` per sample.

Serialization per chunk: CSV-like text with one header line and three data
rows, fixed column order, `YYYY-MM-DD` dates, `.6f` numeric formatting,
no label, no natural-language prompt.

**Outputs (under `data/`):**
- `btc_samples_train_val.parquet` — samples with target year <= 2022;
  columns: `sample_id, input_start_date, input_end_date, target_date,
  label, contains_imputed_day, chunk_{1..5}_text, chunk_{1..5}_text_hash`
- `btc_samples_test.parquet`      — same shape, target year == 2023
- `sample_manifest.csv`           — small auditable manifest (no full
  chunk text, just the hashes)
- `sample_report.json`            — total samples, split sizes, test class
  balance, skip counts (gap / imputed-window / bad-label)

### `src/step3_embed.py`
Embeds every unique 3-day chunk string with OpenAI's
`text-embedding-3-small` (1536-dim), implementing Algorithm 1 line 2 /
Algorithm 2 line 12 of the paper. Reads both sample parquets, dedupes by
chunk SHA-256 hash before calling the API (consecutive 15-day windows slide
3 days per chunk slot, so each unique 3-day window appears in up to 5
samples -- dedupe drops the workload from 15,865 chunk slots to 3,185
unique calls). Calls the API in batches of 100 with exponential backoff
on rate limits.

Resumable: re-running skips hashes already present in the cache.

Requires `OPENAI_API_KEY` in the environment. Cost: ~$0.015 one-time for
the full Bitcoin run (~755k tokens at $0.02 / 1M).

**Outputs (under `data/`):**
- `embeddings.npz` — single npz file, keyed by chunk SHA-256, each value
  a float32 array of shape (1536,)

### `src/plot_raw_tsne.py`
Optional sanity-check plot. Reproduces the left panel of paper Figure 7:
2D t-SNE of the raw 1536-dim OpenAI embeddings (train/val split), colored
by next-day movement class. Useful for confirming the embeddings load
correctly and exhibit the paper's characteristic wavy, class-mixed
trajectories before VIB.

**Output:** `data/raw_tsne_train_val.png`

### `src/step4_vib.py`
Trains a single-view Variational Information Bottleneck on the chunk
embeddings (§3.3 / Algorithm 2 lines 16-25). Bitcoin uses K=1 view, so this
is one encoder + linear classifier head, optimised with the Eq. 9 loss:

    L = E[ -log p(y | z) ]  +  beta * KL[ q(z | e) || N(0, I) ]

- Stochastic encoder: `mu, log_sigma^2 = Linear_2d(e)` (log-sigma^2 clipped
  to [-10, 10]); `z = mu + sigma * eps`, eps ~ N(0, I) (Eqs. 5, 7).
- Classifier: `logits = Linear(z)` (Eq. 8); cross-entropy against the
  sample's next-day label, shared across all 5 chunks of that sample.
- Hyperparameters (App. F): d=256, beta=1e-4, epochs=100, batch=4,
  lr=1e-4, Adam.
- Training set is **chunk-level**: 2,809 samples * 5 chunks = 14,045
  chunk-label pairs (test: 364 * 5 = 1,820).
- After training, every chunk embedding is encoded once with the
  stochastic z (single reparam draw) and reshaped to (N, 5, 256) so step 5
  can ingest per-sample sequences directly.
- Requires CUDA; exits cleanly if torch can't see a GPU.

**Outputs (under `data/`):**
- `vib_model.pt`           — encoder + classifier weights (state_dict)
- `z_train_val.npz`        — `z` shape (2809, 5, 256), plus `sample_id`,
  `target_date`, `label`
- `z_test.npz`             — `z` shape (364, 5, 256), same side arrays
- `vib_training_log.json`  — per-epoch nll / kl / acc / loss / wall time

### `src/plot_vib_tsne.py`
Post-VIB analogue of `plot_raw_tsne.py`: 2D t-SNE of the 256-dim latent z
on the same 14,045 train/val chunk points, colored by next-day class. Run
both scripts to reproduce the left vs right panels of paper Figure 7.

**Output:** `data/vib_tsne_train_val.png`

### `src/step5_ae.py`
Pretrains a Transformer encoder-decoder autoencoder Tψ over the per-sample
VIB-latent sequences `Z_{i,k} in R^(M x E)` (§3.4 / Algorithm 2 lines 27-30).
Bitcoin uses K=1 view, M=5 chunks, E=256.

Architecture:
- Input projection `Linear(E=256 -> h=128)` + learned positional embedding
  added per chunk position.
- Encoder: `nn.TransformerEncoder`, 2 layers, 16 heads, dim_ff=128, GELU,
  pre-LayerNorm; produces `H_L in R^(M x h)`.
- Decoder: `nn.TransformerDecoder`, 2 layers, same width, cross-attending
  to `H_L` from a learned bank of M positional queries — this forces the
  reconstruction path through the (M, h) bottleneck rather than copying Z.
- Output projection `Linear(h -> E)` reconstructs `Z_hat in R^(M x E)`.

Loss is Eq. 10:

    L_AE = (1 / (K*N)) sum_{i,k} (1 / (2*M*E)) * || Z_hat - Z ||^2

For K=1 this reduces to a batch-mean MSE with the `1/(2*M*E)` normaliser.
Hyperparameters (App. F, Bitcoin): h=128, n_head=16, L=2, dim_ff=128,
**100 epochs**, batch=4, lr=1e-4, Adam. ~598k parameters.

Note on **clustering pretraining**: App. F of the paper also references a
"clustering pretraining for 200 epochs" stage for Bitcoin, but neither
§3.4 nor Algorithm 2 define what it optimises or where it fits. We've
deferred that decision to step 6.

Requires CUDA; exits cleanly if torch can't see a GPU. Logging is verbose:
one line per epoch with train/test MSE, delta vs prev epoch, mean grad
norm, throughput, LR, and peak GPU memory.

**Outputs (under `data/`):**
- `ae_model.pt`            — full Tψ state_dict (encoder + decoder + projs)
- `h_train_val.npz`        — `h` shape (2809, 5, 128) bottleneck codes,
  plus `sample_id`, `target_date`, `label`
- `h_test.npz`             — `h` shape (364, 5, 128), same side arrays
- `ae_training_log.json`   — per-epoch train/test loss, grad_norm, lr,
  samples/sec, gpu peak MB, wall time

## Reproducing

```powershell
pip install pandas pyarrow ta openai scikit-learn matplotlib
# Install a CUDA-enabled PyTorch build for step 4 (example: CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121

python src/step1_clean.py
python src/step2_chunk.py             # default: allow imputed days inside windows
# or:
python src/step2_chunk.py --no-allow-imputed
$env:OPENAI_API_KEY = "sk-..."        # if not already set
python src/step3_embed.py
python src/plot_raw_tsne.py           # optional sanity check
python src/step4_vib.py               # requires CUDA GPU
python src/plot_vib_tsne.py           # optional: post-VIB t-SNE
python src/step5_ae.py                # requires CUDA GPU
```

## Current results (XBTUSD 2015-2023)

| Stage                            | Rows  |
|----------------------------------|-------|
| Raw                              | 4,457 |
| After 2015-2023 trim             | 3,287 |
| After indicator warmup drop      | 3,188 |
| After dropping last (no label)   | 3,187 |
| Train/val (<=2022)               | 2,823 |
| Test (2023)                      | 364   |
| 15-day samples (train/val)       | 2,809 |
| 15-day samples (test)            | 364   |

### Label distribution per split

15-day samples by next-day class (±1% threshold from step 1):

| Split                    | N     | negative   | stable     | positive   |
|--------------------------|-------|------------|------------|------------|
| Train (2015–2021)        | 2,444 |  696 (28.5%) |  863 (35.3%) |  885 (36.2%) |
| Val   (2022)             |   365 |  123 (33.7%) |  133 (36.4%) |  109 (29.9%) |
| Train+val (2015–2022)    | 2,809 |  819 (29.2%) |  996 (35.5%) |  994 (35.4%) |
| **Test  (2023)**         |   364 |   77 (21.2%) |  181 (**49.7%**) |  106 (29.1%) |
| All    (2015–2023)       | 3,173 |  896 (28.2%) | 1,177 (37.1%) | 1,100 (34.7%) |

The paper reports "an approximate class balance of 34% positive, 27%
negative, 38% stable" (App. D.3) for the full 2015–2023 span — our
all-years row matches this closely (34.7 / 28.2 / 37.1). The 2023-only
row is "stable"-heavy (49.7%) because BTC traded a narrow range that
year, so the majority-class baseline on test is **49.7%**.

For this particular file all the cleaning audit counters are zero
(0 dupes, 0 invalid rows, 0 gaps in 2015-2023). They will fire on dirtier
datasets — that's the point of keeping the machinery in place.

### Step 4 (VIB) training

Trained 100 epochs on 14,045 chunk-label pairs (batch 4, ~3,512 batches per
epoch, ~16 s/epoch on the local GPU, ~28 min total).

| Epoch | NLL    | KL     | beta*KL  | Train chunk-acc |
|-------|--------|--------|----------|-----------------|
| 1     | 1.1457 |  3.30  | 0.000330 | 35.1%           |
| 25    | 1.0612 | 44.73  | 0.004473 | 42.9%           |
| 50    | 1.0512 | 44.25  | 0.004425 | 43.8%           |
| 75    | 1.0462 | 42.57  | 0.004257 | 44.3%           |
| 100   | 1.0414 | 43.82  | 0.004382 | **45.0%**       |

Loss decreases steadily, KL settles around 44 nats (well clear of the
`beta*KL` -> 0 collapse regime), and chunk-level training accuracy lands
around 45%. This is the per-chunk number from a deliberately
bottle-necked encoder; the paper's headline accuracy is reported at
**sample** level after step 6's chunk-probability fusion, not here.

Class balance for reference: stable 35.5% / positive 35.4% / negative
29.2% in train/val (so the majority-class baseline is ~35.5%).

### Step 5 (Transformer-AE pretrain) training

Pretrained 100 epochs on 2,809 train/val samples of shape (5, 256) (batch 4,
703 batches per epoch, ~25 s/epoch on the local GPU, ~42 min total).
~598k parameters.

| Epoch | Train MSE | Test MSE  | Mean grad norm |
|-------|-----------|-----------|----------------|
| 1     | 0.411822  | 0.391629  | 0.2561         |
| 25    | 0.210807  | 0.200870  | 0.1290         |
| 50    | 0.192956  | 0.185188  | 0.1215         |
| 75    | 0.189203  | 0.181841  | 0.1193         |
| 100   | 0.187351  | 0.180166  | 0.1166         |

Best test MSE was 0.18009 at epoch 97. Train and test curves tracked
each other to within ~0.007 throughout — the AE is reconstructing both
splits about equally well, so the encoder's 256->128 bottleneck is forcing
genuine compression rather than memorising train. The final 10 epochs
moved test MSE by `~5e-5`, so 100 epochs is comfortably past convergence
for this objective. No overfitting signal in pretraining (expected — the
loss is reconstruction, not classification).

## Open questions for the authors

These are details the paper (§3.4, Algorithm 2, App. D/F of both the
arXiv preprint and the OpenReview revision) leaves unspecified for the
Bitcoin Price Trend experiment. Each one currently sits behind an
educated guess in our implementation; an email to the corresponding
author has been drafted to resolve them.

1. **Transformer-AE decoder architecture.** §3.4 says only "stacked
   multi-head self-attention layers encode the sequence into H^(L), then
   a decoder reconstructs F̂." Unspecified:
   - cross-attention decoder vs second self-attention stack on H^(L)
   - decoder inputs: learned positional query bank, H^(L) itself, or
     something else
   - separate output projection h → E or tied to the input projection
   - decoder depth (App. F's `L=2` is ambiguous between encoder-only
     and encoder+decoder)

   We currently maintain four variants ([baseline](src/step5_ae.py),
   [tied output projection](src/step5_ae_tied.py),
   [self-attn mirror](src/step5_ae_selfattn.py),
   [cross-attn with H^(L) queries](src/step5_ae_xattn_hquery.py))
   and pick the winner empirically via a held-out val sweep.

2. **AE pretrain optimizer (η′, B).** App. F gives `E_AE = 100` for
   Bitcoin but no learning rate η′ or batch size B for the L_AE phase.
   We default to `1e-4 / 4` (reusing the VIB values) and sweep
   `lr ∈ {1e-3, 1e-4, 1e-5} × batch ∈ {4, 16, 64}` per variant.

3. **NLL fine-tune optimizer (η″, B).** Same gap for the L_NLL phase.
   With η″ = 1e-4 we observed catastrophic overfit after ~20 epochs
   (train acc → 99%, test acc → ~33%), strongly suggesting a smaller
   value was used. We sweep `lr ∈ {1e-4, 1e-5, 1e-6} × batch ∈ {4, 16, 64}`
   in step 6.

4. **App. F's "clustering pretraining for 200 epochs" wording.** We
   interpret this as the `E_CL` NLL fine-tune phase from Algorithm 2
   (since §3.4 and Algorithm 2 only define VIB / AE / NLL phases and no
   separate clustering objective), but the literal phrasing has caused
   confusion and the email asks the authors to confirm.

## Status

- [x] Step 1 — clean / indicators / labels / split
- [x] Step 2 — windowing / chunking / serialization (with manifest + hashes)
- [x] Step 3 — text embeddings (OpenAI `text-embedding-3-small`, 1536-dim,
  3,185 unique chunks cached)
- [x] Step 4 — VIB training (d=256, beta=1e-4, 100 epochs, batch 4, lr 1e-4);
  latent z saved as (N, 5, 256) tensors for train/val and test
- [x] Step 5 — Transformer autoencoder pretrain (h=128, n_head=16, L=2,
  dim_ff=128, 100 epochs; final test MSE 0.1802, best 0.18009 @ epoch 97);
  bottleneck codes H_L saved as (N, 5, 128) tensors
- [ ] Step 6 — Classification fine-tune. Paper App. F says "clustering
  pretraining for 200 epochs" + NLL fine-tune with chunk-prob fusion
  (Eq. 11), but §3.4 / Algorithm 2 only define the NLL phase; clustering
  is undefined
- [ ] Step 7 — Evaluate on 2023 (accuracy, per-class P/R/F1, confusion
  matrix, t-SNE of raw vs VIB embeddings)
