"""ADEPT step 2: 15-day samples -> 5x3-day chunks -> CSV-like text.

Reads the cleaned table from step1_clean.py and emits a sample manifest
where each row carries the 5 serialized chunk strings (ready for the
text-embedding model) plus a SHA-256 of each chunk for auditability.

Window policy:
  - The 15 rows ending at target day t must be 15 contiguous calendar
    days. (After step1's daily reindex this is automatic for the kept
    rows; multi-day gaps already produced NaNs that warmup-drop removed.)
  - The label must be "truly next day" (label_is_truly_next_day == 1).
  - --no-allow-imputed flag rejects samples whose 15-day window contains
    any imputed flat candle. Default: keep them, expose contains_imputed_day.

Run:
  python src/step2_chunk.py
  python src/step2_chunk.py --no-allow-imputed
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CHANNELS = [
    "open", "high", "low", "close", "volume",
    "rsi_7", "rsi_14",
    "cci_7", "cci_14",
    "sma_50", "ema_50",
    "sma_100", "ema_100",
    "macd", "macd_signal", "macd_hist",
    "bb_mid", "bb_upper", "bb_lower",
    "tr",
    "atr_7", "atr_14",
]
HEADER = "date," + ",".join(CHANNELS)

WINDOW = 15
CHUNK = 3
M = WINDOW // CHUNK  # 5


def serialize_chunk(rows: pd.DataFrame) -> str:
    lines = [HEADER]
    for _, row in rows.iterrows():
        date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        vals = ",".join(f"{row[c]:.6f}" for c in CHANNELS)
        lines.append(f"{date},{vals}")
    return "\n".join(lines)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_samples(df: pd.DataFrame, allow_imputed_single_day_inside_window: bool) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    samples = []
    skipped_gap = 0
    skipped_imputed = 0
    skipped_label = 0

    for end in range(WINDOW - 1, n):
        window = df.iloc[end - WINDOW + 1 : end + 1]
        target = window.iloc[-1]

        deltas = window["date"].diff().dropna().unique()
        if not (len(deltas) == 1 and deltas[0] == pd.Timedelta(days=1)):
            skipped_gap += 1
            continue

        if int(target.get("label_is_truly_next_day", 1)) != 1:
            skipped_label += 1
            continue

        if not allow_imputed_single_day_inside_window:
            if "imputed_ohlcv" in window.columns and window["imputed_ohlcv"].sum() > 0:
                skipped_imputed += 1
                continue

        target_date = pd.Timestamp(target["date"])
        contains_imputed = (
            int(window["imputed_ohlcv"].sum() > 0) if "imputed_ohlcv" in window.columns else 0
        )
        sample = {
            "sample_id": target_date.strftime("%Y%m%d"),
            "input_start_date": pd.Timestamp(window.iloc[0]["date"]),
            "input_end_date":   target_date,
            "target_date":      target_date,
            "label":            target["label"],
            "contains_imputed_day": contains_imputed,
        }
        for j in range(M):
            chunk_rows = window.iloc[j * CHUNK : (j + 1) * CHUNK]
            text = serialize_chunk(chunk_rows)
            sample[f"chunk_{j+1}_text"] = text
            sample[f"chunk_{j+1}_text_hash"] = sha256(text)
        samples.append(sample)

    out = pd.DataFrame(samples)
    out.attrs["skip_counts"] = {
        "skipped_gap": skipped_gap,
        "skipped_imputed_window": skipped_imputed,
        "skipped_no_truly_next_day_label": skipped_label,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-allow-imputed", action="store_true",
                    help="reject samples whose 15-day window contains any imputed flat candle")
    args = ap.parse_args()
    allow_imputed = not args.no_allow_imputed

    df = pd.read_parquet(DATA / "btc_clean_2015_2023.parquet")
    samples = build_samples(df, allow_imputed)

    train = samples[samples["target_date"].dt.year <= 2022].copy()
    test  = samples[samples["target_date"].dt.year == 2023].copy()

    train.to_parquet(DATA / "btc_samples_train_val.parquet", index=False)
    test.to_parquet(DATA / "btc_samples_test.parquet", index=False)

    manifest_cols = (
        ["sample_id", "input_start_date", "input_end_date", "target_date",
         "label", "contains_imputed_day"]
        + [f"chunk_{j+1}_text_hash" for j in range(M)]
    )
    samples[manifest_cols].to_csv(DATA / "sample_manifest.csv", index=False)

    summary = {
        "allow_imputed_single_day_inside_window": allow_imputed,
        "total_samples": len(samples),
        "train_val_samples": len(train),
        "test_samples": len(test),
        "test_class_balance": (
            test["label"].value_counts(normalize=True).round(4).to_dict()
            if len(test) else {}
        ),
        **samples.attrs.get("skip_counts", {}),
    }
    (DATA / "sample_report.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
