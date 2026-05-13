"""ADEPT step 1: clean raw OHLCV -> indicators -> labels -> chronological splits.

One pipeline (the paper does not prescribe a cleaning recipe; we use the
robust default so this code is reusable on other datasets):

  1. load CSV, numeric-coerce OHLCV, drop rows missing date or close
  2. dedupe timestamps (last wins; flag survivor with source_duplicate_resolved)
  3. validate OHLCV invariants (positivity, low<={open,close}<=high, vol>=0)
  4. trim to 2015-01-01 .. 2023-12-31  (paper's window)
  5. reindex to a complete daily UTC calendar
       - 1-day gap   -> impute flat candle (o=h=l=c=prev_close, v=0, imputed_ohlcv=1)
       - >=2-day gap -> leave NaN, mark gap_after_this_row on preceding row
  6. compute the 14 paper-named indicators (causal: past+current only)
  7. drop indicator warm-up rows (NaN/inf)
  8. add next-day +/-1% label (positive/negative/stable); also flag whether
     t+1 was the genuine next calendar day
  9. drop the final unlabelable row
 10. chronological split: train/val = year<=2022, test = year==2023

Outputs (under data/):
  cleaned_btc_ohlcv_indicators.csv   - human-readable cleaned table
  btc_clean_2015_2023.parquet        - same content, parquet (fast reads)
  btc_train_val.parquet              - target year <= 2022
  btc_test.parquet                   - target year == 2023
  cleaning_report.json               - audit counts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import CCIIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "XBTUSD_1440.csv"
OUT = ROOT / "data"

RAW_COLS = ["timestamp", "open", "high", "low", "close", "volume", "trades"]
OHLCV = ["open", "high", "low", "close", "volume"]

INDICATOR_COLS = [
    "rsi_7", "rsi_14",
    "cci_7", "cci_14",
    "sma_50", "sma_100",
    "ema_50", "ema_100",
    "macd", "macd_signal", "macd_hist",
    "bb_mid", "bb_upper", "bb_lower",
    "tr",
    "atr_7", "atr_14",
]

DATE_START = "2015-01-01"
DATE_END   = "2023-12-31"


def load_raw(path: Path = RAW) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, header=None, names=RAW_COLS)
    raw_count = len(df)
    for c in OHLCV:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.normalize()
    df = df.drop(columns=["timestamp", "trades"], errors="ignore")
    missing_date = int(df["date"].isna().sum())
    missing_close = int(df["close"].isna().sum())
    df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    return df, {
        "raw_row_count": int(raw_count),
        "missing_date_dropped": missing_date,
        "missing_close_dropped": missing_close,
    }


def dedupe_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    dup_mask = df["date"].duplicated(keep="last")
    duplicate_count = int(dup_mask.sum())
    if duplicate_count:
        survivors = df["date"][df["date"].duplicated(keep=False)].unique()
        df = df.loc[~dup_mask].copy()
        df["source_duplicate_resolved"] = df["date"].isin(survivors).astype(int)
    else:
        df["source_duplicate_resolved"] = 0
    return df.reset_index(drop=True), {"duplicate_count": duplicate_count}


def validate_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    bad = (
        o.isna() | h.isna() | l.isna() | c.isna() | v.isna()
        | (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) | (v < 0)
        | (h < l) | (o < l) | (o > h) | (c < l) | (c > h)
    )
    invalid_count = int(bad.sum())
    df = df.loc[~bad].reset_index(drop=True)
    return df, {"invalid_ohlc_dropped": invalid_count}


def trim_window(df: pd.DataFrame, start: str = DATE_START, end: str = DATE_END) -> pd.DataFrame:
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC")
    return df.loc[(df["date"] >= s) & (df["date"] <= e)].reset_index(drop=True)


def reindex_and_impute(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reindex to a complete daily calendar.
    1-day gap   -> flat-candle imputation (imputed_ohlcv=1).
    >=2-day gap -> leave NaN; mark gap_after_this_row on the preceding row.
    """
    df = df.set_index("date").sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D", tz="UTC")
    reindexed = df.reindex(full_idx)
    reindexed.index.name = "date"

    if "source_duplicate_resolved" not in reindexed.columns:
        reindexed["source_duplicate_resolved"] = 0
    reindexed["source_duplicate_resolved"] = reindexed["source_duplicate_resolved"].fillna(0).astype(int)
    reindexed["imputed_ohlcv"] = 0
    reindexed["gap_after_this_row"] = 0

    missing = reindexed["close"].isna().to_numpy()
    n = len(reindexed)
    missing_day_count = int(missing.sum())
    imputed_single = 0
    multi_day_gap_count = 0
    i = 0
    col_idx = {c: reindexed.columns.get_loc(c) for c in
               ["open", "high", "low", "close", "volume", "imputed_ohlcv", "gap_after_this_row"]}
    while i < n:
        if missing[i]:
            j = i
            while j < n and missing[j]:
                j += 1
            run_len = j - i
            if run_len == 1 and i > 0:
                prev_close = reindexed.iloc[i - 1]["close"]
                reindexed.iloc[i, col_idx["open"]]   = prev_close
                reindexed.iloc[i, col_idx["high"]]   = prev_close
                reindexed.iloc[i, col_idx["low"]]    = prev_close
                reindexed.iloc[i, col_idx["close"]]  = prev_close
                reindexed.iloc[i, col_idx["volume"]] = 0.0
                reindexed.iloc[i, col_idx["imputed_ohlcv"]] = 1
                imputed_single += 1
            else:
                multi_day_gap_count += 1
                if i > 0:
                    reindexed.iloc[i - 1, col_idx["gap_after_this_row"]] = 1
            i = j
        else:
            i += 1

    return reindexed.reset_index(), {
        "missing_day_count": missing_day_count,
        "imputed_single_day_count": imputed_single,
        "multi_day_gap_count": multi_day_gap_count,
    }


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h, l, c = df["high"], df["low"], df["close"]

    df["rsi_7"]  = RSIIndicator(c, window=7).rsi()
    df["rsi_14"] = RSIIndicator(c, window=14).rsi()
    df["cci_7"]  = CCIIndicator(h, l, c, window=7).cci()
    df["cci_14"] = CCIIndicator(h, l, c, window=14).cci()
    df["sma_50"]  = SMAIndicator(c, window=50).sma_indicator()
    df["sma_100"] = SMAIndicator(c, window=100).sma_indicator()
    df["ema_50"]  = EMAIndicator(c, window=50).ema_indicator()
    df["ema_100"] = EMAIndicator(c, window=100).ema_indicator()

    macd = MACD(c, window_slow=26, window_fast=12, window_sign=9)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"]   = macd.macd_diff()

    bb = BollingerBands(c, window=20, window_dev=2)
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()

    prev_c = c.shift(1)
    df["tr"] = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr_7"]  = AverageTrueRange(h, l, c, window=7).average_true_range()
    df["atr_14"] = AverageTrueRange(h, l, c, window=14).average_true_range()
    return df


def drop_warmup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    required = OHLCV + INDICATOR_COLS
    mask_finite = np.isfinite(df[required]).all(axis=1)
    df = df.loc[mask_finite].reset_index(drop=True)
    return df, {"indicator_warmup_rows_dropped": before - len(df)}


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)
    next_close = df["close"].shift(-1)
    next_date = df["date"].shift(-1)
    r = next_close / df["close"] - 1.0
    label = pd.Series("stable", index=df.index, dtype="object")
    label[r >  0.01] = "positive"
    label[r < -0.01] = "negative"
    df["next_return"] = r
    df["label"] = label
    df["label_is_truly_next_day"] = ((next_date - df["date"]) == pd.Timedelta(days=1)).astype(int)
    return df.iloc[:-1].reset_index(drop=True)


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_val = df[df["date"].dt.year <= 2022].copy()
    test      = df[df["date"].dt.year == 2023].copy()
    return train_val, test


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    df, s_load = load_raw()
    df, s_dup  = dedupe_dates(df)
    df, s_val  = validate_ohlcv(df)
    df         = trim_window(df)
    df, s_gap  = reindex_and_impute(df)
    df         = add_indicators(df)
    df, s_warm = drop_warmup(df)
    df         = add_label(df)
    train_val, test = chronological_split(df)

    df.to_csv(OUT / "cleaned_btc_ohlcv_indicators.csv", index=False)
    df.to_parquet(OUT / "btc_clean_2015_2023.parquet", index=False)
    train_val.to_parquet(OUT / "btc_train_val.parquet", index=False)
    test.to_parquet(OUT / "btc_test.parquet", index=False)

    report = {
        **s_load, **s_dup, **s_val, **s_gap, **s_warm,
        "final_valid_row_count": len(df),
        "train_sample_count": len(train_val),
        "test_sample_count": len(test),
        "class_balance_train": train_val["label"].value_counts(normalize=True).round(4).to_dict(),
        "class_balance_test":  test["label"].value_counts(normalize=True).round(4).to_dict(),
    }
    (OUT / "cleaning_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
