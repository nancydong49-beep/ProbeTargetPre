#!/usr/bin/env python3
"""Run traditional-feature regression baselines for probe-target depth.

The baselines intentionally exclude QueryDepth and HitDepth because the target
``Depth`` is derived from them. They use only design-time fields such as
identity, alignment statistics, lengths, and simple sequence composition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = ["Identity", "QuerySeqlen", "HitSeqlen"]
ALIGNMENT_FEATURES = [
    "Identity",
    "QuerySeqlen",
    "HitSeqlen",
    "AlnLength",
    "Evalue",
    "Match",
    "Mismatch",
    "Gapopen",
    "Gaps",
]


def read_table(path: Path, limit: int | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, sep="\t")
    if limit is not None:
        return df.head(limit).copy()
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "pearson": float(pearsonr(y_true, y_pred).statistic),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def gc_fraction(seq: object) -> float:
    value = str(seq).upper()
    if not value:
        return np.nan
    return (value.count("G") + value.count("C")) / len(value)


def n_fraction(seq: object) -> float:
    value = str(seq).upper()
    if not value:
        return np.nan
    return value.count("N") / len(value)


def max_homopolymer(seq: object) -> int:
    value = str(seq).upper()
    if not value:
        return 0
    best = run = 1
    prev = value[0]
    for char in value[1:]:
        if char == prev:
            run += 1
        else:
            best = max(best, run)
            run = 1
            prev = char
    return max(best, run)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Evalue"] = pd.to_numeric(out["Evalue"], errors="coerce")
    out["neg_log10_evalue"] = -np.log10(out["Evalue"].clip(lower=1e-300))
    out["len_diff_abs"] = (out["QuerySeqlen"] - out["HitSeqlen"]).abs()
    out["hit_query_len_ratio"] = out["HitSeqlen"] / out["QuerySeqlen"].replace(0, np.nan)
    out["match_rate"] = out["Match"] / out["AlnLength"].replace(0, np.nan)
    out["mismatch_rate"] = out["Mismatch"] / out["AlnLength"].replace(0, np.nan)
    out["gap_rate"] = out["Gaps"] / out["AlnLength"].replace(0, np.nan)
    if "QuerySeq" in out.columns and "HitSeq" in out.columns:
        out["probe_gc"] = out["QuerySeq"].map(gc_fraction)
        out["hit_gc"] = out["HitSeq"].map(gc_fraction)
        out["probe_n"] = out["QuerySeq"].map(n_fraction)
        out["hit_n"] = out["HitSeq"].map(n_fraction)
        out["probe_max_homopolymer"] = out["QuerySeq"].map(max_homopolymer)
        out["hit_max_homopolymer"] = out["HitSeq"].map(max_homopolymer)
    return out.replace([np.inf, -np.inf], np.nan)


def feature_frame(df: pd.DataFrame, features: Iterable[str]) -> pd.DataFrame:
    missing = [name for name in features if name not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[list(features)].apply(pd.to_numeric, errors="coerce")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--label-col", default="Depth")
    parser.add_argument("--train-limit", default=None, type=int)
    parser.add_argument("--test-limit", default=None, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df = add_derived_features(read_table(args.train, args.train_limit))
    test_df = add_derived_features(read_table(args.test, args.test_limit))
    y_train = pd.to_numeric(train_df[args.label_col], errors="coerce").to_numpy(dtype=float)
    y_test = pd.to_numeric(test_df[args.label_col], errors="coerce").to_numpy(dtype=float)

    derived_alignment_features = ALIGNMENT_FEATURES + [
        "neg_log10_evalue",
        "len_diff_abs",
        "hit_query_len_ratio",
        "match_rate",
        "mismatch_rate",
        "gap_rate",
    ]
    sequence_basic_features = derived_alignment_features + [
        "probe_gc",
        "hit_gc",
        "probe_n",
        "hit_n",
        "probe_max_homopolymer",
        "hit_max_homopolymer",
    ]

    baselines = {
        "mean_train_depth": (None, BASE_FEATURES),
        "identity_linear": (make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression()), ["Identity"]),
        "three_feature_ridge": (make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0)), BASE_FEATURES),
        "three_feature_hgb": (
            make_pipeline(SimpleImputer(), HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
            BASE_FEATURES,
        ),
        "alignment_hgb": (
            make_pipeline(SimpleImputer(), HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
            derived_alignment_features,
        ),
        "sequence_basic_hgb": (
            make_pipeline(SimpleImputer(), HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
            sequence_basic_features,
        ),
    }

    rows: list[dict[str, float | str | int]] = []
    predictions: dict[str, np.ndarray] = {"label": y_test}
    for name, (model, features) in baselines.items():
        if model is None:
            pred = np.full_like(y_test, np.nanmean(y_train), dtype=float)
        else:
            x_train = feature_frame(train_df, features)
            x_test = feature_frame(test_df, features)
            model.fit(x_train, y_train)
            pred = np.asarray(model.predict(x_test), dtype=float)
        metrics = compute_metrics(y_test, pred)
        rows.append({"model": name, **metrics, "feature_count": len(features)})
        predictions[name] = pred
        print(json.dumps(rows[-1], ensure_ascii=False))

    pd.DataFrame(rows).to_csv(args.out_dir / "baseline_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(predictions).to_csv(args.out_dir / "baseline_predictions.tsv", sep="\t", index=False)
    (args.out_dir / "baseline_metrics.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
