from __future__ import annotations

from pathlib import Path

import pandas as pd

from improve import add_user_lag_features, load_splits


def add_quantile_bins(df: pd.DataFrame, column: str, q: int) -> pd.DataFrame:
    out = df.copy()
    binned = pd.qcut(out[column], q=q, duplicates="drop")
    out[f"{column}_bin"] = binned.astype(str)
    return out


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "data" / "with_user_lag_binned.parquet").resolve()
    q = 10
    drop_unbinned = False

    train, val, test = load_splits()
    train, val, test = add_user_lag_features(train, val, test)

    df = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )

    for col in ["user_lag1", "user_rolling5_mean"]:
        if col not in df.columns:
            raise KeyError(f"Expected column not found after lag feature generation: {col}")
        df = add_quantile_bins(df, col, q)

    if drop_unbinned:
        df = df.drop(columns=["user_lag1", "user_rolling5_mean"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"[OK] Saved: {output_path}")
    print("[OK] Generated columns: user_lag1_bin, user_rolling5_mean_bin")


if __name__ == "__main__":
    main()
