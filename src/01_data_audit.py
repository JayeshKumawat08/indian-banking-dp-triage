"""Step 1: Data audit, deduplication, and gold test set sampling.

Reads the raw review CSVs from Govt_Banks and Pvt_Banks folders, writes a
JSON audit report, produces a deduplicated dataset with permanent review IDs,
and carves out a locked stratified gold test set for hand annotation.

PII is intentionally left untouched here; masking happens in Step 2.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SECTOR_FOLDERS = {
    "Govt_Banks": "Government",
    "Pvt_Banks": "Private",
}
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Column names in the raw CSV. Defaults match the google-play-scraper
# schema used by the existing pre_process.py loader.
TEXT_COL = "content"
RATING_COL = "score"
DATE_COL = "at"            # optional; set to None if no date column exists
BANK_COL = "Bank_Name"     # optional
SECTOR_COL = "Bank_Type"   # expected values: Government / Private

REQUIRED_COLUMNS = [TEXT_COL, RATING_COL, SECTOR_COL]

GOLD_SET_SIZE = 1000
DOUBLE_ANNOTATION_SIZE = 350
RANDOM_SEED = 42

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def normalize_for_dedup(text: str) -> str:
    """Normalization key only; the stored raw text is never modified."""
    return " ".join(str(text).lower().split())


def script_breakdown(df: pd.DataFrame) -> dict:
    """Reviews containing Devanagari vs Latin-only text.

    Latin-only means: no Devanagari anywhere. A small mixed-script
    review containing even one Devanagari word counts as code-mixed.
    """
    text = df[TEXT_COL].astype(str)
    has_devanagari = text.apply(lambda x: bool(DEVANAGARI_RE.search(x)) if pd.notna(x) else False)
    return {
        "contains_devanagari": int(has_devanagari.sum()),
        "latin_only": int((~has_devanagari).sum()),
    }


def build_audit_report(df: pd.DataFrame) -> dict:
    text = df[TEXT_COL]
    is_null_or_empty = text.isna() | (text.astype(str).str.strip() == "")

    valid = df.loc[~is_null_or_empty, [TEXT_COL]].copy()
    valid["_key"] = valid[TEXT_COL].map(normalize_for_dedup)
    dup_rows_removed = int(valid.duplicated(subset="_key").sum())

    report = {
        "raw_dir": str(RAW_DATA_DIR),
        "total_rows": int(len(df)),
        "null_or_empty_reviews": int(is_null_or_empty.sum()),
        "duplicate_rows_removed_exact_normalized": dup_rows_removed,
        "bank_counts": df[BANK_COL].value_counts().to_dict() if BANK_COL in df else None,
        "sector_counts": df[SECTOR_COL].value_counts().to_dict(),
        "rating_distribution": df[RATING_COL].value_counts().sort_index().to_dict(),
        "script_breakdown": script_breakdown(df),
    }

    if DATE_COL and DATE_COL in df.columns:
        dates = pd.to_datetime(df[DATE_COL], errors="coerce", utc=True)
        report["date_range"] = {
            "min": str(dates.min()),
            "max": str(dates.max()),
            "unparseable": int(dates.isna().sum()),
        }
        report["reviews_per_year"] = (
            dates.dt.year.value_counts().sort_index().astype(int).to_dict()
        )
    else:
        report["date_range"] = None
        report["reviews_per_year"] = None

    return report


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop null/empty reviews and exact normalized-text duplicates.

    Duplicates are removed before any splitting so the same review text
    cannot appear in both training and test data (silent leakage).
    When timestamps exist, the earliest copy is kept.
    """
    df = df[~(df[TEXT_COL].isna() | (df[TEXT_COL].astype(str).str.strip() == ""))].copy()
    df["_dedup_key"] = df[TEXT_COL].map(normalize_for_dedup)

    if DATE_COL and DATE_COL in df.columns:
        df["_sort_date"] = pd.to_datetime(df[DATE_COL], errors="coerce", utc=True)
        df = df.sort_values("_sort_date", kind="mergesort")

    df = df.drop_duplicates(subset="_dedup_key", keep="first")
    df = df.drop(columns=["_dedup_key", "_sort_date"], errors="ignore")
    return df.reset_index(drop=True)


def assign_review_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic IDs: stable as long as the dedup logic is unchanged."""
    df["review_id"] = [f"REV-{i:07d}" for i in range(1, len(df) + 1)]
    return df


# ---------------------------------------------------------------------------
# Gold test set sampling
# ---------------------------------------------------------------------------

def stratified_sample(
    df: pd.DataFrame, n: int, seed: int, strata_cols: list[str]
) -> pd.Index:
    """Proportional allocation per stratum, adjusted to hit n exactly."""
    if n >= len(df):
        return df.index

    rng = np.random.default_rng(seed)
    strata = df.groupby(strata_cols)
    total = len(df)

    parts = []
    allocated = 0
    for _, group in strata:
        k = int(round(len(group) * n / total))
        k = min(k, len(group))
        allocated += k
        if k > 0:
            parts.append(group.sample(n=k, random_state=rng.integers(0, 2**31)))

    sampled = pd.concat(parts)

    # Fix rounding drift against the largest strata.
    diff = n - len(sampled)
    if diff > 0:
        unsampled = df.drop(index=sampled.index)
        extra = unsampled.sample(n=diff, random_state=rng.integers(0, 2**31))
        sampled = pd.concat([sampled, extra])
    elif diff < 0:
        drop_idx = sampled.sample(n=-diff, random_state=rng.integers(0, 2**31)).index
        sampled = sampled.drop(index=drop_idx)

    return sampled.index


def carve_gold_sets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strata = [SECTOR_COL, RATING_COL]

    gold_idx = stratified_sample(df, GOLD_SET_SIZE, RANDOM_SEED, strata)
    gold = df.loc[gold_idx].copy()

    double_idx = stratified_sample(gold, DOUBLE_ANNOTATION_SIZE, RANDOM_SEED + 1, strata)
    gold["needs_double_annotation"] = gold.index.isin(double_idx)

    annotator_2 = gold[gold["needs_double_annotation"]].copy()

    pool = df.drop(index=gold_idx).copy()

    assert len(gold) + len(pool) == len(df), "gold set and pool must be disjoint"
    return gold, annotator_2, pool


def write_gold_files(gold: pd.DataFrame, annotator_2: pd.DataFrame) -> None:
    cols = ["review_id", TEXT_COL, BANK_COL, SECTOR_COL, RATING_COL, "needs_double_annotation"]
    gold_out = gold[cols].copy()
    gold_out.columns = ["review_id", "raw_text", "bank", "sector", "rating",
                        "needs_double_annotation"]
    gold_out["annotator_1_label"] = ""
    gold_out = gold_out[["review_id", "raw_text", "bank", "sector", "rating",
                         "annotator_1_label", "needs_double_annotation"]]
    gold_out.to_csv(OUTPUT_DIR / "gold_to_annotate.csv", index=False, encoding="utf-8")

    a2_out = annotator_2[["review_id", TEXT_COL, BANK_COL, SECTOR_COL, RATING_COL]].copy()
    a2_out.columns = ["review_id", "raw_text", "bank", "sector", "rating"]
    a2_out["annotator_2_label"] = ""
    a2_out.to_csv(OUTPUT_DIR / "gold_annotator_2.csv", index=False, encoding="utf-8")


def save_table(df: pd.DataFrame, parquet_path: Path, csv_path: Path) -> None:
    try:
        # Convert all columns to string to avoid PyArrow type inference issues
        df_copy = df.copy()
        for col in df_copy.columns:
            df_copy[col] = df_copy[col].astype(str)
        df_copy.to_parquet(parquet_path, index=False)
    except ImportError:
        df.to_csv(csv_path, index=False, encoding="utf-8")


def load_raw_reviews(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for folder_name, sector_label in SECTOR_FOLDERS.items():
        folder_path = raw_dir / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(f"Expected folder not found: {folder_path}")

        for csv_file in sorted(folder_path.glob("*.csv")):
            if csv_file.stat().st_size == 0:
                print(f"Skipping empty file: {csv_file}")
                continue
            try:
                part = pd.read_csv(csv_file, low_memory=False)
            except pd.errors.EmptyDataError:
                print(f"Skipping empty CSV: {csv_file}")
                continue
            if part.empty:
                print(f"Skipping empty dataframe: {csv_file}")
                continue
            part.columns = [c.strip() for c in part.columns]
            if BANK_COL not in part.columns:
                part[BANK_COL] = csv_file.stem.replace("_reviews", "").replace("_", " ")
            if SECTOR_COL not in part.columns:
                part[SECTOR_COL] = sector_label
            frames.append(part)

    if not frames:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_reviews(RAW_DATA_DIR)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns {missing}. Found columns: {list(df.columns)}"
        )

    if BANK_COL not in df.columns:
        df[BANK_COL] = "unknown"

    report = build_audit_report(df)
    with open(ARTIFACTS_DIR / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    clean = assign_review_ids(deduplicate(df))
    save_table(
        clean,
        OUTPUT_DIR / "dedup_reviews.parquet",
        OUTPUT_DIR / "dedup_reviews.csv",
    )

    gold, annotator_2, pool = carve_gold_sets(clean)
    write_gold_files(gold, annotator_2)
    save_table(
        pool,
        OUTPUT_DIR / "train_val_pool.parquet",
        OUTPUT_DIR / "train_val_pool.csv",
    )

    print(f"raw rows:        {report['total_rows']}")
    print(f"after dedup:     {len(clean)}")
    print(f"gold set:        {len(gold)} ({int(gold['needs_double_annotation'].sum())} double-annotated)")
    print(f"train/val pool:  {len(pool)}")


if __name__ == "__main__":
    main()