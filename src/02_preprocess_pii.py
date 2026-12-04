import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from text_pipeline import mask_pii, normalize_text, tag_language_slice

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
ACRONYM_PATH = PROJECT_ROOT / "configs" / "fintech_acronyms.json"
POOL_PATH = PROJECT_ROOT / "data" / "processed" / "train_val_pool.parquet"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "train_val_clean.parquet"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "pii_and_norm_report.json"
AUDIT_PATH = PROJECT_ROOT / "data" / "processed" / "pii_audit_to_verify.csv"

SEED = 42
AUDIT_SIZE = 300


def load_acronyms() -> dict:
    with open(ACRONYM_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def make_audit_sample(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["content"].astype(str).str.contains(r"[\d@]", regex=True)
    pii_rows = df[mask]
    non_pii_rows = df[~mask]

    rng = np.random.default_rng(SEED)
    n_pii = min(150, len(pii_rows))
    n_non = min(150, len(non_pii_rows))

    if n_pii < 150:
        extra = min(150 - n_pii, len(non_pii_rows) - n_non)
        n_non += extra
    if n_non < 150:
        extra = min(150 - n_non, len(pii_rows) - n_pii)
        n_pii += extra

    pii_sample = pii_rows.sample(n=n_pii, random_state=rng.integers(0, 2**31))
    non_sample = non_pii_rows.sample(n=n_non, random_state=rng.integers(0, 2**31))

    audit = pd.concat([pii_sample, non_sample]).reset_index(drop=True)
    return audit


def main() -> None:
    acronyms = load_acronyms()
    df = pd.read_parquet(POOL_PATH)

    required_cols = ["review_id", "content", "score", "Bank_Name", "Bank_Type", "at"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    pii_totals = {"EMAIL": 0, "UPI_VPA": 0, "UTR": 0, "CARD_OR_ACC": 0, "PHONE": 0}
    reviews_with_pii = 0
    total_emojis = 0
    lang_counts = {"devanagari_mixed": 0, "romanized_hinglish": 0, "english_only": 0}

    masked_texts = []
    clean_texts = []
    lang_slices = []
    pii_types_per_row = []

    for _, row in df.iterrows():
        raw = row["content"]
        masked, counts = mask_pii(raw)
        clean, emoji_c = normalize_text(masked, acronyms)
        lang = tag_language_slice(raw)

        masked_texts.append(masked)
        clean_texts.append(clean)
        lang_slices.append(lang)
        pii_types_per_row.append([k for k, v in counts.items() if v > 0])

        for k, v in counts.items():
            pii_totals[k] += v
        if any(v > 0 for v in counts.values()):
            reviews_with_pii += 1
        total_emojis += emoji_c
        lang_counts[lang] += 1

    out_df = pd.DataFrame({
        "review_id": df["review_id"],
        "masked_text": masked_texts,
        "clean_text": clean_texts,
        "lang_slice": lang_slices,
        "score": df["score"],
        "Bank_Name": df["Bank_Name"],
        "Bank_Type": df["Bank_Type"],
        "at": df["at"],
    })

    out_df.to_parquet(CLEAN_PATH, index=False)

    audit_df = make_audit_sample(df)
    audit_records = []
    for _, row in audit_df.iterrows():
        raw = row["content"]
        masked, counts = mask_pii(raw)
        detected = ", ".join(k for k, v in counts.items() if v > 0) if any(v > 0 for v in counts.values()) else ""
        audit_records.append({
            "review_id": row["review_id"],
            "raw_text": raw,
            "masked_text": masked,
            "detected_pii_types": detected,
            "missed_pii_flag": "",
            "false_positive_flag": "",
        })

    pd.DataFrame(audit_records).to_csv(AUDIT_PATH, index=False, encoding="utf-8")

    report = {
        "pii_counts_by_type": pii_totals,
        "reviews_with_at_least_one_pii": int(reviews_with_pii),
        "total_reviews_processed": int(len(df)),
        "total_emojis_observed": int(total_emojis),
        "language_slice_breakdown": lang_counts,
        "audit_sample_size": len(audit_records),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Processed {len(df)} reviews")
    print(f"PII counts: {pii_totals}")
    print(f"Reviews with >=1 PII: {reviews_with_pii}")
    print(f"Total emojis: {total_emojis}")
    print(f"Language slices: {lang_counts}")
    print(f"Audit sample: {len(audit_records)} rows -> {AUDIT_PATH}")
    print(f"Clean dataset: {CLEAN_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()