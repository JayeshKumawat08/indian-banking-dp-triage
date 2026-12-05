import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
VAL_FRAC = 0.15

DATA_DIR = Path("data/processed")
CONFIG_DIR = Path("configs")
ARTIFACTS_DIR = Path("artifacts")

IN_PARQUET = DATA_DIR / "train_val_clean.parquet"
RULES_JSON = CONFIG_DIR / "weak_label_rules.json"
OUT_PARQUET = DATA_DIR / "train_val_labeled.parquet"
AUDIT_CSV = DATA_DIR / "weak_label_audit_sample.csv"
REPORT_JSON = ARTIFACTS_DIR / "weak_label_report.json"


def build_named_regex(patterns, escape_exact):
    """Build alternation regex with named groups for ordered first-match."""
    parts = []
    for i, p in enumerate(patterns):
        name = f"g{i}"
        if escape_exact and (p.startswith("<") or p.startswith("emoji_")):
            body = re.escape(p)
        else:
            body = r"\b" + re.escape(p) + r"\b"
        parts.append(f"(?P<{name}>{body})")
    alt = "|".join(parts)
    return re.compile(alt, re.IGNORECASE), patterns


def load_rules():
    with open(RULES_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def compile_patterns(rules):
    fin_strong_regex, fin_strong_patterns = build_named_regex(
        rules["fin_risk_strong_any_score"], escape_exact=True
    )
    fin_low_regex, fin_low_patterns = build_named_regex(
        rules["fin_risk_low_score_only"], escape_exact=True
    )
    tech_any_regex, tech_any_patterns = build_named_regex(
        rules["tech_risk_any_score"], escape_exact=True
    )
    tech_low_regex, tech_low_patterns = build_named_regex(
        rules["tech_risk_low_score_only"], escape_exact=True
    )
    gated = rules.get("score_gated_tech_patterns", [])
    gated_patterns = [g["pattern"] for g in gated]
    gated_regex, gated_list = build_named_regex(gated_patterns, escape_exact=False)
    ui_regex, ui_patterns = build_named_regex(
        rules["ui_service_patterns"], escape_exact=False
    )
    guard_regex = re.compile(
        "|".join([r"\b" + re.escape(p) + r"\b" for p in rules["positive_negation_guards"]]),
        re.IGNORECASE
    )
    local_negation_regex = re.compile(
        rules.get("local_negation_guard_regex", r"(?!x)x"),
        re.IGNORECASE
    )

    return {
        "fin_strong_regex": fin_strong_regex,
        "fin_strong_patterns": fin_strong_patterns,
        "fin_low_regex": fin_low_regex,
        "fin_low_patterns": fin_low_patterns,
        "tech_any_regex": tech_any_regex,
        "tech_any_patterns": tech_any_patterns,
        "tech_low_regex": tech_low_regex,
        "tech_low_patterns": tech_low_patterns,
        "gated_regex": gated_regex,
        "gated_patterns": gated_list,
        "ui_regex": ui_regex,
        "ui_patterns": ui_patterns,
        "guard_regex": guard_regex,
        "local_negation_regex": local_negation_regex,
        "gated_max_score": {g["pattern"]: g["max_score"] for g in gated},
    }


def classify_texts(haystack, scores, compiled):
    fin_strong_regex = compiled["fin_strong_regex"]
    fin_strong_patterns = compiled["fin_strong_patterns"]
    fin_low_regex = compiled["fin_low_regex"]
    fin_low_patterns = compiled["fin_low_patterns"]
    tech_any_regex = compiled["tech_any_regex"]
    tech_any_patterns = compiled["tech_any_patterns"]
    tech_low_regex = compiled["tech_low_regex"]
    tech_low_patterns = compiled["tech_low_patterns"]
    gated_regex = compiled["gated_regex"]
    gated_list = compiled["gated_patterns"]
    ui_regex = compiled["ui_regex"]
    ui_patterns = compiled["ui_patterns"]
    guard_regex = compiled["guard_regex"]
    local_negation_regex = compiled["local_negation_regex"]
    gated_max = compiled["gated_max_score"]

    labels = []
    sources = []
    triggers = []

    for txt, sc in zip(haystack, scores):
        # Local negation check function
        def has_local_negation(match):
            if not match:
                return False
            start = match.start()
            if start < 20:
                return False
            window = txt[start - 20:start]
            return local_negation_regex.search(window) is not None

        # FIN_RISK strong (any score)
        fm = fin_strong_regex.search(txt)
        ft = fin_strong_patterns[int(fm.lastgroup[1:])] if fm else None
        if ft and has_local_negation(fm):
            ft = None

        # FIN_RISK low-score only
        flm = fin_low_regex.search(txt)
        flt = fin_low_patterns[int(flm.lastgroup[1:])] if flm else None
        if flt and (sc > 3 or has_local_negation(flm)):
            flt = None

        # TECH_RISK any-score
        tam = tech_any_regex.search(txt)
        tat = tech_any_patterns[int(tam.lastgroup[1:])] if tam else None
        if tat and has_local_negation(tam):
            tat = None

        # TECH_RISK low-score only
        tlm = tech_low_regex.search(txt)
        tlt = tech_low_patterns[int(tlm.lastgroup[1:])] if tlm else None
        if tlt and (sc > 3 or has_local_negation(tlm)):
            tlt = None

        # Score-gated tech patterns
        gm = gated_regex.search(txt)
        gt = gated_list[int(gm.lastgroup[1:])] if gm else None
        if gt and (sc > gated_max.get(gt, 3) or has_local_negation(gm)):
            gt = None

        # UI_SERVICE
        um = ui_regex.search(txt)
        ut = ui_patterns[int(um.lastgroup[1:])] if um else None
        if ut and has_local_negation(um):
            ut = None

        # Global negation guards
        guard_hit = guard_regex.search(txt) is not None

        # Priority: FIN_RISK > TECH_RISK > UI_SERVICE > fallbacks
        if ft:
            labels.append("FIN_RISK"); sources.append("fin_risk_strong"); triggers.append(ft)
        elif flt:
            labels.append("FIN_RISK"); sources.append("fin_risk_low_score"); triggers.append(flt)
        elif tat:
            labels.append("TECH_RISK"); sources.append("tech_risk_any_score"); triggers.append(tat)
        elif tlt:
            labels.append("TECH_RISK"); sources.append("tech_risk_low_score"); triggers.append(tlt)
        elif gt:
            labels.append("TECH_RISK"); sources.append("tech_risk_gated"); triggers.append(gt)
        elif ut:
            labels.append("UI_SERVICE"); sources.append("ui_service_rule"); triggers.append(ut)
        elif guard_hit and sc >= 4:
            labels.append("POSITIVE"); sources.append("fallback_guard_positive"); triggers.append("guard_positive")
        elif sc <= 3:
            labels.append("UI_SERVICE"); sources.append("fallback_low_rating"); triggers.append("rating_fallback")
        else:
            labels.append("POSITIVE"); sources.append("fallback_high_rating"); triggers.append("rating_fallback")

    return labels, sources, triggers


def stratified_split(df, seed, val_frac):
    rng = np.random.default_rng(seed)
    val_idx = []
    for _, grp in df.groupby(["Bank_Type", "weak_label"], sort=True):
        n = int(round(len(grp) * val_frac))
        n = min(max(n, 1), len(grp) - 1) if len(grp) > 1 else 0
        if n > 0:
            val_idx.extend(grp.sample(n=n, random_state=int(rng.integers(0, 2**31))).index)
    is_val = df.index.isin(val_idx)
    return pd.Series(np.where(is_val, "val", "train"), index=df.index)


def temporal_split(df):
    dt = pd.to_datetime(df["at"], errors="coerce", utc=True)
    max_dt = dt.max()
    cutoff = max_dt - pd.DateOffset(months=6)
    return pd.Series(np.where(dt >= cutoff, "temporal_val", "temporal_train"), index=df.index), str(cutoff), str(max_dt)


def build_report(df, rules, cutoff_utc, max_dt_utc):
    total = len(df)

    class_dist = df["weak_label"].value_counts().sort_index()
    class_pct = (class_dist / total * 100).round(2)

    source_dist = df["label_rule_source"].value_counts().sort_index()

    by_sector = df.groupby("Bank_Type")["weak_label"].value_counts().unstack(fill_value=0)
    by_lang = df.groupby("lang_slice")["weak_label"].value_counts().unstack(fill_value=0)

    score_crosstab = pd.crosstab(df["score"], df["weak_label"]).sort_index()

    top_triggers = {}
    for cls in ["FIN_RISK", "TECH_RISK", "UI_SERVICE"]:
        sub = df[df["weak_label"] == cls]["matched_trigger"].value_counts().head(15)
        top_triggers[cls] = sub.to_dict()

    strat = df["split_stratified"].value_counts()
    strat_class = df.groupby("split_stratified")["weak_label"].value_counts().unstack(fill_value=0)
    strat_pct = (strat_class.div(strat_class.sum(axis=1), axis=0) * 100).round(2)

    temp = df["split_temporal"].value_counts()
    temp_class = df.groupby("split_temporal")["weak_label"].value_counts().unstack(fill_value=0)
    temp_pct = (temp_class.div(temp_class.sum(axis=1), axis=0) * 100).round(2)

    return {
        "total_rows": int(total),
        "class_distribution": {k: {"count": int(v), "pct": float(class_pct[k])} for k, v in class_dist.items()},
        "label_rule_source_counts": source_dist.to_dict(),
        "by_sector": {sec: by_sector.loc[sec].to_dict() for sec in by_sector.index},
        "by_lang_slice": {lang: by_lang.loc[lang].to_dict() for lang in by_lang.index},
        "score_vs_weak_label": score_crosstab.to_dict(),
        "top_15_triggers_per_class": top_triggers,
        "split_stratified_summary": {
            "counts": strat.to_dict(),
            "class_proportions_pct": {k: strat_pct.loc[k].to_dict() for k in strat_pct.index}
        },
        "split_temporal_summary": {
            "cutoff_utc": cutoff_utc,
            "max_date_utc": max_dt_utc,
            "counts": temp.to_dict(),
            "class_proportions_pct": {k: temp_pct.loc[k].to_dict() for k in temp_pct.index}
        },
        "inputs": {
            "data": "data/processed/train_val_clean.parquet",
            "rules": "configs/weak_label_rules.json"
        }
    }


def make_audit_sample(df, seed):
    parts = []
    rng = np.random.default_rng(seed)
    for cls in ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]:
        sub = df[df["weak_label"] == cls]
        n = min(20, len(sub))
        if n > 0:
            sampled = sub.sample(n=n, random_state=rng.integers(0, 2**31))
            sampled = sampled.assign(audit_bucket=f"class_{cls}")
            parts.append(sampled)

    mixed = df[(df["score_int"] >= 4) & (df["weak_label"].isin(["FIN_RISK", "TECH_RISK"]))]
    n = min(20, len(mixed))
    if n > 0:
        mixed_samp = mixed.sample(n=n, random_state=rng.integers(0, 2**31))
        mixed_samp = mixed_samp.assign(audit_bucket="mixed_intent_high_score_risk")
        parts.append(mixed_samp)

    audit = pd.concat(parts)
    return audit[["audit_bucket", "review_id", "score", "lang_slice", "weak_label",
                  "label_rule_source", "matched_trigger", "clean_text"]]


def print_terminal_summary(df):
    total = len(df)
    dist = df["weak_label"].value_counts().sort_index()
    strat = df["split_stratified"].value_counts()
    temp = df["split_temporal"].value_counts()

    print(f"Total rows: {total}")
    print("Class distribution:")
    for cls, cnt in dist.items():
        print(f"  {cls}: {cnt} ({cnt/total*100:.1f}%)")
    print(f"Stratified split: train={strat.get('train', 0)}, val={strat.get('val', 0)}")
    print(f"Temporal split: train={temp.get('temporal_train', 0)}, val={temp.get('temporal_val', 0)}")
    print()

    for cls in ["FIN_RISK", "TECH_RISK"]:
        mixed = df[(df["score_int"] >= 4) & (df["weak_label"] == cls)]
        if len(mixed) > 0:
            print(f"Sample score>=4 {cls} rows:")
            for _, r in mixed.sample(n=min(5, len(mixed)), random_state=SEED).iterrows():
                txt = str(r["clean_text"])[:160].encode('ascii', 'replace').decode('ascii')
                trig = str(r["matched_trigger"]).encode('ascii', 'replace').decode('ascii')
                print(f"  score={r['score']} | trigger={trig} | {txt}")
            print()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    rules = load_rules()
    compiled = compile_patterns(rules)

    df = pd.read_parquet(IN_PARQUET)
    df["score_int"] = df["score"].astype(int)

    haystack = df["masked_text"].fillna("") + "\n" + df["clean_text"].fillna("")

    labels, sources, triggers = classify_texts(haystack, df["score_int"].to_numpy(), compiled)

    df["weak_label"] = labels
    df["label_rule_source"] = sources
    df["matched_trigger"] = triggers

    df["split_stratified"] = stratified_split(df, SEED, VAL_FRAC)
    df["split_temporal"], cutoff_utc, max_dt_utc = temporal_split(df)

    df.to_parquet(OUT_PARQUET, index=False)

    audit_df = make_audit_sample(df, SEED)
    audit_df.to_csv(AUDIT_CSV, index=False, encoding="utf-8")

    report = build_report(df, rules, cutoff_utc, max_dt_utc)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print_terminal_summary(df)


if __name__ == "__main__":
    main()