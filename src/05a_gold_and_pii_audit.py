import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from text_pipeline import tag_language_slice  # noqa: E402

DATA_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")
GOLD_A1 = DATA_DIR / "gold_to_annotate.csv"
GOLD_A2 = DATA_DIR / "gold_annotator_2.csv"
PII_POSITIVES = DATA_DIR / "pii_positives_to_verify.csv"
PII_SAMPLE = DATA_DIR / "pii_audit_to_verify.csv"
DISAGREEMENTS = DATA_DIR / "gold_disagreements_to_adjudicate.csv"
GOLD_FINAL = DATA_DIR / "gold_test_final.parquet"
GOLD_SENSITIVITY = DATA_DIR / "gold_test_annotator1_policy.parquet"
REPORT_JSON = ARTIFACTS_DIR / "step5a_agreement_and_pii_audit.json"
SENSITIVITY_JSON = ARTIFACTS_DIR / "step5a_agreement_and_pii_audit_annotator1_policy.json"

LABELS = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
LABEL_KEYS = {str(i + 1): label for i, label in enumerate(LABELS)}
A1_COLUMNS = ["review_id", "raw_text", "bank", "sector", "rating", "annotator_1_label", "needs_double_annotation"]
A2_COLUMNS = ["review_id", "raw_text", "bank", "sector", "rating", "annotator_2_label"]
PII_COLUMNS = ["review_id", "raw_text", "masked_text", "detected_pii_types", "missed_pii_flag", "false_positive_flag"]
DISAGREEMENT_COLUMNS = ["review_id", "raw_text", "bank", "sector", "rating", "annotator_1_label",
                        "annotator_2_label", "adjudicated_label", "adjudication_note"]
MIN_ROWS = {GOLD_A1: 300, GOLD_A2: 100, PII_SAMPLE: 100}
KAPPA_TARGET = 0.75
N_BOOTSTRAP = 1000
SEED = 42
WILSON_Z = 1.959964
DIGIT_OR_AT = re.compile(r"[\d@]")


class GateError(SystemExit):
    def __init__(self, message):
        super().__init__(f"GATE FAILED: {message}")


def load_cli_helpers():
    spec = importlib.util.spec_from_file_location("annotate_cli", SRC_DIR / "05_annotate_cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_csv(path, columns):
    if not path.exists():
        raise GateError(f"{path.as_posix()} does not exist")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise GateError(f"{path.as_posix()} is missing columns {missing}")
    minimum = MIN_ROWS.get(path)
    if minimum is not None and len(df) < minimum:
        raise GateError(f"{path.as_posix()} has {len(df)} rows, need at least {minimum}")
    if df["review_id"].duplicated().any():
        raise GateError(f"{path.as_posix()} has duplicate review_ids")
    return df


def blank(series):
    return series.str.strip() == ""


def invalid_rows(df, column, mask):
    return [(int(i), df.at[i, "review_id"], df.at[i, column]) for i in df.index[mask]]


def normalize_labels(df, column):
    """Strip whitespace, then reject anything that is not an exact uppercase codebook label."""
    values = df[column].str.strip()
    return values, invalid_rows(df, column, ~blank(values) & ~values.isin(LABELS))


def normalize_flags(df, column):
    """Coerce "0"/"1" (or 0.0/1.0 from spreadsheet round-trips) to ints; blanks become NaN."""
    values = df[column].str.strip().replace({"0.0": "0", "1.0": "1"})
    coerced = values.map(lambda v: int(v) if v in ("0", "1") else np.nan)
    return coerced, invalid_rows(df, column, ~blank(values) & ~values.isin(["0", "1"]))


def report_invalid(problems):
    lines = []
    for column, rows, path in problems:
        for idx, review_id, value in rows:
            lines.append(f"  {path.as_posix()} row {idx} review_id={review_id} {column}={value!r}")
    if lines:
        print("Invalid values found (allowed labels: " + ", ".join(LABELS) + "; allowed flags: 0, 1):")
        print("\n".join(lines))
        raise GateError(f"{len(lines)} invalid label/flag values")


def parse_bool(value):
    v = str(value).strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no", ""):
        return False
    raise GateError(f"needs_double_annotation has unrecognised value {value!r}")


def load_inputs(require_pii=True):
    a1 = load_csv(GOLD_A1, A1_COLUMNS)
    a2 = load_csv(GOLD_A2, A2_COLUMNS)
    problems = []

    a1["annotator_1_label"], bad = normalize_labels(a1, "annotator_1_label")
    problems.append(("annotator_1_label", bad, GOLD_A1))
    a2["annotator_2_label"], bad = normalize_labels(a2, "annotator_2_label")
    problems.append(("annotator_2_label", bad, GOLD_A2))
    a1["needs_double_annotation"] = a1["needs_double_annotation"].map(parse_bool)

    n_double = int(a1["needs_double_annotation"].sum())
    if len(a2) != n_double:
        raise GateError(f"gold_annotator_2.csv has {len(a2)} rows but {n_double} rows need double annotation")
    double_ids = set(a1.loc[a1["needs_double_annotation"], "review_id"])
    a2_ids = set(a2["review_id"])
    if double_ids != a2_ids:
        raise GateError(
            f"gold_annotator_2.csv ids do not match needs_double_annotation rows "
            f"({len(a2_ids - double_ids)} extra in annotator 2, {len(double_ids - a2_ids)} missing)"
        )

    pii = {}
    for name, path in (("positives", PII_POSITIVES), ("sample", PII_SAMPLE)):
        if not path.exists():
            if require_pii:
                raise GateError(f"{path.as_posix()} does not exist; run src/05_annotate_cli.py --mode pii")
            continue
        df = load_csv(path, PII_COLUMNS)
        for column in ("missed_pii_flag", "false_positive_flag"):
            df[column], bad = normalize_flags(df, column)
            problems.append((column, bad, path))
        pii[name] = df

    report_invalid(problems)
    check_pii_consistency(pii)
    return a1, a2, pii


def check_pii_consistency(pii):
    """A false-positive mask is impossible on a row the masker left unchanged."""
    lines = []
    for name, path in (("positives", PII_POSITIVES), ("sample", PII_SAMPLE)):
        if name not in pii:
            continue
        df = pii[name]
        impossible = (df["raw_text"].astype(str) == df["masked_text"].astype(str)) & (df["false_positive_flag"] == 1)
        lines += [f"  {path.as_posix()} row {i} review_id={df.at[i, 'review_id']}" for i in df.index[impossible]]
    if lines:
        print("false_positive_flag=1 on rows where masked_text == raw_text (no mask was applied):")
        print("\n".join(lines))
        raise GateError(f"{len(lines)} logically impossible false-positive flags")


def completion(a1, a2, pii):
    rows = [
        (GOLD_A1.name, int((~blank(a1["annotator_1_label"])).sum()), len(a1)),
        (GOLD_A2.name, int((~blank(a2["annotator_2_label"])).sum()), len(a2)),
    ]
    for name, path in (("positives", PII_POSITIVES), ("sample", PII_SAMPLE)):
        if name in pii:
            df = pii[name]
            done = int((df["missed_pii_flag"].notna() & df["false_positive_flag"].notna()).sum())
            rows.append((path.name, done, len(df)))
        else:
            rows.append((path.name, 0, None))
    return rows


def print_completion(rows):
    width = max(len(r[0]) for r in rows)
    for name, done, total in rows:
        progress = "not extracted yet" if total is None else f"{done} / {total} ({100 * done / total:.1f}%)"
        print(f"  {name:<{width}}  {progress}")


def paired(a1, a2):
    merged = a1[["review_id", "raw_text", "bank", "sector", "rating", "annotator_1_label"]].merge(
        a2[["review_id", "annotator_2_label"]], on="review_id", how="inner", validate="one_to_one")
    return merged


def bootstrap_kappa_ci(y1, y2, n_iter=N_BOOTSTRAP, seed=SEED):
    """Paired bootstrap, resampling within annotator-1 classes so class proportions stay fixed."""
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(y1 == label) for label in LABELS if (y1 == label).any()]
    kappas = []
    for _ in range(n_iter):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        k = cohen_kappa_score(y1[idx], y2[idx], labels=LABELS)
        if not math.isnan(k):
            kappas.append(k)
    if not kappas:
        return None, None
    lo, hi = np.percentile(kappas, [2.5, 97.5])
    return float(lo), float(hi)


def safe_kappa(y1, y2, labels=None):
    if len(y1) == 0:
        return None
    k = cohen_kappa_score(y1, y2, labels=labels)
    return None if math.isnan(k) else float(k)


def agreement_metrics(y1, y2, bootstrap=True):
    n = len(y1)
    if n == 0:
        return {"n": 0}
    per_class = {}
    for label in LABELS:
        b1, b2 = (y1 == label).astype(int), (y2 == label).astype(int)
        per_class[label] = {
            "kappa": safe_kappa(b1, b2),
            "f1_agreement": float(f1_score(b1, b2, zero_division=0)),
            "annotator_1_count": int(b1.sum()),
            "annotator_2_count": int(b2.sum()),
        }
    kappa = safe_kappa(y1, y2, labels=LABELS)
    result = {
        "n": int(n),
        "agree": int((y1 == y2).sum()),
        "raw_agreement": float((y1 == y2).mean()),
        "cohen_kappa": kappa,
        "per_class": per_class,
        "confusion_matrix": {
            "rows": "annotator_1", "cols": "annotator_2", "labels": LABELS,
            "matrix": confusion_matrix(y1, y2, labels=LABELS).astype(int).tolist(),
        },
    }
    if bootstrap:
        lo, hi = bootstrap_kappa_ci(y1, y2)
        result["cohen_kappa_ci95"] = [lo, hi]
        result["bootstrap"] = {"iterations": N_BOOTSTRAP, "seed": SEED, "scheme": "paired, stratified by annotator_1"}
        result["status"] = "PASS" if kappa is not None and kappa >= KAPPA_TARGET else "BELOW_TARGET_0.75"
    return result


def print_confusion(cm):
    header = "A1 \\ A2".ljust(12) + "".join(f"{label:>12}" for label in LABELS)
    print("  " + header)
    for label, row in zip(LABELS, cm):
        print("  " + label.ljust(12) + "".join(f"{v:>12}" for v in row))


def class_counts(series):
    counts = series[~blank(series)].value_counts()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def run_pilot(a1, a2, pii):
    print("Completion:")
    print_completion(completion(a1, a2, pii))
    print(f"\nAnnotator 1 classes: {class_counts(a1['annotator_1_label'])}")
    print(f"Annotator 2 classes: {class_counts(a2['annotator_2_label'])}")

    pairs = paired(a1, a2)
    pairs = pairs[~blank(pairs["annotator_1_label"]) & ~blank(pairs["annotator_2_label"])]
    print(f"\nOverlapping labeled rows: {len(pairs)}")
    if pairs.empty:
        print("No overlapping labels yet; agreement metrics unavailable.")
        return
    y1, y2 = pairs["annotator_1_label"].to_numpy(), pairs["annotator_2_label"].to_numpy()
    m = agreement_metrics(y1, y2, bootstrap=False)
    kappa = "n/a" if m["cohen_kappa"] is None else f"{m['cohen_kappa']:.3f}"
    print(f"Raw agreement: {m['agree']} / {m['n']} ({100 * m['raw_agreement']:.1f}%) | Cohen's kappa: {kappa}")
    print("Per-class agreement:")
    for label, pc in m["per_class"].items():
        k = "n/a" if pc["kappa"] is None else f"{pc['kappa']:.3f}"
        print(f"  {label:<11} kappa={k:>6}  F1={pc['f1_agreement']:.3f}  "
              f"A1={pc['annotator_1_count']}  A2={pc['annotator_2_count']}")
    print_confusion(m["confusion_matrix"]["matrix"])

    disagreements = pairs[pairs["annotator_1_label"] != pairs["annotator_2_label"]]
    print(f"\nDisagreements: {len(disagreements)} (showing up to 15)")
    for _, row in disagreements.head(15).iterrows():
        text = " ".join(str(row["raw_text"]).split())
        text = text if len(text) <= 90 else text[:87] + "..."
        print(f"  {row['review_id']}  rating={row['rating']}  A1={row['annotator_1_label']:<10}  "
              f"A2={row['annotator_2_label']:<10}  {text}")


def enforce_complete(a1, a2, pii):
    rows = completion(a1, a2, pii)
    missing = [(name, (total or 0) - done) for name, done, total in rows if total is None or done < total]
    if missing:
        print("Annotation is incomplete:")
        print_completion(rows)
        for name, n in missing:
            print(f"  {name}: {n} rows missing")
        raise GateError("complete all annotation files, or run with --pilot for interim metrics")


def sync_disagreements(pairs, helpers):
    """Write or refresh the adjudication sheet, preserving any adjudications already entered."""
    disagree = pairs[pairs["annotator_1_label"] != pairs["annotator_2_label"]].copy()
    previous = {}
    if DISAGREEMENTS.exists():
        old = pd.read_csv(DISAGREEMENTS, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        previous = {r["review_id"]: (r.get("adjudicated_label", ""), r.get("adjudication_note", ""))
                    for _, r in old.iterrows()}
    disagree["adjudicated_label"] = disagree["review_id"].map(lambda rid: previous.get(rid, ("", ""))[0].strip())
    disagree["adjudication_note"] = disagree["review_id"].map(lambda rid: previous.get(rid, ("", ""))[1])
    disagree = disagree[DISAGREEMENT_COLUMNS].reset_index(drop=True)

    bad = ~blank(disagree["adjudicated_label"]) & ~disagree["adjudicated_label"].isin(LABELS)
    if bad.any():
        for i in disagree.index[bad]:
            print(f"  {DISAGREEMENTS.as_posix()} row {i} review_id={disagree.at[i, 'review_id']} "
                  f"adjudicated_label={disagree.at[i, 'adjudicated_label']!r}")
    table = helpers.CsvTable(DISAGREEMENTS, disagree, "utf-8", "\r\n")
    table.save()
    if table.save_error:
        raise GateError(table.save_error)
    pending = int((blank(disagree["adjudicated_label"]) | bad).sum())
    return disagree, pending


def build_gold(a1, pairs, disagree, policy):
    gold = a1.copy()
    a2_map = dict(zip(pairs["review_id"], pairs["annotator_2_label"]))
    gold["annotator_2_label"] = gold["review_id"].map(a2_map).fillna("")
    adjudicated = dict(zip(disagree["review_id"], disagree["adjudicated_label"]))

    def resolve(row):
        if not row["needs_double_annotation"]:
            return row["annotator_1_label"], "single_annotator"
        if row["annotator_1_label"] == row["annotator_2_label"]:
            return row["annotator_1_label"], "double_agreed"
        if policy == "annotator1":
            return row["annotator_1_label"], "double_annotator1_policy"
        return adjudicated[row["review_id"]], "double_adjudicated"

    resolved = gold.apply(resolve, axis=1, result_type="expand")
    gold["gold_label"], gold["label_source"] = resolved[0], resolved[1]
    gold["lang_slice"] = gold["raw_text"].map(tag_language_slice)
    gold["rating"] = pd.to_numeric(gold["rating"], errors="raise").astype("int64")
    gold["annotator_2_label"] = gold["annotator_2_label"].replace("", None)

    if gold["gold_label"].isna().any() or not gold["gold_label"].isin(LABELS).all():
        raise GateError("gold_label contains missing or invalid values after resolution")
    columns = ["review_id", "raw_text", "bank", "sector", "rating", "lang_slice", "annotator_1_label",
               "annotator_2_label", "needs_double_annotation", "gold_label", "label_source"]
    return gold[columns].reset_index(drop=True)


def wilson(successes, n, z=WILSON_Z):
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_block(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None, "ci95_wilson": [lo, hi]}


def pii_metrics(pii):
    pos, sample = pii["positives"], pii["sample"]
    tp = int((pos["false_positive_flag"] == 0).sum())
    fp = int((pos["false_positive_flag"] == 1).sum())
    by_type = {}
    for types, group in pos.groupby(pos["detected_pii_types"].replace("", "(none)")):
        g_tp = int((group["false_positive_flag"] == 0).sum())
        by_type[types] = {**rate_block(g_tp, len(group)), "fp": int((group["false_positive_flag"] == 1).sum()),
                          "partial_missed": int((group["missed_pii_flag"] == 1).sum())}

    fn = int((sample["missed_pii_flag"] == 1).sum())
    has_digit = sample["raw_text"].map(lambda t: DIGIT_OR_AT.search(str(t)) is not None)
    strata = {}
    for name, mask in (("contains_digit_or_at", has_digit), ("no_digit_or_at", ~has_digit)):
        strata[name] = rate_block(int((sample.loc[mask, "missed_pii_flag"] == 1).sum()), int(mask.sum()))

    return {
        "positives": {
            "n": len(pos), "tp": tp, "fp": fp,
            "partial_missed": int((pos["missed_pii_flag"] == 1).sum()),
            "precision": rate_block(tp, tp + fp),
            "by_detected_pii_types": by_type,
        },
        "unflagged_sample": {
            "n": len(sample), "fn": fn, "tn": int((sample["missed_pii_flag"] == 0).sum()),
            "unexpected_fp": int((sample["false_positive_flag"] == 1).sum()),
            "missed_pii_rate": rate_block(fn, len(sample)),
            "strata": strata,
        },
        "wilson_z": WILSON_Z,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(series):
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def fmt_ci(block):
    lo, hi = block["ci95_wilson"] if "ci95_wilson" in block else block
    return "n/a" if lo is None else f"[{lo:.3f}, {hi:.3f}]"


def fmt_rate(block):
    return "n/a" if block["rate"] is None else f"{block['rate']:.3f} {fmt_ci(block)} ({block['k']}/{block['n']})"


def run_gate(a1, a2, pii, policy, helpers):
    enforce_complete(a1, a2, pii)
    pairs = paired(a1, a2)
    agreement = agreement_metrics(pairs["annotator_1_label"].to_numpy(), pairs["annotator_2_label"].to_numpy())

    disagree, pending = sync_disagreements(pairs, helpers)
    if pending and policy != "annotator1":
        k = agreement["cohen_kappa"]
        print(f"Cohen's kappa = {k:.3f} ({agreement['status']}); {len(disagree)} disagreements, {pending} unadjudicated.")
        print(f"Adjudicate them in {DISAGREEMENTS.as_posix()} (column adjudicated_label, one of {', '.join(LABELS)}),")
        print("or run: python src/05a_gold_and_pii_audit.py --adjudicate")
        print("For a sensitivity analysis only, --resolve-policy annotator1 resolves them to annotator 1 "
              f"and writes {GOLD_SENSITIVITY.as_posix()} instead of the locked gold set.")
        raise GateError("gold set not locked: adjudication pending")

    gold = build_gold(a1, pairs, disagree, policy)
    gold_path, report_path = (GOLD_SENSITIVITY, SENSITIVITY_JSON) if policy == "annotator1" else (GOLD_FINAL, REPORT_JSON)
    gold.to_parquet(gold_path, index=False)
    pii_report = pii_metrics(pii)

    report = {
        "resolve_policy": policy,
        "sample_sizes": {
            "n_gold": len(a1),
            "n_double_annotated": len(a2),
            "n_pii_positives": len(pii["positives"]),
            "n_pii_sample": len(pii["sample"]),
        },
        "inputs": {p.name: p.as_posix() for p in (GOLD_A1, GOLD_A2, PII_POSITIVES, PII_SAMPLE, DISAGREEMENTS)},
        "agreement": agreement,
        "adjudication": {
            "disagreements": len(disagree),
            "adjudicated": int((~blank(disagree["adjudicated_label"])).sum()),
            "adjudicated_label_distribution": distribution(disagree.loc[~blank(disagree["adjudicated_label"]),
                                                                        "adjudicated_label"]),
            "sides_with_annotator_1": int((disagree["adjudicated_label"] == disagree["annotator_1_label"]).sum()),
            "sides_with_annotator_2": int((disagree["adjudicated_label"] == disagree["annotator_2_label"]).sum()),
        },
        "gold": {
            "path": gold_path.as_posix(),
            "sha256": sha256(gold_path),
            "rows": len(gold),
            "class_distribution": {label: int((gold["gold_label"] == label).sum()) for label in LABELS},
            "label_source_distribution": distribution(gold["label_source"]),
            "sector_distribution": distribution(gold["sector"]),
            "lang_slice_distribution": distribution(gold["lang_slice"]),
            "class_by_lang_slice": {
                s: {label: int(((gold["lang_slice"] == s) & (gold["gold_label"] == label)).sum()) for label in LABELS}
                for s in sorted(gold["lang_slice"].unique())
            },
        },
        "pii_audit": pii_report,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    kappa, (lo, hi) = agreement["cohen_kappa"], agreement["cohen_kappa_ci95"]
    rows = [
        ("Cohen's kappa (95% CI)", f"{kappa:.3f} [{lo:.3f}, {hi:.3f}] {agreement['status']}"),
        ("Raw agreement", f"{agreement['agree']} / {agreement['n']} ({100 * agreement['raw_agreement']:.1f}%)"),
        ("Adjudicated disagreements", f"{len(disagree)}" + (" (annotator1 policy)" if policy == "annotator1" else "")),
        ("Gold class counts", "  ".join(f"{k}={v}" for k, v in report["gold"]["class_distribution"].items())),
        ("PII precision (95% CI)", fmt_rate(pii_report["positives"]["precision"])),
        ("Missed-PII rate (95% CI)", fmt_rate(pii_report["unflagged_sample"]["missed_pii_rate"])),
    ]
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"{name:<{width}}  {value}")
    print(f"Wrote {gold_path.as_posix()} (sha256 {report['gold']['sha256'][:12]}...) and {report_path.as_posix()}")


def run_adjudication(helpers):
    if not DISAGREEMENTS.exists():
        raise SystemExit(f"{DISAGREEMENTS.as_posix()} not found; run the full gate first to export disagreements.")
    table = helpers.CsvTable.load(DISAGREEMENTS, DISAGREEMENT_COLUMNS)
    df = table.df
    pending = [i for i in df.index if df.at[i, "adjudicated_label"].strip() not in LABELS]
    done = 0
    for n, i in enumerate(pending):
        row = df.loc[i]
        helpers.clear_screen()
        print(f"adjudicate | {n + 1} / {len(pending)} pending | review_id={row['review_id']} | "
              f"bank={row['bank']} | sector={row['sector']}")
        print("-" * helpers.WRAP)
        print(helpers.CODEBOOK)
        print("-" * helpers.WRAP)
        print(helpers.wrap(row["raw_text"]))
        print(f"\nAnnotator 1: {row['annotator_1_label']}    Annotator 2: {row['annotator_2_label']}\n")
        print("[1] FIN_RISK  [2] TECH_RISK  [3] UI_SERVICE  [4] POSITIVE  |  [q] Quit")
        if table.save_error:
            print(table.save_error)
        key = ""
        while key not in LABEL_KEYS and key != "q":
            key = helpers.read_key()
        if key == "q":
            break
        df.at[i, "adjudicated_label"] = LABEL_KEYS[key]
        table.save()
        done += 1
    helpers.clear_screen()
    if table.save_error:
        table.save()
    remaining = sum(df.at[i, "adjudicated_label"].strip() not in LABELS for i in df.index)
    print(f"Adjudicated {done} this session; {remaining} remaining.")


def parse_args():
    parser = argparse.ArgumentParser(description="Step 5A: gold agreement, adjudication and PII audit gate.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="interim metrics on labeled rows; writes nothing")
    mode.add_argument("--adjudicate", action="store_true", help="1-key adjudication of exported disagreements")
    parser.add_argument("--resolve-policy", choices=["adjudicated", "annotator1"], default="adjudicated",
                        help="annotator1 resolves disagreements to annotator 1 for sensitivity analysis only")
    return parser.parse_args()


def main():
    # Redirected Windows stdout defaults to cp1252, which cannot encode Devanagari review text.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    helpers = load_cli_helpers()
    if args.adjudicate:
        run_adjudication(helpers)
        return
    a1, a2, pii = load_inputs(require_pii=not args.pilot)
    if args.pilot:
        run_pilot(a1, a2, pii)
    else:
        run_gate(a1, a2, pii, args.resolve_policy, helpers)


if __name__ == "__main__":
    main()
