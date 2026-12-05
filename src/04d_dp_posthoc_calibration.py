import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

LABELS = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
LABEL_TO_IDX = {c: i for i, c in enumerate(LABELS)}
FIN = LABEL_TO_IDX["FIN_RISK"]
TECH = LABEL_TO_IDX["TECH_RISK"]
LANG_SLICES = ["english_only", "romanized_hinglish", "devanagari_mixed"]
SECTORS = ["Government", "Private"]

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("data/models")
ARTIFACTS_DIR = Path("artifacts")

IN_PARQUET = DATA_DIR / "train_val_labeled.parquet"
IN_EMBEDDINGS = DATA_DIR / "indic_sbert_embeddings_fp16.npy"
IN_REVIEW_IDS = DATA_DIR / "indic_sbert_review_ids.npy"
IN_4C_REPORT = ARTIFACTS_DIR / "step4c_dp_sgd_report.json"
REPORT_JSON = ARTIFACTS_DIR / "step4d_posthoc_calibration_report.json"
THRESHOLDS_JSON = ARTIFACTS_DIR / "step4d_locked_thresholds.json"

MODELS = [
    "indic_sbert_nonprivate_balanced",
    "indic_sbert_dp_eps8_balanced",
    "indic_sbert_dp_eps3_balanced",
    "indic_sbert_dp_eps1_balanced",
]
SEED = 42
CALIB_FRACTION = 0.5
OBJECTIVES = {"f1": 1.0, "f2": 2.0}
LOCKED_OBJECTIVE = "f2"


class IndicSBERTDPHead(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_val():
    meta = pd.read_parquet(IN_PARQUET, columns=["review_id", "lang_slice", "Bank_Type", "weak_label", "split_stratified"])
    review_ids = np.load(IN_REVIEW_IDS, allow_pickle=True)
    if not np.array_equal(review_ids.astype(str), meta["review_id"].astype(str).to_numpy()):
        raise ValueError("Embedding review_ids are not aligned with train_val_labeled.parquet")

    val_idx = np.flatnonzero(meta["split_stratified"].to_numpy() == "val")
    embeddings = np.load(IN_EMBEDDINGS, mmap_mode="r")
    X = torch.from_numpy(np.asarray(embeddings[val_idx], dtype=np.float32))
    val = meta.iloc[val_idx].reset_index(drop=True)
    y = val["weak_label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    return X, y, val[["review_id", "lang_slice", "Bank_Type"]]


def load_4c_privacy():
    runs = json.loads(IN_4C_REPORT.read_text()).get("runs", [])
    return {
        r["model"]: {"epsilon_spent": r.get("epsilon_spent"), "noise_multiplier": r.get("noise_multiplier")}
        for r in runs
        if r.get("split") == "split_stratified"
    }


@torch.no_grad()
def predict_proba(name, X):
    model = IndicSBERTDPHead()
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return torch.softmax(model(X), dim=1).numpy()


def decide(proba, fin_threshold=None):
    pred = proba.argmax(axis=1)
    if fin_threshold is None:
        return pred
    # FIN_RISK fires whenever its probability clears the threshold; otherwise the
    # best of the remaining classes wins, so non-FIN decisions never route to FIN.
    rest = proba[:, 1:].argmax(axis=1) + 1
    return np.where(proba[:, FIN] >= fin_threshold, FIN, rest)


def select_threshold(y, p_fin, beta):
    precision, recall, thresholds = precision_recall_curve((y == FIN).astype(int), p_fin)
    precision, recall = precision[:-1], recall[:-1]
    denom = beta**2 * precision + recall
    fbeta = np.divide((1 + beta**2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(fbeta))
    return float(thresholds[best]), float(fbeta[best])


def slice_entry(yt, yp, with_tech):
    fin_mask = yt == FIN
    pred_fin = yp == FIN
    entry = {
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=range(len(LABELS)), zero_division=0)),
        "fin_risk_recall": float(pred_fin[fin_mask].mean()) if fin_mask.any() else None,
        "fin_risk_precision": float(fin_mask[pred_fin].mean()) if pred_fin.any() else None,
        "fin_risk_support": int(fin_mask.sum()),
    }
    if with_tech:
        tech_mask = yt == TECH
        entry["tech_risk_recall"] = float((yp[tech_mask] == TECH).mean()) if tech_mask.any() else None
        entry["tech_risk_support"] = int(tech_mask.sum())
    entry["support"] = int(len(yt))
    return entry


def compute_metrics(y, pred, proba, meta):
    labels = list(range(len(LABELS)))
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    lang = meta["lang_slice"].to_numpy()
    sector = meta["Bank_Type"].to_numpy()
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "fin_risk_pr_auc": float(average_precision_score((y == FIN).astype(int), proba[:, FIN])),
        "fin_risk_flag_rate": float((pred == FIN).mean()),
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(LABELS)
        },
        "by_lang_slice": {
            s: slice_entry(y[lang == s], pred[lang == s], with_tech=True) for s in LANG_SLICES if (lang == s).any()
        },
        "by_sector": {
            s: slice_entry(y[sector == s], pred[sector == s], with_tech=False) for s in SECTORS if (sector == s).any()
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).astype(int).tolist(),
    }


def calibration_split(y, meta):
    strata = pd.Series(y).astype(str) + "|" + meta["lang_slice"].astype(str)
    idx = np.arange(len(y))
    return train_test_split(idx, train_size=CALIB_FRACTION, random_state=SEED, stratify=strata)


def fmt(v, digits=4):
    return "-" if v is None else f"{v:.{digits}f}"


def print_table(results):
    header = (
        f"{'Model':<34} | {'Rule':<9} | {'Thresh':>6} | {'Macro-F1':>8} | {'FIN Prec':>8} | {'FIN Rec':>7} | "
        f"{'Hing FIN Rec':>12} | {'Deva FIN Rec':>12} | {'Gov FIN Rec':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        for rule, block in res["holdout"].items():
            m = block["metrics"]
            fin = m["per_class"]["FIN_RISK"]
            print(
                f"{name:<34} | {rule:<9} | {fmt(block['fin_threshold'], 3):>6} | {fmt(m['macro_f1']):>8} | "
                f"{fmt(fin['precision']):>8} | {fmt(fin['recall']):>7} | "
                f"{fmt(m['by_lang_slice']['romanized_hinglish']['fin_risk_recall']):>12} | "
                f"{fmt(m['by_lang_slice']['devanagari_mixed']['fin_risk_recall']):>12} | "
                f"{fmt(m['by_sector']['Government']['fin_risk_recall']):>11}"
            )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, y, meta = load_val()
    print(f"Validation rows: {len(y):,}; review_id alignment OK")
    privacy = load_4c_privacy()
    calib_idx, hold_idx = calibration_split(y, meta)
    hold_meta = meta.iloc[hold_idx].reset_index(drop=True)
    print(f"Calibration half: {len(calib_idx):,} (FIN={int((y[calib_idx] == FIN).sum())}); "
          f"holdout half: {len(hold_idx):,} (FIN={int((y[hold_idx] == FIN).sum())})")

    results, locked = {}, {}
    for name in MODELS:
        proba = predict_proba(name, X)
        p_fin = proba[:, FIN]

        holdout = {"argmax": {"fin_threshold": None, "calib_fbeta": None}}
        for objective, beta in OBJECTIVES.items():
            t, score = select_threshold(y[calib_idx], p_fin[calib_idx], beta)
            holdout[f"{objective}_opt"] = {"fin_threshold": t, "calib_fbeta": score}
        for block in holdout.values():
            pred = decide(proba[hold_idx], block["fin_threshold"])
            block["metrics"] = compute_metrics(y[hold_idx], pred, proba[hold_idx], hold_meta)

        full_val = {}
        for objective, beta in OBJECTIVES.items():
            t, score = select_threshold(y, p_fin, beta)
            full_val[objective] = {"fin_threshold": t, "fbeta": score}

        meta_4c = privacy.get(name, {})
        results[name] = {
            "epsilon_spent": meta_4c.get("epsilon_spent"),
            "noise_multiplier": meta_4c.get("noise_multiplier"),
            "holdout": holdout,
            "full_val_thresholds": full_val,
        }
        locked[name] = {
            "objective": LOCKED_OBJECTIVE,
            "fin_threshold": full_val[LOCKED_OBJECTIVE]["fin_threshold"],
            "epsilon_spent": meta_4c.get("epsilon_spent"),
        }
        print(f"  {name}: locked {LOCKED_OBJECTIVE} FIN_RISK threshold = {locked[name]['fin_threshold']:.4f}")

    protocol = {
        "decision_rule": "predict FIN_RISK if p(FIN_RISK) >= t, else argmax over the other three classes",
        "threshold_scope": "single global FIN_RISK threshold per model; no per-slice thresholds",
        "selection": "max F-beta on the FIN_RISK precision-recall curve",
        "objectives": OBJECTIVES,
        "evaluation": (
            f"thresholds selected on a {CALIB_FRACTION:.0%} calibration half of split_stratified=='val' "
            "(stratified by weak_label x lang_slice, seed 42) and scored on the disjoint holdout half"
        ),
        "locking": f"locked thresholds re-selected on the full validation split with objective '{LOCKED_OBJECTIVE}'",
        "privacy_note": (
            "Thresholding the released model's outputs is post-processing and adds no privacy cost for the "
            "DP-SGD training set. Threshold selection reads the validation records, which the training-time "
            "guarantee does not cover; treat the validation split as a non-protected calibration set or "
            "account for it separately."
        ),
    }
    report = {
        "backbone": "l3cube-pune/indic-sentence-bert-nli",
        "inputs": {
            "labeled_parquet": IN_PARQUET.as_posix(),
            "embeddings": IN_EMBEDDINGS.as_posix(),
            "review_ids": IN_REVIEW_IDS.as_posix(),
            "step4c_report": IN_4C_REPORT.as_posix(),
            "models": [(MODEL_DIR / f"{m}.pt").as_posix() for m in MODELS],
        },
        "labels": LABELS,
        "val_rows": int(len(y)),
        "calibration_rows": int(len(calib_idx)),
        "holdout_rows": int(len(hold_idx)),
        "protocol": protocol,
        "models": results,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    THRESHOLDS_JSON.write_text(json.dumps({"labels": LABELS, "decision_rule": protocol["decision_rule"],
                                           "thresholds": locked}, indent=2))
    print(f"Report written to {REPORT_JSON.as_posix()}; thresholds to {THRESHOLDS_JSON.as_posix()}\n")
    print_table(results)


if __name__ == "__main__":
    main()
