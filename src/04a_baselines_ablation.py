import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_recall_fscore_support,
    average_precision_score,
    confusion_matrix,
)

CLASSES = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("data/models")
ARTIFACTS_DIR = Path("artifacts")

IN_PARQUET = DATA_DIR / "train_val_labeled.parquet"
REPORT_JSON = ARTIFACTS_DIR / "step4a_baselines_report.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


TOKEN_PATTERN = r"(?u)<[A-Z_]+>|\b\w+\b"
WORD_TFIDF_KWARGS = dict(
    lowercase=True,
    sublinear_tf=True,
    dtype=np.float32,
    token_pattern=TOKEN_PATTERN,
)
CHAR_TFIDF_KWARGS = dict(
    analyzer="char_wb",
    sublinear_tf=True,
    dtype=np.float32,
)


def make_word_tfidf(max_features, min_df, ngram_range=(1, 2)):
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        **WORD_TFIDF_KWARGS,
    )


def make_char_tfidf(max_features, min_df, ngram_range=(3, 5)):
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        **CHAR_TFIDF_KWARGS,
    )


def make_logreg(class_weight):
    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
        class_weight=class_weight,
    )


def make_calibrated_svc():
    base = LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
    )
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def compute_metrics(y_true, y_pred, y_proba, class_labels, texts_meta=None):
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=range(len(class_labels)))
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=range(len(class_labels)))
    accuracy = accuracy_score(y_true, y_pred)

    pr_aucs = []
    for i in range(len(class_labels)):
        if len(np.unique(y_true)) > 1:
            pr_aucs.append(average_precision_score((y_true == i).astype(int), y_proba[:, i]))
        else:
            pr_aucs.append(0.0)
    macro_pr_auc = float(np.mean(pr_aucs))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_labels)), zero_division=0
    )

    per_class = {}
    for i, label in enumerate(class_labels):
        per_class[label] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "pr_auc": float(pr_aucs[i]),
            "support": int(support[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_labels)))
    cm_list = cm.astype(int).tolist()

    result = {
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "accuracy": float(accuracy),
        "macro_pr_auc": macro_pr_auc,
        "per_class": per_class,
        "confusion_matrix": cm_list,
    }

    if texts_meta is not None:
        fin_idx = CLASS_TO_IDX["FIN_RISK"]
        tech_idx = CLASS_TO_IDX["TECH_RISK"]

        lang_f1 = {}
        for lang in ["english_only", "romanized_hinglish", "devanagari_mixed"]:
            mask = (texts_meta["lang_slice"] == lang).to_numpy()
            if mask.sum() > 0:
                yt = y_true[mask]
                yp = y_pred[mask]
                macro_f1_lang = f1_score(
                    yt, yp, average="macro", labels=range(len(class_labels)), zero_division=0
                )
                fin_mask = yt == fin_idx
                tech_mask = yt == tech_idx
                fin_recall = float((yp[fin_mask] == fin_idx).mean()) if fin_mask.any() else None
                tech_recall = float((yp[tech_mask] == tech_idx).mean()) if tech_mask.any() else None
                lang_f1[lang] = {
                    "macro_f1": float(macro_f1_lang),
                    "fin_risk_recall": fin_recall,
                    "tech_risk_recall": tech_recall,
                    "fin_risk_support": int(fin_mask.sum()),
                    "tech_risk_support": int(tech_mask.sum()),
                    "support": int(mask.sum()),
                }
        result["by_lang_slice"] = lang_f1

        sector_f1 = {}
        for sector in ["Government", "Private"]:
            mask = (texts_meta["Bank_Type"] == sector).to_numpy()
            if mask.sum() > 0:
                yt = y_true[mask]
                yp = y_pred[mask]
                macro_f1_sec = f1_score(
                    yt, yp, average="macro", labels=range(len(class_labels)), zero_division=0
                )
                fin_mask = yt == fin_idx
                fin_recall = float((yp[fin_mask] == fin_idx).mean()) if fin_mask.any() else None
                sector_f1[sector] = {
                    "macro_f1": float(macro_f1_sec),
                    "fin_risk_recall": fin_recall,
                    "fin_risk_support": int(fin_mask.sum()),
                    "support": int(mask.sum()),
                }
        result["by_sector"] = sector_f1

    return result

def train_and_eval(model_name, pipe, X_train, y_train, X_val, y_val, val_meta, fit_kwargs=None):
    start = time.time()
    if fit_kwargs:
        pipe.fit(X_train, y_train, **fit_kwargs)
    else:
        pipe.fit(X_train, y_train)
    fit_time = time.time() - start

    start = time.time()
    y_proba = pipe.predict_proba(X_val)
    infer_time = (time.time() - start) / len(X_val) * 1000

    y_pred = np.argmax(y_proba, axis=1)
    metrics = compute_metrics(y_val, y_pred, y_proba, CLASSES, val_meta)
    metrics["inference_ms_per_1k"] = infer_time * 1000
    metrics["fit_time_sec"] = fit_time
    return metrics, pipe


def run_split_experiment(df, train_mask, val_mask, experiment_name, pipe, fit_kwargs=None):
    X_train = df.loc[train_mask, "text_col"]
    y_train = df.loc[train_mask, "label_idx"]
    X_val = df.loc[val_mask, "text_col"]
    y_val = df.loc[val_mask, "label_idx"]
    val_meta = df.loc[val_mask]

    metrics, fitted = train_and_eval(experiment_name, pipe, X_train, y_train, X_val, y_val, val_meta, fit_kwargs)
    return metrics, fitted


def build_experiment_1():
    return Pipeline([
        ("tfidf", make_word_tfidf(max_features=50000, min_df=3)),
        ("clf", make_logreg(class_weight="balanced")),
    ])


def build_experiment_2():
    return Pipeline([
        ("tfidf", make_word_tfidf(max_features=50000, min_df=3)),
        ("clf", make_logreg(class_weight="balanced")),
    ])


def build_experiment_3():
    return Pipeline([
        ("tfidf", make_word_tfidf(max_features=50000, min_df=3)),
        ("clf", make_logreg(class_weight=None)),
    ])


def build_experiment_4():
    return Pipeline([
        ("features", FeatureUnion([
            ("word", make_word_tfidf(max_features=40000, min_df=3)),
            ("char", make_char_tfidf(max_features=40000, min_df=5)),
        ])),
        ("clf", make_calibrated_svc()),
    ])


EXPERIMENTS = {
    "logreg_masked_balanced": {
        "text_col": "masked_text",
        "pipe_fn": build_experiment_1,
    },
    "logreg_clean_balanced": {
        "text_col": "clean_text",
        "pipe_fn": build_experiment_2,
    },
    "logreg_clean_unweighted": {
        "text_col": "clean_text",
        "pipe_fn": build_experiment_3,
    },
    "linearsvm_word_char_balanced": {
        "text_col": "clean_text",
        "pipe_fn": build_experiment_4,
    },
}

SPLITS = {
    "split_stratified": {
        "train_val_col": "split_stratified",
        "train_val": "train",
        "val_val": "val",
    },
    "split_temporal": {
        "train_val_col": "split_temporal",
        "train_val": "temporal_train",
        "val_val": "temporal_val",
    },
}


def main():
    df = pd.read_parquet(IN_PARQUET)
    df["label_idx"] = df["weak_label"].map(CLASS_TO_IDX)

    report = {
        "experiments": {},
        "inputs": {
            "data": "data/processed/train_val_labeled.parquet",
        },
    }

    for exp_name, exp_cfg in EXPERIMENTS.items():
        print(f"Running {exp_name}...")
        exp_report = {"splits": {}}

        df_exp = df.copy()
        df_exp["text_col"] = df_exp[exp_cfg["text_col"]]

        for split_name, split_cfg in SPLITS.items():
            print(f"  Split: {split_name}")
            col = split_cfg["train_val_col"]
            train_mask = df_exp[col] == split_cfg["train_val"]
            val_mask = df_exp[col] == split_cfg["val_val"]

            pipe = exp_cfg["pipe_fn"]()

            metrics, fitted = run_split_experiment(
                df_exp, train_mask, val_mask, exp_name, pipe
            )

            exp_report["splits"][split_name] = metrics

            if split_name == "split_stratified" and exp_name in ["logreg_clean_balanced", "linearsvm_word_char_balanced"]:
                model_path = MODEL_DIR / f"{exp_name}.joblib"
                joblib.dump(fitted, model_path, compress=3)
                print(f"    Saved model to {model_path}")

        report["experiments"][exp_name] = exp_report

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== COMPARISON TABLE ===")
    print("Model | Split | Macro-F1 | FIN_RISK Recall | FIN_RISK PR-AUC | Hinglish F1 | Devanagari F1 | Latency ms/1k")
    for exp_name, exp_report in report["experiments"].items():
        for split_name, metrics in exp_report["splits"].items():
            mf1 = metrics["macro_f1"]
            fin_rec = metrics["per_class"]["FIN_RISK"]["recall"]
            fin_pr = metrics["per_class"]["FIN_RISK"]["pr_auc"]
            hing_f1 = metrics.get("by_lang_slice", {}).get("romanized_hinglish", {}).get("macro_f1", 0)
            dev_f1 = metrics.get("by_lang_slice", {}).get("devanagari_mixed", {}).get("macro_f1", 0)
            lat = metrics["inference_ms_per_1k"]
            print(f"{exp_name} | {split_name} | {mf1:.4f} | {fin_rec:.4f} | {fin_pr:.4f} | {hing_f1:.4f} | {dev_f1:.4f} | {lat:.1f}")

    print(f"\nReport saved to {REPORT_JSON}")


if __name__ == "__main__":
    import time
    main()