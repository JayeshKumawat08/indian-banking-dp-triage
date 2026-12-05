import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.validators import ModuleValidator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

CLASSES = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
LANG_SLICES = ["english_only", "romanized_hinglish", "devanagari_mixed"]
SECTORS = ["Government", "Private"]

BACKBONE = "l3cube-pune/indic-sentence-bert-nli"
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("data/models")
ARTIFACTS_DIR = Path("artifacts")

IN_PARQUET = DATA_DIR / "train_val_labeled.parquet"
IN_EMBEDDINGS = DATA_DIR / "indic_sbert_embeddings_fp16.npy"
IN_REVIEW_IDS = DATA_DIR / "indic_sbert_review_ids.npy"
REPORT_JSON = ARTIFACTS_DIR / "step4c_dp_sgd_report.json"

META_COLUMNS = ["review_id", "lang_slice", "Bank_Type", "weak_label", "split_stratified", "split_temporal"]

SEED = 42
EPOCHS = 10
BATCH_SIZE = 1024
LR = 3e-3
WEIGHT_DECAY = 1e-4
DELTA = 1e-6
MAX_GRAD_NORM = 1.0
PRIMARY_ACCOUNTANT = "prv"
FALLBACK_ACCOUNTANT = "rdp"

SPLITS = {
    "split_stratified": ("train", "val"),
    "split_temporal": ("temporal_train", "temporal_val"),
}

SWEEP = [
    ("indic_sbert_nonprivate_balanced", None, "balanced"),
    ("indic_sbert_dp_eps8_balanced", 8.0, "balanced"),
    ("indic_sbert_dp_eps3_balanced", 3.0, "balanced"),
    ("indic_sbert_dp_eps1_balanced", 1.0, "balanced"),
]
UNWEIGHTED_ABLATION = [
    ("indic_sbert_nonprivate_unweighted", None, "unweighted"),
    ("indic_sbert_dp_eps3_unweighted", 3.0, "unweighted"),
]
SAVE_SPLIT = "split_stratified"
SAVE_MODELS = {name for name, _, _ in SWEEP}


class IndicSBERTDPHead(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=128, n_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def unwrap(model):
    return model._module if hasattr(model, "_module") else model


def load_inputs():
    meta = pd.read_parquet(IN_PARQUET, columns=META_COLUMNS)
    review_ids = np.load(IN_REVIEW_IDS, allow_pickle=True)
    expected = meta["review_id"].to_numpy()
    if not np.array_equal(review_ids.astype(str), expected.astype(str)):
        raise ValueError("Embedding review_ids are not aligned with train_val_labeled.parquet")

    embeddings = np.load(IN_EMBEDDINGS)
    if embeddings.shape != (len(meta), 768) or embeddings.dtype != np.float16:
        raise ValueError(f"Unexpected embedding array: shape={embeddings.shape}, dtype={embeddings.dtype}")

    unknown = set(meta["weak_label"].unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown weak labels: {unknown}")
    labels = meta["weak_label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return meta, embeddings, labels


def build_split(meta, embeddings, labels, split_col):
    train_name, val_name = SPLITS[split_col]
    train_idx = np.flatnonzero(meta[split_col].to_numpy() == train_name)
    val_idx = np.flatnonzero(meta[split_col].to_numpy() == val_name)
    return {
        "X_train": torch.from_numpy(embeddings[train_idx].astype(np.float32)),
        "y_train": torch.from_numpy(labels[train_idx]),
        "X_val": torch.from_numpy(embeddings[val_idx].astype(np.float32)),
        "y_val": labels[val_idx],
        "val_meta": meta.iloc[val_idx][["lang_slice", "Bank_Type"]].reset_index(drop=True),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
    }


def balanced_weights(y_train):
    counts = np.bincount(y_train.numpy(), minlength=len(CLASSES)).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Empty class in training split: {dict(zip(CLASSES, counts.tolist()))}")
    return torch.tensor(len(y_train) / (len(CLASSES) * counts), dtype=torch.float32)


def make_criterion(weighting, y_train):
    # Per-sample losses averaged over the batch size (not the weight sum), so each
    # example's gradient is exactly w_i * grad(l_i) before Opacus clips it.
    weights = balanced_weights(y_train) if weighting == "balanced" else None
    per_sample = nn.CrossEntropyLoss(weight=weights, reduction="none")

    def criterion(logits, targets):
        return per_sample(logits, targets).mean()

    return criterion, weights


def train_loop(model, optimizer, loader, criterion):
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            if len(xb) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()


def epsilon_spent(privacy_engine, accountant_name):
    try:
        return float(privacy_engine.get_epsilon(delta=DELTA)), accountant_name
    except Exception as exc:
        warnings.warn(f"{accountant_name} get_epsilon failed ({exc}); recomputing with RDP")
        rdp = RDPAccountant()
        rdp.history = list(privacy_engine.accountant.history)
        return float(rdp.get_epsilon(delta=DELTA)), FALLBACK_ACCOUNTANT


def fit_private(split, criterion, target_epsilon):
    last_exc = None
    for accountant_name in (PRIMARY_ACCOUNTANT, FALLBACK_ACCOUNTANT):
        set_seed()
        model = IndicSBERTDPHead()
        ModuleValidator.validate(model, strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loader = DataLoader(TensorDataset(split["X_train"], split["y_train"]), batch_size=BATCH_SIZE, shuffle=True)
        privacy_engine = PrivacyEngine(accountant=accountant_name)
        try:
            model, optimizer, loader = privacy_engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                data_loader=loader,
                target_epsilon=target_epsilon,
                target_delta=DELTA,
                epochs=EPOCHS,
                max_grad_norm=MAX_GRAD_NORM,
            )
        except Exception as exc:
            warnings.warn(f"make_private_with_epsilon failed with accountant={accountant_name}: {exc}")
            last_exc = exc
            continue

        start = time.perf_counter()
        train_loop(model, optimizer, loader, criterion)
        fit_time = time.perf_counter() - start

        eps, eps_accountant = epsilon_spent(privacy_engine, accountant_name)
        privacy = {
            "epsilon_spent": eps,
            "accountant": accountant_name,
            "epsilon_accountant": eps_accountant,
            "noise_multiplier": float(optimizer.noise_multiplier),
            "sample_rate": float(1.0 / len(loader)),
        }
        return model, fit_time, privacy
    raise RuntimeError(f"Could not attach PrivacyEngine for epsilon={target_epsilon}") from last_exc


def fit_nonprivate(split, criterion):
    set_seed()
    model = IndicSBERTDPHead()
    ModuleValidator.validate(model, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(split["X_train"], split["y_train"]), batch_size=BATCH_SIZE, shuffle=True)

    start = time.perf_counter()
    train_loop(model, optimizer, loader, criterion)
    fit_time = time.perf_counter() - start

    privacy = {
        "epsilon_spent": None,
        "accountant": None,
        "epsilon_accountant": None,
        "noise_multiplier": None,
        "sample_rate": None,
    }
    return model, fit_time, privacy


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    start = time.perf_counter()
    logits = model(X)
    elapsed = time.perf_counter() - start
    proba = torch.softmax(logits, dim=1).numpy()
    return proba, elapsed * 1000.0 / (len(X) / 1000.0)


def slice_entry(yt, yp, with_tech=True):
    labels = list(range(len(CLASSES)))
    fin_idx, tech_idx = CLASS_TO_IDX["FIN_RISK"], CLASS_TO_IDX["TECH_RISK"]
    fin_mask = yt == fin_idx
    entry = {
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0)),
        "fin_risk_recall": float((yp[fin_mask] == fin_idx).mean()) if fin_mask.any() else None,
    }
    if with_tech:
        tech_mask = yt == tech_idx
        entry["tech_risk_recall"] = float((yp[tech_mask] == tech_idx).mean()) if tech_mask.any() else None
        entry["fin_risk_support"] = int(fin_mask.sum())
        entry["tech_risk_support"] = int(tech_mask.sum())
    else:
        entry["fin_risk_support"] = int(fin_mask.sum())
    entry["support"] = int(len(yt))
    return entry


def compute_metrics(y_true, y_pred, y_proba, val_meta):
    labels = list(range(len(CLASSES)))
    pr_aucs = [
        float(average_precision_score((y_true == i).astype(int), y_proba[:, i])) if (y_true == i).any() else None
        for i in labels
    ]
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    lang_values = val_meta["lang_slice"].to_numpy()
    sector_values = val_meta["Bank_Type"].to_numpy()
    by_lang = {}
    for lang in LANG_SLICES:
        mask = lang_values == lang
        if mask.any():
            by_lang[lang] = slice_entry(y_true[mask], y_pred[mask], with_tech=True)
    by_sector = {}
    for sector in SECTORS:
        mask = sector_values == sector
        if mask.any():
            by_sector[sector] = slice_entry(y_true[mask], y_pred[mask], with_tech=False)

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_pr_auc": float(np.mean([p for p in pr_aucs if p is not None])),
        "per_class": {
            cls: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "pr_auc": pr_aucs[i],
                "support": int(support[i]),
            }
            for i, cls in enumerate(CLASSES)
        },
        "by_lang_slice": by_lang,
        "by_sector": by_sector,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist(),
    }


def run_experiment(name, target_epsilon, weighting, split_col, split):
    criterion, weights = make_criterion(weighting, split["y_train"])
    if target_epsilon is None:
        model, fit_time, privacy = fit_nonprivate(split, criterion)
    else:
        model, fit_time, privacy = fit_private(split, criterion, target_epsilon)

    base = unwrap(model)
    y_proba, inference_ms = predict_proba(base, split["X_val"])
    y_pred = y_proba.argmax(axis=1)
    metrics = compute_metrics(split["y_val"], y_pred, y_proba, split["val_meta"])

    if split_col == SAVE_SPLIT and name in SAVE_MODELS:
        torch.save(base.state_dict(), MODEL_DIR / f"{name}.pt")

    return {
        "model": name,
        "split": split_col,
        "train_rows": split["n_train"],
        "val_rows": split["n_val"],
        "class_weighting": weighting,
        "class_weights": dict(zip(CLASSES, weights.tolist())) if weights is not None else None,
        "target_epsilon": target_epsilon if target_epsilon is not None else "inf",
        "delta": DELTA if target_epsilon is not None else None,
        "max_grad_norm": MAX_GRAD_NORM if target_epsilon is not None else None,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "trainable_params": count_params(base),
        **privacy,
        "fit_time_sec": round(fit_time, 2),
        "inference_ms_per_1k": round(inference_ms, 3),
        **metrics,
    }


def fmt(value, digits=4):
    return "-" if value is None else f"{value:.{digits}f}"


def print_table(runs):
    header = (
        f"{'Model':<36} | {'Split':<16} | {'Eps Spent':>9} | {'Noise':>6} | {'Macro-F1':>8} | "
        f"{'FIN_RISK Rec':>12} | {'FIN_RISK PR-AUC':>15} | {'Hinglish F1':>11} | {'Devanagari F1':>13} | {'Fit (s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in runs:
        fin = r["per_class"]["FIN_RISK"]
        hing = r["by_lang_slice"].get("romanized_hinglish", {}).get("macro_f1")
        deva = r["by_lang_slice"].get("devanagari_mixed", {}).get("macro_f1")
        print(
            f"{r['model']:<36} | {r['split']:<16} | {fmt(r['epsilon_spent'], 3):>9} | "
            f"{fmt(r['noise_multiplier'], 3):>6} | {fmt(r['macro_f1']):>8} | {fmt(fin['recall']):>12} | "
            f"{fmt(fin['pr_auc']):>15} | {fmt(hing):>11} | {fmt(deva):>13} | {r['fit_time_sec']:>7.1f}"
        )


def main():
    warnings.filterwarnings("ignore", message=".*Secure RNG turned off.*")
    warnings.filterwarnings("ignore", message=".*Full backward hook is firing.*")
    warnings.filterwarnings("ignore", message=".*Optimal order is the largest alpha.*")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    meta, embeddings, labels = load_inputs()
    print(f"Loaded {len(meta):,} rows, embeddings {embeddings.shape} {embeddings.dtype}; review_id alignment OK")

    plan = {
        "split_stratified": SWEEP + UNWEIGHTED_ABLATION,
        "split_temporal": SWEEP,
    }

    runs = []
    for split_col, experiments in plan.items():
        split = build_split(meta, embeddings, labels, split_col)
        print(f"{split_col}: train={split['n_train']:,} val={split['n_val']:,}")
        for name, eps, weighting in experiments:
            result = run_experiment(name, eps, weighting, split_col, split)
            runs.append(result)
            print(
                f"  {name}: macro_f1={result['macro_f1']:.4f} "
                f"fin_recall={result['per_class']['FIN_RISK']['recall']:.4f} "
                f"eps_spent={fmt(result['epsilon_spent'], 3)} fit={result['fit_time_sec']:.1f}s"
            )
        del split

    report = {
        "backbone": BACKBONE,
        "inputs": {
            "labeled_parquet": IN_PARQUET.as_posix(),
            "embeddings": IN_EMBEDDINGS.as_posix(),
            "review_ids": IN_REVIEW_IDS.as_posix(),
        },
        "classes": CLASSES,
        "head": {
            "architecture": "LayerNorm(768) -> Linear(768,128) -> LayerNorm(128) -> GELU -> Linear(128,4)",
            "trainable_params": count_params(IndicSBERTDPHead()),
        },
        "training": {
            "device": "cpu",
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "loss": "CrossEntropyLoss(weight, reduction='none').mean() over batch",
            "dp": {
                "delta": DELTA,
                "max_grad_norm": MAX_GRAD_NORM,
                "accountant": PRIMARY_ACCOUNTANT,
                "fallback_accountant": FALLBACK_ACCOUNTANT,
                "sampling": "poisson",
            },
        },
        "models_dir": MODEL_DIR.as_posix(),
        "runs": runs,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Report written to {REPORT_JSON.as_posix()}\n")
    print_table(runs)


if __name__ == "__main__":
    main()
