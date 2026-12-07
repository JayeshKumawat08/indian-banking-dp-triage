import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from text_pipeline import mask_pii, normalize_text  # noqa: E402

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("data/models")
ARTIFACTS_DIR = Path("artifacts")
CONFIG_DIR = Path("configs")

GOLD_FINAL = DATA_DIR / "gold_test_final.parquet"
STEP5A_REPORT = ARTIFACTS_DIR / "step5a_agreement_and_pii_audit.json"
STEP5A_LOCKED_INPUTS = [
    DATA_DIR / "gold_to_annotate.csv",
    DATA_DIR / "gold_annotator_2.csv",
    DATA_DIR / "gold_disagreements_to_adjudicate.csv",
    DATA_DIR / "pii_positives_to_verify.csv",
    DATA_DIR / "pii_audit_to_verify.csv",
]
TRAIN_LABELED = DATA_DIR / "train_val_labeled.parquet"
TRAIN_CLEAN = DATA_DIR / "train_val_clean.parquet"
TRAIN_POOL = DATA_DIR / "train_val_pool.parquet"
MURIL_INPUT = DATA_DIR / "muril_input.parquet"
BAKEOFF_SAMPLE = DATA_DIR / "colab_bakeoff_sample.parquet"
EMBEDDING_ID_FILES = [DATA_DIR / "indic_sbert_review_ids.npy", DATA_DIR / "muril_review_ids.npy"]
TRAIN_EMBEDDINGS = DATA_DIR / "indic_sbert_embeddings_fp16.npy"
ACRONYMS_JSON = CONFIG_DIR / "fintech_acronyms.json"

STEP4A_REPORT = ARTIFACTS_DIR / "step4a_baselines_report.json"
STEP4B_META = ARTIFACTS_DIR / "step4b_indic_sbert_meta.json"
STEP4C_REPORT = ARTIFACTS_DIR / "step4c_dp_sgd_report.json"
STEP4D_REPORT = ARTIFACTS_DIR / "step4d_posthoc_calibration_report.json"
STEP4D_THRESHOLDS = ARTIFACTS_DIR / "step4d_locked_thresholds.json"

CLASSES = ["FIN_RISK", "TECH_RISK", "UI_SERVICE", "POSITIVE"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
FIN = CLASS_TO_IDX["FIN_RISK"]
SECTORS = ["Government", "Private"]
EXPECTED_GOLD_COUNTS = {"FIN_RISK": 9, "TECH_RISK": 124, "UI_SERVICE": 59, "POSITIVE": 108}
GOLD_COLUMNS = ["review_id", "raw_text", "bank", "sector", "rating", "lang_slice", "gold_label", "label_source"]

SILVER_SPLIT = "split_stratified"
N_BOOTSTRAP = 1000
SEED = 42
WILSON_Z = 1.959964
N_PARITY = 32
PARITY_MIN_COSINE = 0.9999
ENCODE_BATCH = 64

TFIDF_MODELS = {
    "logreg_clean_balanced": "TF-IDF word + LogReg",
    "linearsvm_word_char_balanced": "TF-IDF word+char + LinearSVM",
}
HEAD_MODELS = {
    "indic_sbert_nonprivate_balanced": None,
    "indic_sbert_dp_eps8_balanced": 8.0,
    "indic_sbert_dp_eps3_balanced": 3.0,
    "indic_sbert_dp_eps1_balanced": 1.0,
}
WEAK_SUPERVISION = "weak_supervision_rules"
THRESHOLD_SUFFIX = "_f2thr"


class GateError(SystemExit):
    def __init__(self, message):
        super().__init__(f"GATE FAILED: {message}")


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    with path.open(encoding="utf-8-sig") as fh:
        return json.load(fh)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def rnd(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    quant = Decimal(1).scaleb(-digits)
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def fmt(value, digits=3):
    out = rnd(value, digits)
    return "-" if out is None else f"{out:.{digits}f}"


def wilson(successes, n, z=WILSON_Z):
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def snapshot_locked_files():
    files = [GOLD_FINAL, STEP5A_REPORT] + [p for p in STEP5A_LOCKED_INPUTS if p.exists()]
    return {p.as_posix(): sha256(p) for p in files}


def verify_gold_hash(report_5a):
    recorded = report_5a.get("gold", {}).get("sha256")
    if not recorded:
        raise GateError(f"{STEP5A_REPORT.as_posix()} has no gold.sha256 entry")
    actual = sha256(GOLD_FINAL)
    if actual != recorded:
        raise GateError(f"SHA-256 mismatch for {GOLD_FINAL.as_posix()}: recorded {recorded}, actual {actual}")
    print(f"SHA-256 gate: PASS ({actual})")
    return {"path": GOLD_FINAL.as_posix(), "recorded": recorded, "actual": actual, "status": "PASS"}


def load_gold(report_5a):
    gold = pd.read_parquet(GOLD_FINAL)
    missing = [c for c in GOLD_COLUMNS if c not in gold.columns]
    if missing:
        raise GateError(f"gold parquet is missing columns {missing}")
    if gold["review_id"].duplicated().any():
        raise GateError("gold parquet has duplicate review_id values")
    unknown = sorted(set(gold["gold_label"]) - set(CLASSES))
    if unknown:
        raise GateError(f"gold parquet has unknown labels {unknown}")

    counts = {c: int((gold["gold_label"] == c).sum()) for c in CLASSES}
    if len(gold) != sum(EXPECTED_GOLD_COUNTS.values()) or counts != EXPECTED_GOLD_COUNTS:
        raise GateError(f"gold class counts {counts} (n={len(gold)}) differ from expected {EXPECTED_GOLD_COUNTS}")
    recorded = report_5a["gold"].get("class_distribution", {})
    if {c: recorded.get(c) for c in CLASSES} != counts or report_5a["gold"].get("rows") != len(gold):
        raise GateError(f"gold class counts {counts} disagree with the Step 5A report {recorded}")
    unknown_sector = sorted(set(gold["sector"]) - set(SECTORS))
    if unknown_sector:
        raise GateError(f"gold parquet has unknown sectors {unknown_sector}")
    print(f"Class-count gate: PASS (n={len(gold)}, {counts})")
    return gold.reset_index(drop=True), counts


def normalize_for_dedup(text):
    return " ".join(str(text).lower().split())


def check_leakage(gold):
    gold_ids = set(gold["review_id"])
    checks = []

    def record(source, ids):
        overlap = sorted(gold_ids & set(map(str, ids)))
        checks.append({"source": source, "kind": "review_id", "rows": len(ids),
                       "overlap": len(overlap), "overlap_ids": overlap[:20]})

    labeled = pd.read_parquet(TRAIN_LABELED, columns=["review_id", "split_stratified", "split_temporal"])
    for col in ["split_stratified", "split_temporal"]:
        for value in sorted(labeled[col].unique()):
            record(f"{TRAIN_LABELED.as_posix()}[{col}=={value}]", labeled.loc[labeled[col] == value, "review_id"])
    for path in [TRAIN_CLEAN, TRAIN_POOL, MURIL_INPUT]:
        record(path.as_posix(), pd.read_parquet(path, columns=["review_id"])["review_id"])
    for path in EMBEDDING_ID_FILES:
        record(path.as_posix(), np.load(path, allow_pickle=True))

    pool_text = pd.read_parquet(TRAIN_POOL, columns=["content"])["content"].map(normalize_for_dedup)
    overlap = gold["raw_text"].map(normalize_for_dedup).isin(set(pool_text))
    checks.append({"source": f"{TRAIN_POOL.as_posix()}[content]", "kind": "normalized_raw_text",
                   "rows": len(pool_text), "overlap": int(overlap.sum()),
                   "overlap_ids": gold.loc[overlap, "review_id"].tolist()[:20]})
    bakeoff = set(pd.read_parquet(BAKEOFF_SAMPLE, columns=["clean_text"])["clean_text"])
    overlap = gold["clean_text"].isin(bakeoff)
    checks.append({"source": f"{BAKEOFF_SAMPLE.as_posix()}[clean_text]", "kind": "exact_clean_text",
                   "rows": len(bakeoff), "overlap": int(overlap.sum()),
                   "overlap_ids": gold.loc[overlap, "review_id"].tolist()[:20]})

    leaks = [c for c in checks if c["overlap"] > 0]
    for c in checks:
        print(f"  {c['kind']:<20} {c['source']:<70} rows={c['rows']:>7,} overlap={c['overlap']}")
    if leaks:
        raise GateError("gold rows overlap training/validation data: "
                        + "; ".join(f"{c['source']} ({c['overlap']}: {c['overlap_ids'][:5]})" for c in leaks))
    print(f"Zero-leakage gate: PASS ({len(checks)} sources, 0 overlapping gold rows)")
    return {"status": "PASS", "gold_rows": len(gold_ids), "checks": checks}


def add_text_features(gold):
    acronyms = read_json(ACRONYMS_JSON)
    masked = [mask_pii(t)[0] for t in gold["raw_text"]]
    gold["masked_text"] = masked
    gold["clean_text"] = [normalize_text(t, acronyms)[0] for t in masked]
    return gold


def silver_labels(gold):
    weak = load_module("weak_labels", "03_weak_labels_and_splits.py")
    compiled = weak.compile_patterns(weak.load_rules())
    haystack = gold["masked_text"].fillna("") + "\n" + gold["clean_text"].fillna("")
    labels, sources, triggers = weak.classify_texts(haystack, gold["rating"].astype(int).to_numpy(), compiled)
    return np.array([CLASS_TO_IDX[label] for label in labels]), sources, triggers


def cached_revision(repo_id):
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


class SentenceEncoder:
    def __init__(self, meta):
        from transformers import AutoModel, AutoTokenizer
        import transformers

        if meta.get("pooling") != "attention_masked_mean_l2_normalized":
            raise GateError(f"unsupported pooling in {STEP4B_META.as_posix()}: {meta.get('pooling')}")
        self.name = meta["model_name"]
        self.max_length = int(meta["max_length"])
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.name, local_files_only=True)
            self.model = AutoModel.from_pretrained(self.name, local_files_only=True).eval()
        except OSError:
            self.tokenizer = AutoTokenizer.from_pretrained(self.name)
            self.model = AutoModel.from_pretrained(self.name).eval()
        self.info = {
            "model_name": self.name,
            "revision": cached_revision(self.name),
            "transformers_version": transformers.__version__,
            "pooling": meta["pooling"],
            "max_length": self.max_length,
            "dtype_cast": "float16 -> float32, matching the stored training embeddings",
        }

    @torch.no_grad()
    def encode(self, texts):
        out = []
        for start in range(0, len(texts), ENCODE_BATCH):
            batch = self.tokenizer(list(texts[start:start + ENCODE_BATCH]), padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.concatenate(out).astype(np.float16).astype(np.float32)


def check_embedding_parity(encoder):
    ids = np.load(EMBEDDING_ID_FILES[0], allow_pickle=True).astype(str)
    texts = pd.read_parquet(TRAIN_LABELED, columns=["review_id", "clean_text"])
    if not np.array_equal(texts["review_id"].to_numpy().astype(str), ids):
        raise GateError("indic_sbert_review_ids.npy is not aligned with train_val_labeled.parquet")
    rows = np.sort(np.random.default_rng(SEED).choice(len(texts), N_PARITY, replace=False))
    stored = np.load(TRAIN_EMBEDDINGS, mmap_mode="r")[rows].astype(np.float32)
    local = encoder.encode(texts["clean_text"].iloc[rows].tolist())
    cosine = (local * stored).sum(1) / (np.linalg.norm(local, axis=1) * np.linalg.norm(stored, axis=1))
    result = {"rows": N_PARITY, "min_cosine": float(cosine.min()), "mean_cosine": float(cosine.mean()),
              "max_abs_diff": float(np.abs(local - stored).max()), "threshold": PARITY_MIN_COSINE}
    if cosine.min() < PARITY_MIN_COSINE:
        raise GateError(f"local Indic-SBERT encodings do not reproduce the stored training embeddings: {result}")
    print(f"Embedding-parity gate: PASS (min cosine {cosine.min():.6f} over {N_PARITY} training rows)")
    return {**result, "status": "PASS"}


def silver_references():
    step4a = read_json(STEP4A_REPORT)
    step4c = read_json(STEP4C_REPORT)
    step4d = read_json(STEP4D_REPORT)
    refs, epsilon = {}, {}

    def ref(metrics, source):
        return {"macro_f1": metrics["macro_f1"], "fin_risk_recall": metrics["per_class"]["FIN_RISK"]["recall"],
                "source": source}

    for name, exp in step4a["experiments"].items():
        refs[name] = ref(exp["splits"][SILVER_SPLIT], f"{STEP4A_REPORT.as_posix()} {SILVER_SPLIT} val (argmax)")
    for run in step4c["runs"]:
        if run["split"] == SILVER_SPLIT:
            refs[run["model"]] = ref(run, f"{STEP4C_REPORT.as_posix()} {SILVER_SPLIT} val (argmax)")
            epsilon[run["model"]] = run.get("epsilon_spent")
    for name, model in step4d["models"].items():
        refs[name + THRESHOLD_SUFFIX] = ref(
            model["holdout"]["f2_opt"]["metrics"],
            f"{STEP4D_REPORT.as_posix()} holdout half, F2 threshold selected on calibration half",
        )
    silver_only = sorted(set(step4a["experiments"]) - set(TFIDF_MODELS)) + sorted(
        {r["model"] for r in step4c["runs"]} - set(HEAD_MODELS))
    temporal_only = sorted({r["model"] for r in step4c["runs"] if r["split"] != SILVER_SPLIT})
    return refs, epsilon, silver_only, temporal_only


def threshold_predict(proba, threshold):
    others = proba.copy()
    others[:, FIN] = -np.inf
    return np.where(proba[:, FIN] >= threshold, FIN, others.argmax(axis=1))


def load_systems(gold, encoder_meta):
    refs, epsilon_spent, silver_only, temporal_only = silver_references()
    thresholds = read_json(STEP4D_THRESHOLDS)["thresholds"]
    if read_json(STEP4D_THRESHOLDS)["labels"] != CLASSES:
        raise GateError(f"{STEP4D_THRESHOLDS.as_posix()} uses a different class order")
    systems, missing, failed = [], [], []
    inventory = {"expected": [], "unrecognized_files": []}

    silver_pred, sources, triggers = silver_labels(gold)
    systems.append({"name": WEAK_SUPERVISION, "display": "Weak-supervision rules (silver)",
                    "family": "weak_supervision", "private": False, "target_epsilon": None, "epsilon_spent": None,
                    "decision_rule": "ordered keyword rules + rating fallback (Step 03)", "fin_threshold": None,
                    "checkpoint": "configs/weak_label_rules.json", "pred": silver_pred, "proba": None,
                    "silver": None})

    for name, display in TFIDF_MODELS.items():
        path = MODEL_DIR / f"{name}.joblib"
        inventory["expected"].append(path.as_posix())
        if not path.exists():
            missing.append({"model": name, "path": path.as_posix(), "reason": "checkpoint file not found"})
            continue
        try:
            pipe = joblib.load(path)
            if list(pipe.classes_) != list(range(len(CLASSES))):
                raise ValueError(f"unexpected classes_ {pipe.classes_}")
            proba = pipe.predict_proba(gold["clean_text"])
        except Exception as exc:
            failed.append({"model": name, "path": path.as_posix(), "error": f"{type(exc).__name__}: {exc}"})
            continue
        systems.append({"name": name, "display": display, "family": "tfidf_linear", "private": False,
                        "target_epsilon": None, "epsilon_spent": None, "decision_rule": "argmax",
                        "fin_threshold": None, "checkpoint": path.as_posix(), "pred": proba.argmax(axis=1),
                        "proba": proba, "silver": refs.get(name)})

    head_paths = {name: MODEL_DIR / f"{name}.pt" for name in HEAD_MODELS}
    inventory["expected"] += [p.as_posix() for p in head_paths.values()]
    available = {n: p for n, p in head_paths.items() if p.exists()}
    missing += [{"model": n, "path": p.as_posix(), "reason": "checkpoint file not found"}
                for n, p in head_paths.items() if n not in available]
    embedding_info = parity = None
    if available:
        encoder = SentenceEncoder(encoder_meta)
        parity = check_embedding_parity(encoder)
        X = torch.from_numpy(encoder.encode(gold["clean_text"].tolist()))
        embedding_info = {**encoder.info, "rows": int(X.shape[0])}
        Head = load_module("dp_sweep", "04c_dp_sgd_sweep.py").IndicSBERTDPHead
        for name, path in available.items():
            target = HEAD_MODELS[name]
            try:
                head = Head()
                head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
                head.eval()
                with torch.no_grad():
                    proba = torch.softmax(head(X), dim=1).numpy().astype(np.float64)
            except Exception as exc:
                failed.append({"model": name, "path": path.as_posix(), "error": f"{type(exc).__name__}: {exc}"})
                continue
            label = "non-private" if target is None else "DP"
            common = {"family": "indic_sbert_head", "private": target is not None, "target_epsilon": target,
                      "epsilon_spent": epsilon_spent.get(name), "checkpoint": path.as_posix(), "proba": proba}
            systems.append({"name": name, "display": f"Indic-SBERT head ({label})", **common,
                            "decision_rule": "argmax", "fin_threshold": None, "pred": proba.argmax(axis=1),
                            "silver": refs.get(name)})
            if name not in thresholds:
                missing.append({"model": name + THRESHOLD_SUFFIX, "path": STEP4D_THRESHOLDS.as_posix(),
                                "reason": "no locked FIN_RISK threshold"})
                continue
            t = float(thresholds[name]["fin_threshold"])
            systems.append({"name": name + THRESHOLD_SUFFIX, "display": f"Indic-SBERT head ({label}) + F2 threshold",
                            **common, "decision_rule": "p(FIN_RISK) >= t else argmax of rest (Step 4D, F2)",
                            "fin_threshold": t, "pred": threshold_predict(proba, t),
                            "silver": refs.get(name + THRESHOLD_SUFFIX)})

    known = {Path(p).name for p in inventory["expected"]}
    inventory["unrecognized_files"] = sorted(p.as_posix() for p in MODEL_DIR.glob("*")
                                             if p.is_file() and p.name not in known)
    inventory["silver_only_no_checkpoint"] = silver_only
    inventory["silver_only_note"] = (f"trained and scored on silver in Steps 4A/4C, but the training scripts save "
                                     f"checkpoints only for the {SILVER_SPLIT} runs of the listed models")
    inventory["temporal_split_runs_no_checkpoint"] = temporal_only
    rule_sources = pd.Series(sources, name="rule_source")
    return systems, missing, failed, inventory, embedding_info, parity, rule_sources, triggers


def point_metrics(y, pred, proba=None):
    labels = list(range(len(CLASSES)))
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    per_class = {}
    for i, cls in enumerate(CLASSES):
        tp = int(cm[i, i])
        lo, hi = wilson(tp, int(support[i]))
        per_class[cls] = {
            "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i]),
            "tp": tp, "fp": int(cm[:, i].sum() - tp), "fn": int(cm[i, :].sum() - tp),
            "predicted": int(cm[:, i].sum()), "recall_ci95_wilson": [lo, hi],
            "pr_auc": (float(average_precision_score(y == i, proba[:, i])) if proba is not None else None),
        }
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred, labels=labels)),
        "per_class": per_class,
        "confusion_matrix": {"rows": "gold", "cols": "predicted", "labels": CLASSES, "matrix": cm.tolist()},
    }


def bootstrap_indices(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for c in range(len(CLASSES)):
        members = np.flatnonzero(y == c)
        blocks.append(members[rng.integers(0, len(members), size=(n_boot, len(members)))])
    return np.concatenate(blocks, axis=1)


def batch_confusion(y_rs, p_rs, weights=None):
    k = len(CLASSES)
    n_boot = y_rs.shape[0]
    codes = (y_rs * k + p_rs) + (np.arange(n_boot)[:, None] * k * k)
    flat = np.bincount(codes.ravel(), weights=None if weights is None else weights.ravel(),
                       minlength=n_boot * k * k)
    return flat.reshape(n_boot, k, k)


def metrics_from_confusion(cm, present_only=False):
    tp = np.diagonal(cm, axis1=1, axis2=2)
    support = cm.sum(axis=2)
    predicted = cm.sum(axis=1)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support > 0)
    n = support.sum(axis=1)
    if present_only:
        present = support > 0
        macro = np.where(present, f1, 0).sum(axis=1) / np.maximum(present.sum(axis=1), 1)
    else:
        macro = f1.mean(axis=1)
    return {
        "macro_f1": macro,
        "weighted_f1": (f1 * support).sum(axis=1) / np.maximum(n, 1),
        "accuracy": tp.sum(axis=1) / np.maximum(n, 1),
        "fin_risk_recall": recall[:, FIN],
        "fin_risk_f1": f1[:, FIN],
    }


def percentile_ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_block(y, pred, idx):
    dist = metrics_from_confusion(batch_confusion(y[idx], pred[idx]))
    return dist, {k: {"ci95": percentile_ci(v), "se": float(v.std(ddof=1))} for k, v in dist.items()}


def sector_metrics(y, pred, sector, idx):
    out = {}
    boot = {}
    for s in SECTORS:
        mask = sector == s
        yt, yp = y[mask], pred[mask]
        present = sorted(set(yt.tolist()))
        fin_mask = yt == FIN
        k_fin = int((yp[fin_mask] == FIN).sum())
        lo, hi = wilson(k_fin, int(fin_mask.sum()))
        out[s] = {
            "n": int(mask.sum()),
            "fin_risk_support": int(fin_mask.sum()),
            "classes_present": [CLASSES[c] for c in present],
            "macro_f1": float(f1_score(yt, yp, average="macro", labels=present, zero_division=0)),
            "weighted_f1": float(f1_score(yt, yp, average="weighted", labels=present, zero_division=0)),
            "accuracy": float(accuracy_score(yt, yp)),
            "fin_risk_recall": (k_fin / fin_mask.sum()) if fin_mask.any() else None,
            "fin_risk_tp": k_fin,
            "fin_risk_recall_ci95_wilson": [lo, hi],
        }
        weights = mask[idx].astype(float)
        boot[s] = metrics_from_confusion(batch_confusion(y[idx], pred[idx], weights), present_only=True)["macro_f1"]
    gap = out["Government"]["macro_f1"] - out["Private"]["macro_f1"]
    gap_dist = boot["Government"] - boot["Private"]
    return out, {"government_minus_private": gap, "absolute": abs(gap),
                 "government_minus_private_ci95_bootstrap": percentile_ci(gap_dist)}


def significance(systems, baseline, y, idx, boot_dists):
    base = next(s for s in systems if s["name"] == baseline)
    base_correct = base["pred"] == y
    rows = []
    for s in systems:
        if s["name"] == baseline:
            continue
        delta = boot_dists[s["name"]]["macro_f1"] - boot_dists[baseline]["macro_f1"]
        n_boot = len(delta)
        p_boot = min(1.0, 2 * min((1 + (delta <= 0).sum()) / (n_boot + 1), (1 + (delta >= 0).sum()) / (n_boot + 1)))
        correct = s["pred"] == y
        b = int((base_correct & ~correct).sum())
        c = int((~base_correct & correct).sum())
        p_mcnemar = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
        rows.append({
            "model": s["name"], "baseline": baseline,
            "delta_macro_f1": s["metrics"]["macro_f1"] - base["metrics"]["macro_f1"],
            "delta_macro_f1_ci95": percentile_ci(delta),
            "p_bootstrap": float(p_boot),
            "mcnemar_b_baseline_only_correct": b,
            "mcnemar_c_model_only_correct": c,
            "p_mcnemar_exact": p_mcnemar,
        })
    if rows:
        for key in ["p_bootstrap", "p_mcnemar_exact"]:
            for row, adj in zip(rows, holm(np.array([r[key] for r in rows]))):
                row[f"{key}_holm"] = float(adj)
    return rows


def pick_baseline(systems, override):
    names = [s["name"] for s in systems]
    if override:
        if override not in names:
            raise GateError(f"--baseline {override} is not an evaluated model; choose from {names}")
        return override, "cli_override"
    candidates = [s for s in systems if not s["private"] and s["family"] != "weak_supervision"]
    if not candidates:
        raise GateError("no non-private trained model was evaluated, so no baseline is available")
    return max(candidates, key=lambda s: s["metrics"]["macro_f1"])["name"], "best_non_dp_gold_macro_f1"


def silver_audit(y, systems, rule_sources):
    weak = next(s for s in systems if s["name"] == WEAK_SUPERVISION)
    by_source = []
    for source, group in rule_sources.groupby(rule_sources):
        rows = group.index.to_numpy()
        k = int((weak["pred"][rows] == y[rows]).sum())
        lo, hi = wilson(k, len(rows))
        by_source.append({"rule_source": source, "n": len(rows), "silver_label": CLASSES[int(weak["pred"][rows][0])],
                          "agree_with_gold": k, "precision": k / len(rows), "precision_ci95_wilson": [lo, hi]})
    by_source.sort(key=lambda r: -r["n"])
    return {"metrics": weak["metrics"], "bootstrap": weak["bootstrap"],
            "by_rule_source": by_source,
            "interpretation": "agreement of the Step 03 weak-label rules with human gold; 1 - accuracy bounds the "
                              "silver label noise the models were trained and silver-evaluated on"}


def write_error_analysis(gold, systems, y, out_dir):
    root = out_dir / "step5b_error_analysis"
    if root.exists():
        shutil.rmtree(root)
    columns = ["review_id", "sector", "bank", "rating", "lang_slice", "label_source", "gold_label", "pred_label",
               "silver_label", "p_fin_risk", "masked_text"]
    silver = next(s for s in systems if s["name"] == WEAK_SUPERVISION)["pred"]
    summary = {}
    for s in systems:
        frame = gold[["review_id", "sector", "bank", "rating", "lang_slice", "label_source", "gold_label",
                      "masked_text"]].copy()
        frame["pred_label"] = [CLASSES[i] for i in s["pred"]]
        frame["silver_label"] = [CLASSES[i] for i in silver]
        frame["p_fin_risk"] = s["proba"][:, FIN].round(6) if s["proba"] is not None else np.nan
        frame = frame[columns]
        wrong = s["pred"] != y
        fin_fn = (y == FIN) & (s["pred"] != FIN)
        fin_fp = (y != FIN) & (s["pred"] == FIN)
        fin = frame[fin_fn | fin_fp].copy()
        fin.insert(0, "error_type", np.where(fin_fn[fin_fn | fin_fp], "FN", "FP"))
        target = root / s["name"]
        target.mkdir(parents=True, exist_ok=True)
        frame[wrong].to_csv(target / "misclassified.csv", index=False, encoding="utf-8")
        fin.sort_values(["error_type", "review_id"]).to_csv(target / "fin_risk_errors.csv", index=False,
                                                            encoding="utf-8")
        summary[s["name"]] = {"dir": target.as_posix(), "misclassified": int(wrong.sum()),
                              "fin_risk_fn": int(fin_fn.sum()), "fin_risk_fp": int(fin_fp.sum())}
    return summary


def leaderboard_rows(systems, sectors):
    rows = []
    for s in systems:
        m, b = s["metrics"], s["bootstrap"]
        fin = m["per_class"]["FIN_RISK"]
        silver = s["silver"]
        rows.append({
            "model": s["name"], "display_name": s["display"], "family": s["family"], "private": s["private"],
            "target_epsilon": "inf" if s["target_epsilon"] is None and s["family"] == "indic_sbert_head"
            else s["target_epsilon"],
            "epsilon_spent": s["epsilon_spent"], "decision_rule": s["decision_rule"],
            "fin_threshold": s["fin_threshold"],
            "macro_f1": m["macro_f1"], "macro_f1_ci_lo": b["macro_f1"]["ci95"][0],
            "macro_f1_ci_hi": b["macro_f1"]["ci95"][1],
            "weighted_f1": m["weighted_f1"], "weighted_f1_ci_lo": b["weighted_f1"]["ci95"][0],
            "weighted_f1_ci_hi": b["weighted_f1"]["ci95"][1],
            "accuracy": m["accuracy"], "accuracy_ci_lo": b["accuracy"]["ci95"][0],
            "accuracy_ci_hi": b["accuracy"]["ci95"][1],
            "cohen_kappa": m["cohen_kappa"],
            "fin_risk_precision": fin["precision"], "fin_risk_recall": fin["recall"],
            "fin_risk_tp": fin["tp"], "fin_risk_support": fin["support"], "fin_risk_predicted": fin["predicted"],
            "fin_risk_recall_boot_lo": b["fin_risk_recall"]["ci95"][0],
            "fin_risk_recall_boot_hi": b["fin_risk_recall"]["ci95"][1],
            "fin_risk_recall_wilson_lo": fin["recall_ci95_wilson"][0],
            "fin_risk_recall_wilson_hi": fin["recall_ci95_wilson"][1],
            "fin_risk_f1": fin["f1"], "fin_risk_f1_ci_lo": b["fin_risk_f1"]["ci95"][0],
            "fin_risk_f1_ci_hi": b["fin_risk_f1"]["ci95"][1], "fin_risk_pr_auc": fin["pr_auc"],
            "silver_macro_f1": silver["macro_f1"] if silver else None,
            "silver_to_gold_delta_macro_f1": (m["macro_f1"] - silver["macro_f1"]) if silver else None,
            "silver_fin_risk_recall": silver["fin_risk_recall"] if silver else None,
            "silver_source": silver["source"] if silver else None,
            "sector_gap_gov_minus_pvt_macro_f1": sectors[s["name"]]["gap"]["government_minus_private"],
            "sector_gap_abs_macro_f1": sectors[s["name"]]["gap"]["absolute"],
        })
    frame = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable").reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def per_class_rows(systems):
    rows = []
    for s in systems:
        for cls, m in s["metrics"]["per_class"].items():
            rows.append({"model": s["name"], "class": cls, "precision": m["precision"], "recall": m["recall"],
                         "f1": m["f1"], "support": m["support"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                         "predicted": m["predicted"], "recall_wilson_lo": m["recall_ci95_wilson"][0],
                         "recall_wilson_hi": m["recall_ci95_wilson"][1], "pr_auc": m["pr_auc"]})
    return pd.DataFrame(rows)


def sector_rows(systems, sectors):
    rows = []
    for s in systems:
        entry = sectors[s["name"]]
        for sector in SECTORS:
            m = entry["slices"][sector]
            rows.append({"model": s["name"], "target_epsilon": s["target_epsilon"], "sector": sector, "n": m["n"],
                         "fin_risk_support": m["fin_risk_support"], "macro_f1": m["macro_f1"],
                         "weighted_f1": m["weighted_f1"], "accuracy": m["accuracy"],
                         "fin_risk_recall": m["fin_risk_recall"], "fin_risk_tp": m["fin_risk_tp"],
                         "fin_risk_recall_wilson_lo": m["fin_risk_recall_ci95_wilson"][0],
                         "fin_risk_recall_wilson_hi": m["fin_risk_recall_ci95_wilson"][1],
                         "gap_gov_minus_pvt_macro_f1": entry["gap"]["government_minus_private"],
                         "gap_abs_macro_f1": entry["gap"]["absolute"],
                         "gap_ci_lo": entry["gap"]["government_minus_private_ci95_bootstrap"][0],
                         "gap_ci_hi": entry["gap"]["government_minus_private_ci95_bootstrap"][1]})
    return pd.DataFrame(rows)


def significance_rows(tests):
    return pd.DataFrame([{**{k: v for k, v in t.items() if k != "delta_macro_f1_ci95"},
                          "delta_ci_lo": t["delta_macro_f1_ci95"][0], "delta_ci_hi": t["delta_macro_f1_ci95"][1]}
                         for t in tests])


def latex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def fmt_p(p, latex=False):
    if p is None:
        return "--"
    if p < 0.001:
        return r"$<$0.001" if latex else "<0.001"
    return fmt(p, 3)


def write_latex(path, systems, sectors, tests, baseline, n_boot, counts):
    order = {"weak_supervision": 0, "tfidf_linear": 1, "indic_sbert_head": 2}

    def key(s):
        eps = math.inf if s["target_epsilon"] is None else s["target_epsilon"]
        return (order[s["family"]], s["fin_threshold"] is not None, -eps, s["name"])

    ranked = sorted(systems, key=key)
    tests_by = {t["model"]: t for t in tests}
    best = max(s["metrics"]["macro_f1"] for s in systems if s["family"] != "weak_supervision")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Evaluation on the human-verified Gold Test Set ($n=%d$; FIN\_RISK $n=%d$). "
        r"Brackets: 95\%% stratified bootstrap CI (%d resamples) for Macro-F1 and Wilson 95\%% CI for FIN\_RISK "
        r"recall. $\Delta$: Gold minus silver Macro-F1. $p$: two-sided paired bootstrap and exact McNemar "
        r"tests against %s.}" % (sum(counts.values()), counts["FIN_RISK"], n_boot,
                                 latex_escape(next(s["display"] for s in systems if s["name"] == baseline))),
        r"\label{tab:gold_eval}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Model & $\varepsilon$ & Silver M-F1 & Gold M-F1 [95\% CI] & $\Delta$ & Acc. & "
        r"FIN\_RISK Rec. [Wilson] & $|$Gov$-$Pvt$|$ & $p_{\mathrm{boot}}$ & $p_{\mathrm{McN}}$ \\",
        r"\midrule",
    ]
    previous = None
    for s in ranked:
        group = (s["family"], s["fin_threshold"] is not None)
        if previous is not None and group != previous:
            lines.append(r"\midrule")
        previous = group
        m, b = s["metrics"], s["bootstrap"]
        fin = m["per_class"]["FIN_RISK"]
        eps = "--" if s["family"] != "indic_sbert_head" else (
            r"$\infty$" if s["target_epsilon"] is None else f"{s['target_epsilon']:g}")
        gold_mf1 = fmt(m["macro_f1"])
        if s["family"] != "weak_supervision" and rnd(m["macro_f1"]) == rnd(best):
            gold_mf1 = r"\textbf{%s}" % gold_mf1
        silver = s["silver"]
        lo, hi = fin["recall_ci95_wilson"]
        test = tests_by.get(s["name"])
        name = latex_escape(s["display"]) + (r"$^{\dagger}$" if s["name"] == baseline else "")
        lines.append(" & ".join([
            name, eps,
            fmt(silver["macro_f1"]) if silver else "--",
            f"{gold_mf1} [{fmt(b['macro_f1']['ci95'][0])}, {fmt(b['macro_f1']['ci95'][1])}]",
            f"{rnd(m['macro_f1'] - silver['macro_f1']):+.3f}" if silver else "--",
            fmt(m["accuracy"]),
            f"{fmt(fin['recall'])} ({fin['tp']}/{fin['support']}) [{fmt(lo)}, {fmt(hi)}]",
            fmt(sectors[s["name"]]["gap"]["absolute"]),
            fmt_p(test["p_bootstrap"], latex=True) if test else "--",
            fmt_p(test["p_mcnemar_exact"], latex=True) if test else "--",
        ]) + r" \\")
    lines += [
        r"\bottomrule",
        r"\multicolumn{10}{l}{$^{\dagger}$Baseline for significance tests. Silver M-F1 is the stratified "
        r"weak-label validation score from training time.} \\",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_reports(board, per_class, sector_frame, tests, missing, failed, inventory):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 40)

    print("\nLEADERBOARD (Gold, n=300, sorted by Macro-F1)")
    view = pd.DataFrame({
        "#": board["rank"], "model": board["model"], "eps": board["target_epsilon"].fillna("-"),
        "Macro-F1 [95% CI]": [f"{fmt(r.macro_f1)} [{fmt(r.macro_f1_ci_lo)}, {fmt(r.macro_f1_ci_hi)}]"
                              for r in board.itertuples()],
        "W-F1": board["weighted_f1"].map(fmt), "Acc": board["accuracy"].map(fmt),
        "kappa": board["cohen_kappa"].map(fmt),
        "FIN rec": [f"{fmt(r.fin_risk_recall)} ({r.fin_risk_tp}/{r.fin_risk_support})" for r in board.itertuples()],
        "FIN F1": board["fin_risk_f1"].map(fmt),
        "Silver M-F1": board["silver_macro_f1"].map(fmt),
        "Delta": [("-" if pd.isna(v) else f"{rnd(v):+.3f}") for v in board["silver_to_gold_delta_macro_f1"]],
    })
    print(view.to_string(index=False))

    print("\nFIN_RISK PER-CLASS (support 9; each review = 11.1 pp recall)")
    fin = per_class[per_class["class"] == "FIN_RISK"]
    print(pd.DataFrame({
        "model": fin["model"], "P": fin["precision"].map(fmt), "R": fin["recall"].map(fmt),
        "F1": fin["f1"].map(fmt), "TP": fin["tp"], "FP": fin["fp"], "FN": fin["fn"],
        "Recall Wilson 95% CI": [f"[{fmt(a)}, {fmt(b)}]" for a, b in zip(fin["recall_wilson_lo"],
                                                                          fin["recall_wilson_hi"])],
        "PR-AUC": fin["pr_auc"].map(fmt),
    }).to_string(index=False))

    print("\nSECTOR BREAKDOWN (Government vs Private)")
    print(pd.DataFrame({
        "model": sector_frame["model"], "sector": sector_frame["sector"], "n": sector_frame["n"],
        "FIN n": sector_frame["fin_risk_support"], "Macro-F1": sector_frame["macro_f1"].map(fmt),
        "W-F1": sector_frame["weighted_f1"].map(fmt), "Acc": sector_frame["accuracy"].map(fmt),
        "FIN rec": [f"{fmt(r)} ({t}/{n})" for r, t, n in zip(sector_frame["fin_risk_recall"],
                                                            sector_frame["fin_risk_tp"],
                                                            sector_frame["fin_risk_support"])],
        "Gov-Pvt gap [95% CI]": [f"{rnd(g):+.3f} [{fmt(a)}, {fmt(b)}]" for g, a, b in
                                 zip(sector_frame["gap_gov_minus_pvt_macro_f1"], sector_frame["gap_ci_lo"],
                                     sector_frame["gap_ci_hi"])],
    }).to_string(index=False))

    if tests:
        print(f"\nPAIRED SIGNIFICANCE vs {tests[0]['baseline']}")
        print(pd.DataFrame({
            "model": [t["model"] for t in tests],
            "dMacro-F1 [95% CI]": [f"{rnd(t['delta_macro_f1']):+.3f} [{fmt(t['delta_macro_f1_ci95'][0])}, "
                                   f"{fmt(t['delta_macro_f1_ci95'][1])}]" for t in tests],
            "p_boot": [fmt_p(t["p_bootstrap"]) for t in tests],
            "p_boot Holm": [fmt_p(t["p_bootstrap_holm"]) for t in tests],
            "b": [t["mcnemar_b_baseline_only_correct"] for t in tests],
            "c": [t["mcnemar_c_model_only_correct"] for t in tests],
            "p_McNemar": [fmt_p(t["p_mcnemar_exact"]) for t in tests],
            "p_McN Holm": [fmt_p(t["p_mcnemar_exact_holm"]) for t in tests],
        }).to_string(index=False))

    print("\nMODEL INVENTORY")
    print(f"  missing checkpoints: {missing if missing else 'none'}")
    print(f"  failed to load: {failed if failed else 'none'}")
    print(f"  unrecognized files in {MODEL_DIR.as_posix()}: {inventory['unrecognized_files'] or 'none'}")
    print(f"  silver-only runs without checkpoints (not evaluable): {inventory['silver_only_no_checkpoint']}")


def parse_args():
    parser = argparse.ArgumentParser(description="Step 5B: evaluate silver labels and trained models on the "
                                                 "locked human Gold Test Set.")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP, help="stratified bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED, help="bootstrap seed (shared indices across models)")
    parser.add_argument("--baseline", default=None,
                        help="model name for paired tests (default: best non-DP model by gold Macro-F1)")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR, help="output directory for Step 5B artifacts")
    args = parser.parse_args()
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100")
    return args


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    locked_before = snapshot_locked_files()
    report_5a = read_json(STEP5A_REPORT)
    hash_gate = verify_gold_hash(report_5a)
    gold, counts = load_gold(report_5a)
    gold = add_text_features(gold)
    print("Zero-leakage gate:")
    leakage_gate = check_leakage(gold)

    y = gold["gold_label"].map(CLASS_TO_IDX).to_numpy()
    sector = gold["sector"].to_numpy()
    systems, missing, failed, inventory, embedding_info, parity, rule_sources, triggers = load_systems(
        gold, read_json(STEP4B_META))

    idx = bootstrap_indices(y, args.n_bootstrap, args.seed)
    boot_dists, sectors = {}, {}
    for s in systems:
        s["metrics"] = point_metrics(y, s["pred"], s["proba"])
        dist, s["bootstrap"] = bootstrap_block(y, s["pred"], idx)
        full = metrics_from_confusion(confusion_matrix(y, s["pred"], labels=range(len(CLASSES)))[None])
        for key in ["macro_f1", "weighted_f1", "accuracy"]:
            if not np.isclose(full[key][0], s["metrics"][key]):
                raise RuntimeError(f"vectorized {key} disagrees with sklearn for {s['name']}")
        boot_dists[s["name"]] = dist
        slices, gap = sector_metrics(y, s["pred"], sector, idx)
        sectors[s["name"]] = {"slices": slices, "gap": gap}

    baseline, baseline_rule = pick_baseline(systems, args.baseline)
    tests = significance(systems, baseline, y, idx, boot_dists)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = write_error_analysis(gold, systems, y, out_dir)
    board = leaderboard_rows(systems, sectors)
    per_class = per_class_rows(systems)
    sector_frame = sector_rows(systems, sectors)
    sig_frame = significance_rows(tests)

    board.to_csv(out_dir / "step5b_leaderboard.csv", index=False, encoding="utf-8")
    per_class.to_csv(out_dir / "step5b_per_class_metrics.csv", index=False, encoding="utf-8")
    sector_frame.to_csv(out_dir / "step5b_sector_breakdown.csv", index=False, encoding="utf-8")
    sig_frame.to_csv(out_dir / "step5b_significance_tests.csv", index=False, encoding="utf-8")
    write_latex(out_dir / "step5b_latex_table.tex", systems, sectors, tests, baseline, args.n_bootstrap, counts)

    locked_after = snapshot_locked_files()
    if locked_after != locked_before:
        changed = [p for p in locked_before if locked_before[p] != locked_after.get(p)]
        raise GateError(f"locked Step 5A files changed during evaluation: {changed}")

    report = {
        "classes": CLASSES,
        "gates": {
            "sha256": hash_gate,
            "class_counts": {"status": "PASS", "expected": EXPECTED_GOLD_COUNTS, "actual": counts},
            "zero_leakage": leakage_gate,
            "embedding_parity": parity,
            "read_only_lock": {"status": "PASS", "files": locked_after},
        },
        "gold": {
            "path": GOLD_FINAL.as_posix(), "rows": len(gold), "class_distribution": counts,
            "sector_distribution": {s: int((sector == s).sum()) for s in SECTORS},
            "fin_risk_by_sector": {s: int(((sector == s) & (y == FIN)).sum()) for s in SECTORS},
            "text_features": "masked_text and clean_text rebuilt from raw_text with text_pipeline.mask_pii and "
                             "normalize_text (configs/fintech_acronyms.json), identical to Step 02",
        },
        "protocol": {
            "bootstrap": {"resamples": args.n_bootstrap, "seed": args.seed,
                          "scheme": "stratified by gold class; identical resample indices for every model",
                          "ci": "percentile 2.5/97.5"},
            "wilson_z": WILSON_Z,
            "paired_bootstrap_p": "two-sided: 2*min(P(delta<=0), P(delta>=0)) with +1 smoothing; smallest "
                                  f"attainable p is 2/(B+1) = {2 / (args.n_bootstrap + 1):.4f}",
            "mcnemar": "exact two-sided binomial test on discordant pairs (b, c)",
            "multiple_comparisons": "Holm step-down adjusted p-values reported alongside raw p-values",
            "sector_macro_f1": "macro over classes present in the sector's gold labels",
            "silver_reference_split": SILVER_SPLIT,
        },
        "silver_label_audit": silver_audit(y, systems, rule_sources),
        "embeddings": embedding_info,
        "model_inventory": {
            **inventory,
            "evaluated": [s["name"] for s in systems],
            "missing": missing,
            "failed_to_load": failed,
        },
        "baseline": {"model": baseline, "selection": baseline_rule},
        "models": {
            s["name"]: {
                "display_name": s["display"], "family": s["family"], "private": s["private"],
                "target_epsilon": s["target_epsilon"], "epsilon_spent": s["epsilon_spent"],
                "decision_rule": s["decision_rule"], "fin_threshold": s["fin_threshold"],
                "checkpoint": s["checkpoint"], "gold": s["metrics"], "bootstrap": s["bootstrap"],
                "silver": s["silver"],
                "silver_to_gold_delta_macro_f1": (s["metrics"]["macro_f1"] - s["silver"]["macro_f1"])
                if s["silver"] else None,
                "sector": sectors[s["name"]],
            }
            for s in systems
        },
        "significance_tests": tests,
        "error_analysis": errors,
        "outputs": sorted(p.as_posix() for p in out_dir.glob("step5b_*") if p.is_file()),
    }
    (out_dir / "step5b_gold_evaluation.json").write_text(json.dumps(to_builtin(report), indent=2,
                                                                    ensure_ascii=False), encoding="utf-8")

    print_reports(board, per_class, sector_frame, tests, missing, failed, inventory)
    print(f"\nArtifacts written to {out_dir.as_posix()}/step5b_* and {out_dir.as_posix()}/step5b_error_analysis/")


if __name__ == "__main__":
    main()
