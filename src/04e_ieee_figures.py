import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ARTIFACTS_DIR = Path("artifacts")
FIG_DIR = ARTIFACTS_DIR / "figures"
TABLE_DIR = ARTIFACTS_DIR / "tables"

IN_4B_SBERT = ARTIFACTS_DIR / "step4b_indic_sbert_meta.json"
IN_4B_MURIL = ARTIFACTS_DIR / "step4b_muril_meta.json"
IN_4C = ARTIFACTS_DIR / "step4c_dp_sgd_report.json"
IN_4D = ARTIFACTS_DIR / "step4d_posthoc_calibration_report.json"
IN_4D_THRESH = ARTIFACTS_DIR / "step4d_locked_thresholds.json"

IEEE_WIDTH = 7.16
TOL = 1e-3

BLUE, VERMILION, GREEN, PURPLE, ORANGE, CHARCOAL = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#333333"
LIGHT_GREY = "#BBBBBB"

STRAT, TEMPORAL = "split_stratified", "split_temporal"
NONPRIV = "indic_sbert_nonprivate_balanced"
EPS8 = "indic_sbert_dp_eps8_balanced"
EPS3 = "indic_sbert_dp_eps3_balanced"
EPS1 = "indic_sbert_dp_eps1_balanced"
NONPRIV_UNW = "indic_sbert_nonprivate_unweighted"
EPS3_UNW = "indic_sbert_dp_eps3_unweighted"
SWEEP = [NONPRIV, EPS8, EPS3, EPS1]
EPS_TICKS = [r"$\infty$ (Non-Priv)", "8.0", "3.0", "1.0"]

MODEL_LABELS = {
    NONPRIV: "Non-Priv (balanced)",
    EPS8: "DP ε=8 (balanced)",
    EPS3: "DP ε=3 (balanced)",
    EPS1: "DP ε=1 (balanced)",
    NONPRIV_UNW: "Non-Priv (unweighted)",
    EPS3_UNW: "DP ε=3 (unweighted)",
}
SHORT_LABELS = {NONPRIV: "Non-Priv", EPS8: "ε=8.0", EPS3: "ε=3.0", EPS1: "ε=1.0"}
SPLIT_LABELS = {STRAT: "Stratified", TEMPORAL: "2026 Temporal"}
RULE_LABELS = {"argmax": "argmax", "f1_opt": "F1-opt", "f2_opt": "F2-opt"}

LANG_SLICES = [("english_only", "English"), ("romanized_hinglish", "Hinglish"), ("devanagari_mixed", "Devanagari")]
SECTORS = [("Government", "Govt Banks"), ("Private", "Private Banks")]

ENCODERS = [
    ("vanilla-muril-base-cased", "Vanilla\nMuRIL", "Vanilla MuRIL"),
    ("multilingual-e5-base", "E5-Base", "Multilingual-E5-Base"),
    ("indic-sbert-nli", "Indic-SBERT\n(Selected)", "Indic-SBERT-NLI"),
    ("mpnet-multilingual-v2", "MPNet-v2", "MPNet-Multilingual-v2"),
]


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "hatch.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 600,
    })


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_artifacts():
    return {
        "sbert": load_json(IN_4B_SBERT),
        "muril": load_json(IN_4B_MURIL),
        "dp": load_json(IN_4C),
        "calib": load_json(IN_4D),
        "thresholds": load_json(IN_4D_THRESH)["thresholds"],
    }


def get_run(dp, model, split):
    matches = [r for r in dp["runs"] if r["model"] == model and r["split"] == split]
    if len(matches) != 1:
        raise KeyError(f"Expected one run for {model} on {split}, found {len(matches)}")
    return matches[0]


def holdout(calib, model, rule):
    return calib["models"][model]["holdout"][rule]


def fin_recall(run):
    return run["per_class"]["FIN_RISK"]["recall"]


def assert_close(actual, expected, label):
    if actual is None or not math.isclose(actual, expected, abs_tol=TOL):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def run_assertions(data):
    bake = data["sbert"]["bakeoff_selection_15k"]
    assert_close(bake["indic-sbert-nli"]["cos_mean"], 0.2792, "4B indic-sbert cos_mean")
    assert_close(bake["vanilla-muril-base-cased"]["cos_mean"], 0.9929, "4B vanilla MuRIL cos_mean")

    dp = data["dp"]
    if len(dp["runs"]) != 10:
        raise AssertionError(f"4C: expected 10 runs, found {len(dp['runs'])}")
    nonpriv, eps3 = get_run(dp, NONPRIV, STRAT), get_run(dp, EPS3, STRAT)
    assert_close(nonpriv["macro_f1"], 0.6958, "4C nonprivate macro_f1")
    assert_close(fin_recall(nonpriv), 0.7912, "4C nonprivate FIN recall")
    assert_close(eps3["macro_f1"], 0.6955, "4C eps3 macro_f1")
    assert_close(fin_recall(eps3), 0.2211, "4C eps3 FIN recall")
    assert_close(eps3["by_lang_slice"]["romanized_hinglish"]["fin_risk_recall"], 0.0625, "4C eps3 Hinglish FIN recall")
    if eps3["by_lang_slice"]["devanagari_mixed"]["fin_risk_recall"] != 0.0:
        raise AssertionError("4C eps3 Devanagari FIN recall is not exactly 0.0")
    assert_close(fin_recall(get_run(dp, EPS1, TEMPORAL)), 0.0881, "4C temporal eps1 FIN recall")

    calib = data["calib"]
    if calib["holdout_rows"] != 21054:
        raise AssertionError(f"4D holdout_rows = {calib['holdout_rows']}, expected 21054")
    eps1_arg, eps1_f2 = holdout(calib, EPS1, "argmax")["metrics"], holdout(calib, EPS1, "f2_opt")["metrics"]
    assert_close(eps1_arg["per_class"]["FIN_RISK"]["recall"], 0.1182, "4D eps1 argmax FIN recall")
    assert_close(eps1_f2["per_class"]["FIN_RISK"]["recall"], 0.5616, "4D eps1 f2_opt FIN recall")
    assert_close(eps1_f2["fin_risk_flag_rate"], 0.0187, "4D eps1 f2_opt flag rate")
    assert_close(eps1_f2["macro_f1"], 0.7002, "4D eps1 f2_opt macro_f1")
    assert_close(holdout(calib, EPS3, "argmax")["metrics"]["per_class"]["FIN_RISK"]["recall"], 0.2217, "4D eps3 argmax")
    assert_close(holdout(calib, EPS3, "f2_opt")["metrics"]["per_class"]["FIN_RISK"]["recall"], 0.5567, "4D eps3 f2_opt")
    assert_close(data["thresholds"][NONPRIV]["fin_threshold"], 0.7653, "4D locked nonprivate threshold")
    assert_close(data["thresholds"][EPS3]["fin_threshold"], 0.0168, "4D locked eps3 threshold")


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.25)
        ax.set_axisbelow(True)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=9.5, fontweight="bold", pad=6)


def save_figure(fig, name):
    paths = []
    for ext, kwargs in (("pdf", {"metadata": {"CreationDate": None}}), ("png", {"dpi": 600})):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def rnd(x, digits):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def pct(x, digits=1):
    return f"{rnd(100 * x, digits):.{digits}f}%"


def pp(delta):
    return f"{rnd(100 * delta, 1):+.1f} pp"


def eps_label(eps):
    return "∞" if eps is None else f"{eps:.2f}"


def callout(ax, text, xy, xytext, ha="center", va="center"):
    ax.annotate(
        text, xy=xy, xytext=xytext, fontsize=7.5, ha=ha, va=va, color=CHARCOAL,
        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=CHARCOAL, mutation_scale=7, shrinkA=2, shrinkB=3),
    )


def fig1_privacy_utility_fairness_drift(data):
    dp = data["dp"]
    x = np.arange(len(SWEEP))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(IEEE_WIDTH, 3.15))

    metrics = [
        ("Macro-F1", BLUE, "o", lambda r: r["macro_f1"]),
        ("FIN_RISK Recall", VERMILION, "s", fin_recall),
        ("FIN_RISK PR-AUC", GREEN, "^", lambda r: r["per_class"]["FIN_RISK"]["pr_auc"]),
    ]
    series = {}
    for split, ls in ((STRAT, "-"), (TEMPORAL, "--")):
        runs = [get_run(dp, m, split) for m in SWEEP]
        for label, color, marker, getter in metrics:
            y = np.array([getter(r) for r in runs])
            series[(split, label)] = y
            ax_a.plot(x, y, ls=ls, color=color, marker=marker, markersize=4.5,
                      markerfacecolor=color if split == STRAT else "white", markeredgewidth=1.0)

    strat_f1, strat_rec = series[(STRAT, "Macro-F1")], series[(STRAT, "FIN_RISK Recall")]
    temporal_rec = series[(TEMPORAL, "FIN_RISK Recall")]
    callout(ax_a, f"ε=3: Macro-F1 flat ({strat_f1[0]:.3f}→{strat_f1[2]:.3f})\n"
                  f"FIN_RISK Recall {pp(strat_rec[2] - strat_rec[0])}",
            xy=(2, strat_rec[2]), xytext=(1.95, 0.555))
    callout(ax_a, f"2026 Drift: {pct(temporal_rec[3])}", xy=(3, temporal_rec[3]), xytext=(2.3, 0.04))

    ax_a.set_xticks(x, EPS_TICKS)
    ax_a.set_xlim(-0.25, 3.25)
    ax_a.set_ylim(0.0, 0.90)
    ax_a.set_xlabel(r"Privacy Budget ($\epsilon$, $\delta=10^{-6}$)")
    ax_a.set_ylabel("Score")
    style_axes(ax_a)
    panel_title(ax_a, "a", "Privacy–utility–drift trade-off")
    handles = [Line2D([], [], color=c, marker=m, ls="-", markersize=4.5, label=l) for l, c, m, _ in metrics]
    handles += [
        Line2D([], [], color=CHARCOAL, ls="-", marker="o", markersize=4, label="Stratified val"),
        Line2D([], [], color=CHARCOAL, ls="--", marker="o", markersize=4, markerfacecolor="white",
               label="2026 Temporal val"),
    ]
    ax_a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                columnspacing=1.2, handlelength=2.4)

    runs = [get_run(dp, m, STRAT) for m in SWEEP]
    slice_styles = [(BLUE, "-", "o"), (VERMILION, "--", "s"), (GREEN, "-.", "^"), (PURPLE, ":", "D"),
                    (ORANGE, (0, (5, 1.5, 1, 1.5, 1, 1.5)), "v")]
    curves = [(key, name, "by_lang_slice") for key, name in LANG_SLICES]
    curves += [(key, name, "by_sector") for key, name in SECTORS]
    slice_values = {}
    for (key, name, group), (color, ls, marker) in zip(curves, slice_styles):
        y = np.array([r[group][key]["fin_risk_recall"] for r in runs], dtype=float)
        slice_values[key] = y
        n = runs[0][group][key]["fin_risk_support"]
        ax_b.plot(x, y, color=color, ls=ls, marker=marker, markersize=4.2, label=f"{name} (n={n})")

    hing, deva = slice_values["romanized_hinglish"], slice_values["devanagari_mixed"]
    callout(ax_b, f"Hinglish {pp(hing[2] - hing[0])}\n({pct(hing[0])} → {pct(hing[2])} at ε=3)",
            xy=(2, hing[2]), xytext=(1.45, 0.72))
    zero_eps = ", ".join(EPS_TICKS[i] for i in range(1, len(SWEEP)) if deva[i] == 0.0)
    callout(ax_b, f"Devanagari: 0.0%\nat ε = {zero_eps}", xy=(3, deva[3]), xytext=(2.68, 0.47))

    ax_b.set_xticks(x, EPS_TICKS)
    ax_b.set_xlim(-0.25, 3.25)
    ax_b.set_ylim(0.0, 0.95)
    ax_b.set_xlabel(r"Privacy Budget ($\epsilon$, $\delta=10^{-6}$)")
    ax_b.set_ylabel("FIN_RISK Recall")
    style_axes(ax_b)
    panel_title(ax_b, "b", "Intersectional FIN_RISK recall")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.2, handlelength=2.6)

    fig.tight_layout(w_pad=2.0)
    return save_figure(fig, "fig1_privacy_utility_fairness_drift")


def recovery_rows(calib, model):
    arg, f2 = holdout(calib, model, "argmax")["metrics"], holdout(calib, model, "f2_opt")["metrics"]
    rows = [("Overall", arg["per_class"]["FIN_RISK"]["recall"], f2["per_class"]["FIN_RISK"]["recall"],
             arg["per_class"]["FIN_RISK"]["support"])]
    for key, name in LANG_SLICES:
        a, b = arg["by_lang_slice"][key], f2["by_lang_slice"][key]
        rows.append((name, a["fin_risk_recall"], b["fin_risk_recall"], a["fin_risk_support"]))
    for key, name in SECTORS:
        a, b = arg["by_sector"][key], f2["by_sector"][key]
        rows.append((name, a["fin_risk_recall"], b["fin_risk_recall"], a["fin_risk_support"]))
    return rows


def fig2_posthoc_recovery_workload(data):
    calib, thresholds = data["calib"], data["thresholds"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(IEEE_WIDTH, 3.30), gridspec_kw={"width_ratios": [1.08, 1]})

    small_n = None
    for model, color, offset in ((EPS3, BLUE, 0.19), (EPS1, VERMILION, -0.19)):
        rows = recovery_rows(calib, model)
        for i, (name, before, after, n) in enumerate(rows):
            y = i - offset
            ax_a.annotate("", xy=(100 * after, y), xytext=(100 * before, y),
                          arrowprops=dict(arrowstyle="-|>", lw=0.9, color=color, mutation_scale=7,
                                          shrinkA=3.2, shrinkB=3.2))
            ax_a.plot(100 * before, y, "o", markersize=4.5, markerfacecolor="white", markeredgecolor=color,
                      markeredgewidth=1.0)
            ax_a.plot(100 * after, y, "o", markersize=4.8, color=color)
            ax_a.text(100 * after + 2.2, y, f"{100 * before:.1f}→{100 * after:.1f}%", fontsize=7.5,
                      va="center", color=color)
            if name == "Devanagari":
                small_n = (n, round(before * n), round(after * n))
        ytick_labels = [f"{name}{'*' if name == 'Devanagari' else ''} (n={n})" for name, _, _, n in rows]

    ax_a.set_yticks(range(len(ytick_labels)), ytick_labels)
    ax_a.set_ylim(len(ytick_labels) - 0.45, -0.6)
    ax_a.set_xlim(-2.0, 78)
    ax_a.set_xticks(range(0, 80, 20))
    ax_a.set_xlabel("FIN_RISK Recall (%)")
    style_axes(ax_a, grid_axis="x")
    ax_a.tick_params(axis="y", length=0)
    panel_title(ax_a, "a", "Zero-cost threshold recovery")
    eps3_spent, eps1_spent = calib["models"][EPS3]["epsilon_spent"], calib["models"][EPS1]["epsilon_spent"]
    ax_a.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", ls="-", markersize=4.5, label=f"ε = {eps3_spent:.2f}"),
        Line2D([], [], color=VERMILION, marker="o", ls="-", markersize=4.5, label=f"ε = {eps1_spent:.2f}"),
        Line2D([], [], color=CHARCOAL, marker="o", ls="", markersize=4.5, markerfacecolor="white", label="argmax"),
        Line2D([], [], color=CHARCOAL, marker="o", ls="", markersize=4.5, label="F2-opt"),
    ], loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=4, columnspacing=0.9, handlelength=1.6)
    n, before, after = small_n
    ax_a.text(0.0, -0.40, f"*n={n} holdout support ({before}/{n} → {after}/{n})", transform=ax_a.transAxes,
              fontsize=7.5, color=CHARCOAL, style="italic")

    prevalence = holdout(calib, NONPRIV, "argmax")["metrics"]["per_class"]["FIN_RISK"]["support"] / calib["holdout_rows"]
    ax_b.axvspan(0, 2.0, color=GREEN, alpha=0.08, lw=0)
    ax_b.text(0.08, 86, "Practical Triage Zone\n(<2% review load)", fontsize=7.5, color="#006B4F", va="top")
    ax_b.axvline(100 * prevalence, ymax=0.82, color=CHARCOAL, ls=":", lw=0.9)
    ax_b.text(100 * prevalence + 0.06, 2, f"Prevalence {pct(prevalence, 2)}", fontsize=7.5, color=CHARCOAL)

    model_styles = [(NONPRIV, CHARCOAL, "o"), (EPS8, GREEN, "D"), (EPS3, BLUE, "s"), (EPS1, VERMILION, "^")]
    max_flag = 0.0
    for model, color, marker in model_styles:
        pts = []
        for rule in ("argmax", "f1_opt", "f2_opt"):
            m = holdout(calib, model, rule)["metrics"]
            pts.append((100 * m["fin_risk_flag_rate"], 100 * m["per_class"]["FIN_RISK"]["recall"]))
        max_flag = max(max_flag, *(p[0] for p in pts))
        for start, end in zip(pts[:-1], pts[1:]):
            ax_b.annotate("", xy=end, xytext=start,
                          arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, mutation_scale=6,
                                          shrinkA=3.5, shrinkB=3.5))
        ax_b.plot(*pts[0], marker=marker, markersize=5, markerfacecolor="white", markeredgecolor=color,
                  markeredgewidth=1.0, ls="")
        ax_b.plot(*pts[1], marker=marker, markersize=3.5, color=color, alpha=0.6, ls="")
        ax_b.plot(*pts[2], marker=marker, markersize=6.5, color=color, ls="")

    dp_thresholds = [thresholds[m]["fin_threshold"] for m in (EPS8, EPS3, EPS1)]
    t_nonpriv = thresholds[NONPRIV]["fin_threshold"]
    ax_b.text(0.62, 0.11,
              f"Locked F2 threshold t\nNon-Priv: {t_nonpriv:.3f}\n"
              f"DP: {min(dp_thresholds):.3f}–{max(dp_thresholds):.3f}\n"
              f"(up to {t_nonpriv / min(dp_thresholds):.0f}× shift)",
              transform=ax_b.transAxes, ha="left", va="bottom", fontsize=7.5, color=CHARCOAL,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=LIGHT_GREY, lw=0.6))

    ax_b.set_xlim(0, max(3.8, 1.08 * max_flag))
    ax_b.set_ylim(0, 88)
    ax_b.set_xlabel("FIN_RISK Alert Flag Rate (%)")
    ax_b.set_ylabel("FIN_RISK Recall (%)")
    style_axes(ax_b, grid_axis="both")
    panel_title(ax_b, "b", "Triage workload vs. recovery")
    model_handles = [Line2D([], [], color=c, marker=mk, ls="", markersize=5, label=SHORT_LABELS[m])
                     for m, c, mk in model_styles]
    rule_handles = [
        Line2D([], [], color=CHARCOAL, marker="o", ls="", markersize=5, markerfacecolor="white", label="argmax"),
        Line2D([], [], color=CHARCOAL, marker="o", ls="", markersize=3.5, alpha=0.6, label="F1-opt"),
        Line2D([], [], color=CHARCOAL, marker="o", ls="", markersize=6.5, label="F2-opt"),
    ]
    ax_b.legend(handles=model_handles + rule_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4,
                columnspacing=0.9, handletextpad=0.3)

    fig.tight_layout(w_pad=1.5)
    return save_figure(fig, "fig2_posthoc_recovery_workload")


def bar_label(ax, x, value, err=0.0):
    # Inside the bar unless an error bar would run through the label, then just above the error cap.
    y = 0.025 if value - err > 0.2 else value + err + 0.025
    ax.text(x, y, fmt_num(value), rotation=90, ha="center", va="bottom", fontsize=7.5, color=CHARCOAL,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))


def fig3_root_cause_ablations(data):
    bake, dp = data["sbert"]["bakeoff_selection_15k"], data["dp"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(IEEE_WIDTH, 3.15))

    x = np.arange(len(ENCODERS))
    width = 0.36
    cos_colors = {"vanilla-muril-base-cased": VERMILION, "indic-sbert-nli": BLUE}
    for i, (key, _, _) in enumerate(ENCODERS):
        entry = bake[key]
        color = cos_colors.get(key, LIGHT_GREY)
        ax_a.bar(i - width / 2, entry["cos_mean"], width, yerr=entry["cos_std"], capsize=3, color=color,
                 hatch="//" if key == "vanilla-muril-base-cased" else "", edgecolor=CHARCOAL, linewidth=0.6,
                 error_kw={"elinewidth": 0.7, "capthick": 0.7})
        bar_label(ax_a, i - width / 2, entry["cos_mean"], entry["cos_std"])
        hing = entry.get("hing_f1")
        if hing is None:
            ax_a.text(i + width / 2, 0.03, "Rejected\n(cone collapse)", rotation=90, ha="center", va="bottom", fontsize=7.5, color=VERMILION)
            continue
        ax_a.bar(i + width / 2, hing, width, color="white", edgecolor=GREEN, hatch="xx", linewidth=0.8)
        bar_label(ax_a, i + width / 2, hing)

    sbert_hing, e5_hing = bake["indic-sbert-nli"]["hing_f1"], bake["multilingual-e5-base"]["hing_f1"]
    sbert_idx = [k for k, _, _ in ENCODERS].index("indic-sbert-nli")
    ax_a.text(sbert_idx + width / 2, sbert_hing + 0.10, f"{pp(sbert_hing - e5_hing)}\nHinglish vs. E5",
              ha="center", va="bottom", fontsize=7.5, color=GREEN, fontweight="bold")

    ax_a.set_xticks(x, [label for _, label, _ in ENCODERS])
    ax_a.set_ylim(0, 1.08)
    ax_a.set_ylabel("Score")
    style_axes(ax_a)
    panel_title(ax_a, "a", "Backbone anisotropy vs. Hinglish")
    ax_a.legend(handles=[
        Patch(facecolor=BLUE, edgecolor=CHARCOAL, lw=0.6, label="Pairwise cosine mean ± std"),
        Patch(facecolor="white", edgecolor=GREEN, hatch="xx", lw=0.8, label="Hinglish Macro-F1 (15k bake-off)"),
    ], loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.6)

    regimes = [
        (NONPRIV_UNW, NONPRIV, "Non-Private\n(ε = ∞)"),
        (EPS3_UNW, EPS3, None),
    ]
    eps3_spent = get_run(dp, EPS3, STRAT)["epsilon_spent"]
    max_norm = get_run(dp, EPS3, STRAT)["max_grad_norm"]
    fin_weight = get_run(dp, NONPRIV, STRAT)["class_weights"]["FIN_RISK"]
    regime_labels = ["Non-Private\n(ε = ∞)", f"DP-SGD\n(ε = {eps3_spent:.2f}, C = {max_norm:.1f})"]
    bar_width = 0.32
    for i, (unw_model, bal_model, _) in enumerate(regimes):
        unw, bal = get_run(dp, unw_model, STRAT), get_run(dp, bal_model, STRAT)
        bars = [(i - bar_width / 2, unw, "white", "//", ORANGE, -1), (i + bar_width / 2, bal, BLUE, "", CHARCOAL, 1)]
        for xpos, run, face, hatch, edge, side in bars:
            rec = fin_recall(run)
            prauc = run["per_class"]["FIN_RISK"]["pr_auc"]
            ax_b.bar(xpos, rec, bar_width, color=face, hatch=hatch, edgecolor=edge, linewidth=0.8)
            ax_b.text(xpos, rec / 2 if rec > 0.12 else rec + 0.015, fmt_num(rec), ha="center",
                      va="center" if rec > 0.12 else "bottom", fontsize=7.5,
                      color="white" if face == BLUE and rec > 0.12 else CHARCOAL)
            ax_b.plot(xpos, prauc, marker="D", markersize=5, color=GREEN, markeredgecolor="white",
                      markeredgewidth=0.6, ls="", zorder=4)
            ax_b.text(xpos + side * (bar_width / 2 + 0.03), prauc, fmt_num(prauc), fontsize=7.5, color=GREEN,
                      ha="left" if side > 0 else "right", va="center", fontweight="bold")
        top = max(fin_recall(unw), fin_recall(bal), unw["per_class"]["FIN_RISK"]["pr_auc"],
                  bal["per_class"]["FIN_RISK"]["pr_auc"]) + 0.06
        x0, x1 = i - bar_width / 2, i + bar_width / 2
        ax_b.plot([x0, x0, x1, x1], [top - 0.02, top, top, top - 0.02], color=CHARCOAL, lw=0.7)
        delta = pp(fin_recall(bal) - fin_recall(unw))
        note = "" if i == 0 else f"\n(clipped at C = {max_norm:.1f})"
        ax_b.text(i, top + 0.012, delta + note, ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                  color=CHARCOAL)

    ax_b.set_xticks(range(len(regimes)), regime_labels)
    ax_b.set_xlim(-0.8, 1.8)
    ax_b.set_ylim(0, 0.95)
    ax_b.set_ylabel("FIN_RISK Recall")
    style_axes(ax_b)
    panel_title(ax_b, "b", "Clipping neutralizes class weights")
    ax_b.legend(handles=[
        Patch(facecolor="white", edgecolor=ORANGE, hatch="//", lw=0.8, label="Unweighted CE"),
        Patch(facecolor=BLUE, edgecolor=CHARCOAL, lw=0.8, label=f"Balanced CE ({fin_weight:.1f}× FIN)"),
        Line2D([], [], marker="D", color=GREEN, ls="", markersize=5, label="FIN_RISK PR-AUC"),
    ], loc="upper right", handlelength=1.6)

    fig.tight_layout(w_pad=2.0)
    return save_figure(fig, "fig3_root_cause_ablations")


def fig4_confusion_migration_eps1(data):
    calib = data["calib"]
    tick_labels = ["FIN", "TECH", "UI_SVC", "POS"]
    fig = plt.figure(figsize=(IEEE_WIDTH, 3.05))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.04], wspace=0.3)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    cax = fig.add_subplot(grid[0, 2])
    eps = calib["models"][EPS1]["epsilon_spent"]

    image = None
    for ax, letter, rule in zip(axes, "ab", ("argmax", "f2_opt")):
        block = holdout(calib, EPS1, rule)
        cm = np.array(block["metrics"]["confusion_matrix"], dtype=float)
        norm = cm / cm.sum(axis=1, keepdims=True)
        image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, f"{100 * norm[r, c]:.1f}%\n({int(cm[r, c])})", ha="center", va="center",
                        fontsize=7.5, color="white" if norm[r, c] >= 0.5 else CHARCOAL)
        for c in (0, 2):
            ax.add_patch(Rectangle((c - 0.5, -0.5), 1, 1, fill=False, edgecolor=VERMILION, lw=1.4))
        ax.set_xticks(range(4), tick_labels)
        ax.set_yticks(range(4), tick_labels)
        ax.set_xlabel("Predicted Label")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        macro = block["metrics"]["macro_f1"]
        if rule == "argmax":
            title = f"Default argmax\nε = {eps:.2f}, Macro-F1 = {fmt_num(macro)}"
        else:
            title = f"Calibrated F2-opt\nt = {block['fin_threshold']:.4f}, Macro-F1 = {fmt_num(macro)}"
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=9.5, fontweight="bold", pad=5)
    axes[0].set_ylabel("True Label")

    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Row Recall", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_linewidth(0.5)
    return save_figure(fig, "fig4_confusion_migration_eps1")


def to_tex(text):
    replacements = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                    ("ε", r"$\epsilon$"), ("∞", r"$\infty$"), ("σ", r"$\sigma$"), ("×", r"$\times$"),
                    ("→", r"$\rightarrow$"), ("±", r"$\pm$")]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def fmt_num(value, digits=3):
    return "--" if value is None else f"{rnd(value, digits):.{digits}f}"


def write_table(name, columns, rows, bold, caption, label, footnote=None):
    """columns: list of (header, key, formatter); rows: list of dicts of raw values; bold: set of (row_idx, key)."""
    pd.DataFrame([{h: r.get(k) for h, k, _ in columns} for r in rows]).to_csv(TABLE_DIR / f"{name}.csv", index=False)
    if footnote:
        with (TABLE_DIR / f"{name}.csv").open("a", encoding="utf-8", newline="") as fh:
            pd.DataFrame([{columns[0][0]: f"Note: {footnote}"}], columns=[h for h, _, _ in columns]).to_csv(
                fh, header=False, index=False)

    cells = [[fmt(r.get(k)) for _, k, fmt in columns] for r in rows]

    md = ["| " + " | ".join(h for h, _, _ in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for i, row in enumerate(cells):
        md.append("| " + " | ".join(f"**{v}**" if (i, columns[j][1]) in bold else v for j, v in enumerate(row)) + " |")
    if footnote:
        md += ["", f"*Note:* {footnote}"]
    (TABLE_DIR / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    align ="".join("l" if f is str else "r" for _, _, f in columns)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        f"\\caption{{{to_tex(caption)}}}",
        f"\\label{{{label}}}",
        r"\setlength{\tabcolsep}{4pt}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(to_tex(h) for h, _, _ in columns) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(cells):
        rendered = [f"\\textbf{{{to_tex(v)}}}" if (i, columns[j][1]) in bold else to_tex(v) for j, v in enumerate(row)]
        tex.append(" & ".join(rendered) + r" \\")
    tex.append(r"\bottomrule")
    if footnote:
        tex.append(f"\\multicolumn{{{len(columns)}}}{{l}}{{\\scriptsize Note: {to_tex(footnote)}}} \\\\")
    tex += [r"\end{tabular}", r"\end{table*}"]
    (TABLE_DIR / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return [TABLE_DIR / f"{name}.{ext}" for ext in ("tex", "md", "csv")]


def bold_max(rows, keys, groups=None):
    bold = set()
    groups = groups or [list(range(len(rows)))]
    for idx in groups:
        for key in keys:
            values = [(rows[i].get(key), i) for i in idx if rows[i].get(key) is not None]
            if values:
                best = max(v for v, _ in values)
                bold.update((i, key) for v, i in values if math.isclose(v, best, abs_tol=1e-12))
    return bold


def table1_backbone_bakeoff(data):
    bake = data["sbert"]["bakeoff_selection_15k"]
    order = ["indic-sbert-nli", "multilingual-e5-base", "mpnet-multilingual-v2", "vanilla-muril-base-cased"]
    names = {key: full for key, _, full in ENCODERS}
    rows = []
    for key in order:
        entry = bake[key]
        if key == "indic-sbert-nli":
            status = "Selected"
        elif "macro_f1" not in entry:
            status = f"Rejected ({entry.get('note', 'not evaluated')})"
        else:
            status = "Not selected"
        rows.append({
            "encoder": names[key], "cos_mean": entry.get("cos_mean"), "cos_std": entry.get("cos_std"),
            "macro_f1": entry.get("macro_f1"), "fin_rec": entry.get("fin_rec"), "hing_f1": entry.get("hing_f1"),
            "deva_f1": entry.get("deva_f1"), "status": status,
        })
    columns = [
        ("Encoder", "encoder", str), ("CosMean", "cos_mean", fmt_num), ("CosStd", "cos_std", fmt_num),
        ("Macro-F1", "macro_f1", fmt_num), ("FIN_RISK Rec", "fin_rec", fmt_num),
        ("Hinglish F1", "hing_f1", fmt_num), ("Devanagari F1", "deva_f1", fmt_num), ("Selection Status", "status", str),
    ]
    bold = bold_max(rows, ["macro_f1", "fin_rec", "hing_f1", "deva_f1"])
    muril = data["muril"]
    footnote = (f"Vanilla {muril['model_name']} raw mean-pooled embeddings: L2 norm "
                f"{muril['l2_norm_mean']:.4f} ± {muril['l2_norm_std']:.4f}; cosine statistics on 1k-pair samples.")
    return write_table("table1_backbone_bakeoff", columns, rows, bold,
                       "Step 4B frozen-encoder bake-off on a 15k stratified sample.", "tab:backbone_bakeoff", footnote)


def table2_dp_sgd_sweep(data):
    order = [(STRAT, m) for m in SWEEP + [NONPRIV_UNW, EPS3_UNW]] + [(TEMPORAL, m) for m in SWEEP]
    rows = []
    for split, model in order:
        r = get_run(data["dp"], model, split)
        rows.append({
            "model": MODEL_LABELS[model], "split": SPLIT_LABELS[split], "eps": r["epsilon_spent"],
            "sigma": r["noise_multiplier"], "macro_f1": r["macro_f1"], "fin_rec": fin_recall(r),
            "fin_prauc": r["per_class"]["FIN_RISK"]["pr_auc"],
            "hing_f1": r["by_lang_slice"]["romanized_hinglish"]["macro_f1"],
            "deva_f1": r["by_lang_slice"]["devanagari_mixed"]["macro_f1"], "fit": r["fit_time_sec"],
        })
    columns = [
        ("Model", "model", str), ("Split", "split", str), ("ε Spent", "eps", lambda v: "∞" if v is None else f"{v:.2f}"),
        ("Noise σ", "sigma", lambda v: "--" if v is None else f"{v:.3f}"), ("Macro-F1", "macro_f1", fmt_num),
        ("FIN_RISK Rec", "fin_rec", fmt_num), ("FIN_RISK PR-AUC", "fin_prauc", fmt_num),
        ("Hinglish F1", "hing_f1", fmt_num), ("Devanagari F1", "deva_f1", fmt_num),
        ("Fit Time (s)", "fit", lambda v: f"{v:.1f}"),
    ]
    strat_idx = [i for i, (s, _) in enumerate(order) if s == STRAT]
    temp_idx = [i for i, (s, _) in enumerate(order) if s == TEMPORAL]
    bold = bold_max(rows, ["macro_f1", "fin_rec", "fin_prauc", "hing_f1", "deva_f1"], [strat_idx, temp_idx])
    return write_table("table2_dp_sgd_sweep", columns, rows, bold,
                       "Step 4C DP-SGD privacy–utility–fairness sweep (δ = 1e-6, C = 1.0, PRV accountant).",
                       "tab:dp_sgd_sweep")


def table3_posthoc_recovery(data):
    calib, thresholds = data["calib"], data["thresholds"]
    rows, groups = [], []
    for model in SWEEP:
        group = []
        for rule in ("argmax", "f1_opt", "f2_opt"):
            block = holdout(calib, model, rule)
            m = block["metrics"]
            group.append(len(rows))
            rows.append({
                "model": SHORT_LABELS[model], "eps": calib["models"][model]["epsilon_spent"], "rule": RULE_LABELS[rule],
                "threshold": block["fin_threshold"], "flag": 100 * m["fin_risk_flag_rate"], "macro_f1": m["macro_f1"],
                "fin_prec": m["per_class"]["FIN_RISK"]["precision"], "fin_rec": m["per_class"]["FIN_RISK"]["recall"],
                "eng": m["by_lang_slice"]["english_only"]["fin_risk_recall"],
                "hing": m["by_lang_slice"]["romanized_hinglish"]["fin_risk_recall"],
                "deva": m["by_lang_slice"]["devanagari_mixed"]["fin_risk_recall"],
                "govt": m["by_sector"]["Government"]["fin_risk_recall"],
                "pvt": m["by_sector"]["Private"]["fin_risk_recall"],
            })
        groups.append(group)
    deva_n = holdout(calib, EPS1, "argmax")["metrics"]["by_lang_slice"]["devanagari_mixed"]["fin_risk_support"]
    columns = [
        ("Model", "model", str), ("ε", "eps", lambda v: "∞" if v is None else f"{v:.2f}"), ("Rule", "rule", str),
        ("Threshold", "threshold", lambda v: "--" if v is None else f"{v:.4f}"),
        ("Flag Rate %", "flag", lambda v: f"{v:.2f}"), ("Macro-F1", "macro_f1", fmt_num),
        ("FIN Prec", "fin_prec", fmt_num), ("FIN Rec", "fin_rec", fmt_num), ("Eng Rec", "eng", fmt_num),
        ("Hing Rec", "hing", fmt_num), (f"Deva Rec [n={deva_n}]", "deva", fmt_num),
        ("Govt Rec", "govt", fmt_num), ("Pvt Rec", "pvt", fmt_num),
    ]
    bold = bold_max(rows, ["macro_f1", "fin_rec"], groups)
    locked = "; ".join(f"{SHORT_LABELS[m]} {thresholds[m]['fin_threshold']:.4f}" for m in SWEEP)
    footnote = (f"Holdout n={calib['holdout_rows']:,}; thresholds chosen on the disjoint calibration half "
                f"(n={calib['calibration_rows']:,}). Locked full-validation F2 thresholds for Step 5: {locked}.")
    return write_table("table3_posthoc_recovery", columns, rows, bold,
                       "Step 4D post-hoc FIN_RISK threshold calibration on the validation holdout half.",
                       "tab:posthoc_recovery", footnote)


def write_captions(data):
    dp, calib, thresholds, bake = data["dp"], data["calib"], data["thresholds"], data["sbert"]["bakeoff_selection_15k"]
    strat = {m: get_run(dp, m, STRAT) for m in SWEEP + [NONPRIV_UNW, EPS3_UNW]}
    temporal = {m: get_run(dp, m, TEMPORAL) for m in SWEEP}
    np_run, e3_run = strat[NONPRIV], strat[EPS3]
    hing = [strat[m]["by_lang_slice"]["romanized_hinglish"]["fin_risk_recall"] for m in SWEEP]
    deva_zero = [SHORT_LABELS[m] for m in SWEEP[1:] if strat[m]["by_lang_slice"]["devanagari_mixed"]["fin_risk_recall"] == 0.0]
    n_slices = {k: np_run["by_lang_slice"][k]["fin_risk_support"] for k, _ in LANG_SLICES}

    def rec(model, rule):
        return holdout(calib, model, rule)["metrics"]["per_class"]["FIN_RISK"]["recall"]

    e1_arg, e1_f2 = holdout(calib, EPS1, "argmax"), holdout(calib, EPS1, "f2_opt")
    cm_a, cm_b = np.array(e1_arg["metrics"]["confusion_matrix"]), np.array(e1_f2["metrics"]["confusion_matrix"])
    fin_n = int(cm_a[0].sum())
    deva_block = holdout(calib, EPS1, "argmax")["metrics"]["by_lang_slice"]["devanagari_mixed"]
    deva_n = deva_block["fin_risk_support"]
    dp_t = [thresholds[m]["fin_threshold"] for m in (EPS8, EPS3, EPS1)]
    t_np = thresholds[NONPRIV]["fin_threshold"]
    weight = np_run["class_weights"]["FIN_RISK"]
    privacy_note = calib["protocol"]["privacy_note"]
    prauc_list = ", ".join(
        f"{MODEL_LABELS[m]} {strat[m]['per_class']['FIN_RISK']['pr_auc']:.3f}"
        for m in (NONPRIV_UNW, NONPRIV, EPS3_UNW, EPS3)
    )

    captions = [
        "# IEEE Figure Captions",
        "",
        "**Fig. 1.** Privacy–utility–fairness trade-off of the Indic-SBERT DP-SGD head "
        f"(δ = 10⁻⁶, C = {e3_run['max_grad_norm']:.1f}, PRV accountant). (a) On the stratified validation split "
        f"(n = {e3_run['val_rows']:,}), Macro-F1 is essentially flat from ε = ∞ to ε = {e3_run['epsilon_spent']:.2f} "
        f"({np_run['macro_f1']:.3f} → {e3_run['macro_f1']:.3f}), while FIN_RISK recall falls "
        f"by {pp(fin_recall(np_run) - fin_recall(e3_run))[1:]} ({pct(fin_recall(np_run))} → {pct(fin_recall(e3_run))}); "
        f"FIN_RISK PR-AUC degrades more gently ({np_run['per_class']['FIN_RISK']['pr_auc']:.3f} → "
        f"{e3_run['per_class']['FIN_RISK']['pr_auc']:.3f}). Dashed lines show the 2026 temporal hold-out "
        f"(n = {temporal[EPS1]['val_rows']:,}), where FIN_RISK recall reaches {pct(fin_recall(temporal[EPS1]))} at "
        f"ε = {temporal[EPS1]['epsilon_spent']:.2f}. (b) FIN_RISK recall by language and sector slice on the stratified "
        f"split: Romanized Hinglish (n = {n_slices['romanized_hinglish']}) drops by {pp(hing[0] - hing[2])[1:]} "
        f"({pct(hing[0])} → {pct(hing[2])}) at ε = 3, and Devanagari (n = {n_slices['devanagari_mixed']}) "
        f"FIN_RISK recall is 0.0% at {', '.join(deva_zero)}.",
        "",
        "**Fig. 2.** Post-hoc FIN_RISK threshold calibration, evaluated on a holdout half of the validation split "
        f"(n = {calib['holdout_rows']:,}) disjoint from the calibration half (n = {calib['calibration_rows']:,}) used "
        f"to select thresholds. (a) Recall from default argmax (hollow) to the F2-optimal threshold (filled): "
        f"ε = {calib['models'][EPS3]['epsilon_spent']:.2f} rises {pct(rec(EPS3, 'argmax'))} → {pct(rec(EPS3, 'f2_opt'))} "
        f"and ε = {calib['models'][EPS1]['epsilon_spent']:.2f} rises {pct(rec(EPS1, 'argmax'))} → "
        f"{pct(rec(EPS1, 'f2_opt'))}. *The Devanagari slice has only n = {deva_n} FIN_RISK holdout reviews; its "
        f"recall changes are not statistically interpretable. (b) Alert flag rate versus recall for argmax, F1-opt and "
        f"F2-opt thresholds; ε = 1 at F2-opt flags {pct(e1_f2['metrics']['fin_risk_flag_rate'], 2)} of reviews "
        f"(Macro-F1 {e1_f2['metrics']['macro_f1']:.3f}). Locked full-validation F2 thresholds are {t_np:.3f} "
        f"(non-private) versus {min(dp_t):.3f}–{max(dp_t):.3f} (DP). Thresholding is post-processing of the DP-SGD "
        f"model and adds no privacy cost for the training set; threshold selection reads the validation records, "
        f"which are treated as a non-protected calibration set.",
        "",
        "**Fig. 3.** Root-cause ablations. (a) Pairwise cosine similarity (mean ± std, 1k pairs) and Hinglish "
        f"Macro-F1 from the 15k bake-off: vanilla MuRIL collapses into a narrow cone "
        f"({bake['vanilla-muril-base-cased']['cos_mean']:.3f} ± {bake['vanilla-muril-base-cased']['cos_std']:.3f}) and "
        f"was rejected, whereas Indic-SBERT ({bake['indic-sbert-nli']['cos_mean']:.3f} ± "
        f"{bake['indic-sbert-nli']['cos_std']:.3f}) improves Hinglish Macro-F1 by "
        f"{pp(bake['indic-sbert-nli']['hing_f1'] - bake['multilingual-e5-base']['hing_f1'])} over E5-Base. "
        f"(b) Balanced class weighting ({weight:.1f}× on FIN_RISK) raises non-private FIN_RISK recall by "
        f"{pp(fin_recall(np_run) - fin_recall(strat[NONPRIV_UNW]))} but only {pp(fin_recall(e3_run) - fin_recall(strat[EPS3_UNW]))} "
        f"under DP-SGD (ε = {e3_run['epsilon_spent']:.2f}), because per-sample clipping at C = "
        f"{e3_run['max_grad_norm']:.1f} bounds each weighted gradient. Diamonds show FIN_RISK PR-AUC "
        f"({prauc_list}), "
        "indicating that ranking signal survives clipping.",
        "",
        f"**Fig. 4.** Row-normalized confusion matrices for the ε = {calib['models'][EPS1]['epsilon_spent']:.2f} head on "
        f"the validation holdout (n = {calib['holdout_rows']:,}). (a) Default argmax (Macro-F1 "
        f"{e1_arg['metrics']['macro_f1']:.3f}); (b) calibrated F2-opt threshold t = {e1_f2['fin_threshold']:.4f} "
        f"(Macro-F1 {e1_f2['metrics']['macro_f1']:.3f}). True FIN_RISK reviews misrouted to UI_SERVICE fall from "
        f"{cm_a[0, 2]} ({pct(cm_a[0, 2] / fin_n)}) to {cm_b[0, 2]} ({pct(cm_b[0, 2] / fin_n)}), and correctly "
        f"flagged FIN_RISK reviews rise from {cm_a[0, 0]} to {cm_b[0, 0]} ({cm_b[0, 0] - cm_a[0, 0]:+d}), while "
        f"POSITIVE retention changes by {abs(int(cm_a[3, 3] - cm_b[3, 3]))} of {int(cm_a[3].sum()):,} reviews "
        f"({cm_a[3, 3]:,} → {cm_b[3, 3]:,}).",
        "",
        "## Notes",
        "",
        f"- Devanagari FIN_RISK support is n = {deva_n} on the holdout half "
        f"(n = {n_slices['devanagari_mixed']} on the full stratified validation split); per-slice recall there is "
        "reported for completeness only.",
        f"- Privacy accounting: {privacy_note}",
        "",
    ]
    path = FIG_DIR / "ieee_figure_captions.md"
    path.write_text("\n".join(captions), encoding="utf-8")
    return [path]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    data = load_artifacts()
    run_assertions(data)
    print("All sanity assertions passed")

    outputs = []
    for build in (fig1_privacy_utility_fairness_drift, fig2_posthoc_recovery_workload, fig3_root_cause_ablations,
                  fig4_confusion_migration_eps1, table1_backbone_bakeoff, table2_dp_sgd_sweep,
                  table3_posthoc_recovery, write_captions):
        outputs.extend(build(data))

    width = max(len(p.as_posix()) for p in outputs)
    for path in outputs:
        print(f"{path.as_posix():<{width}}  {path.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
