"""Rebuild the thesis figures and the results tables from the saved results.

Needs only the files in results/ (no dataset, no GPU, a few seconds):

    python scripts/make_tables_and_figures.py

Writes figures/fig1_cv_results, fig2_recall_by_scenario, fig3_dp_tradeoff and
fig4_convergence (PNG + PDF), and docs/results_tables.md.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHANCE = 70 / 1000          # share of insiders = AUPRC of a random ranking
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a95"
MAIN_ORDER = ["RF centralised", "MLP centralised", "MLP centralised (weighted)", "FedAvg IID",
              "FedAvg IID (weighted)", "FedAvg Dirichlet", "FedProx Dirichlet", "FedAvg Dirichlet (weighted)",
              "FedAvg LDAP", "FedProx LDAP", "FedAvg LDAP (weighted)", "FedAvg IID + NLP"]
DP_ORDER = ["DP-SGD MLP ε=∞ (clip only)", "DP-SGD MLP ε=8", "DP-SGD MLP ε=4", "DP-SGD MLP ε=2", "DP-SGD MLP ε=1"]
BUDGET_ORDER = ["FedAvg IID R50 E2", "FedAvg IID R300 E2", "FedAvg IID R100 E10", "FedAvg LDAP R50 E2",
                "FedAvg LDAP R300 E2", "MLP central 5 ep", "MLP central 25 ep", "MLP central 100 ep"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "figure.dpi": 130})


def save(fig_dir, name):
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(fig_dir, f"{name}.{ext}"), bbox_inches="tight", dpi=150)
    plt.close()


def ms(v, d=3):
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def md_table(df, floatfmt=3):
    """Small markdown table writer (avoids an extra dependency)."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def figures(R, fig_dir):
    res = pd.read_csv(os.path.join(R, "main", "per_fold.csv"))
    main_o = [c for c in MAIN_ORDER + DP_ORDER if c in set(res.condition) and c in MAIN_ORDER]
    n_folds = res.groupby("condition").size().max()

    # Figure 1: fold-level dots + mean ± sd for the main conditions
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.42 * len(main_o) + 1.6), sharey=True)
    ypos = np.arange(len(main_o))[::-1]
    for ax, met, title in zip(axes, ["auprc", "auroc", "f1"],
                              ["AUPRC (primary; dashed = chance)", "AUROC (dashed = chance)",
                               "F1 (val-chosen threshold)"]):
        for y, c in zip(ypos, main_o):
            v = res[res.condition == c][met].values
            ax.scatter(v, y + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), s=9, color=BLUE,
                       alpha=0.35, linewidths=0)
            ax.errorbar(v.mean(), y, xerr=v.std(), fmt="o", color=BLUE, ms=5.5, capsize=3, lw=1.4)
            ax.text(1.02, y, f"{v.mean():.3f}", va="center", fontsize=8.5, color="#333",
                    transform=ax.get_yaxis_transform())
        if met != "f1":
            ax.axvline(CHANCE if met == "auprc" else 0.5, color=GREY, ls="--", lw=1)
        ax.set_xlim(0, 1.0)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(main_o)
    fig.suptitle(f"Insider detection on CERT r4.2: {n_folds} test folds (dots), mean ± sd", fontsize=11)
    save(fig_dir, "fig1_cv_results")

    # Figure 2: recall by insider scenario
    sc = pd.read_csv(os.path.join(R, "main", "recall_by_scenario.csv"), index_col=0)
    sc_cols = [c for c in sc.columns if c.startswith("Scenario")]
    fig, ax = plt.subplots(figsize=(10.5, 0.45 * len(main_o) + 1.6))
    h = 0.26
    for k, (col, colr) in enumerate(zip(sc_cols, [BLUE, ORANGE, AQUA])):
        ax.barh(ypos + (1 - k) * h, sc.loc[main_o, col].values, height=h - 0.03, color=colr, label=col)
    ax.set_yticks(ypos)
    ax.set_yticklabels(main_o)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Recall (fraction of that scenario's insiders flagged)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_title("Which insider scenarios are detected? (out-of-fold)", fontsize=11)
    save(fig_dir, "fig2_recall_by_scenario")

    # Figure 3: DP-SGD privacy-utility curve
    xs = list(range(len(DP_ORDER)))
    labels = ["∞\n(clip only)" if "clip" in c else c.split("=")[1] for c in DP_ORDER]
    mu = [res[res.condition == c].auprc.mean() for c in DP_ORDER]
    sd = [res[res.condition == c].auprc.std() for c in DP_ORDER]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.errorbar(xs, mu, yerr=sd, fmt="o-", color=BLUE, lw=2, ms=7, capsize=3, label="DP-SGD MLP (AUPRC)")
    for x, m in zip(xs, mu):
        ax.annotate(f"{m:.3f}", (x, m), textcoords="offset points", xytext=(8, 6), fontsize=8.5, color="#333")
    ref = res[res.condition == "MLP centralised"].auprc.mean()
    ax.axhline(ref, color="#333", ls=":", lw=1.2)
    ax.text(xs[-1], ref + 0.02, f"MLP, no clipping: {ref:.3f}", ha="right", fontsize=8.5, color="#333")
    ax.axhline(CHANCE, color=GREY, ls="--", lw=1)
    ax.text(xs[-1], CHANCE + 0.02, "chance", ha="right", fontsize=8.5, color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Privacy budget ε (user-level, δ = 1e-05); smaller = stronger privacy")
    ax.set_ylabel("AUPRC")
    ax.set_title(f"DP-SGD privacy-utility trade-off ({n_folds} CV folds, mean ± sd)", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    save(fig_dir, "fig3_dp_tradeoff")

    # Figure 4: validation AUPRC against optimisation steps (training-budget experiment)
    b = pd.read_csv(os.path.join(R, "training_budget", "per_fold.csv"))
    curves = json.load(open(os.path.join(R, "training_budget", "validation_curves.json")))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name in BUDGET_ORDER:
        cs = [np.array(v) for k, v in curves.items() if k.endswith("|" + name)]
        if not cs:
            continue
        c = np.mean(np.vstack(cs), axis=0)
        spr = b[b.condition == name].steps_per_round_mean.iloc[0]
        ax.plot(np.arange(1, len(c) + 1) * spr, c, label=name, lw=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("Optimisation steps per client (log scale)")
    ax.set_ylabel("Validation AUPRC (mean over 15 folds)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_title("Convergence vs optimisation steps", fontsize=11)
    save(fig_dir, "fig4_convergence")


def tables(R):
    out = ["# Results tables",
           "",
           "Generated by `scripts/make_tables_and_figures.py` from the files in `results/`. "
           "All numbers are means over 15 test folds (3 seeds x 5-fold stratified cross-validation, "
           "200 test users and 14 insiders per fold) unless stated. Chance AUPRC = 0.070.",
           ""]

    res = pd.read_csv(os.path.join(R, "main", "per_fold.csv"))
    rows = []
    for c in MAIN_ORDER + DP_ORDER:
        d = res[res.condition == c]
        rows.append(dict(Condition=c, AUPRC=ms(d.auprc), AUROC=ms(d.auroc), F1=ms(d.f1),
                         Precision=ms(d.precision), Recall=ms(d.recall)))
    out += ["## Main experiment (thesis Tables 4.1 and 4.3)", "", md_table(pd.DataFrame(rows)), ""]

    sc = pd.read_csv(os.path.join(R, "main", "recall_by_scenario.csv"), index_col=0)
    sc = sc.reset_index().rename(columns={"condition": "Condition", "index": "Condition"})
    out += ["## Recall by insider scenario (thesis Table 4.5)", "",
            "Scenario 1: after-hours removable drive + upload to WikiLeaks. Scenario 2: job search, then "
            "data theft before leaving. Scenario 3: disgruntled system administrator (keylogger, mass email). "
            "Pooled over the 15 test folds.", "", md_table(sc), ""]

    q = pd.read_csv(os.path.join(R, "main", "planned_comparisons.csv"))
    q = q[["question", "a", "b", "mean_diff", "wins_a", "n", "p_holm", "verdict"]]
    q["verdict"] = q["verdict"].str.split(":").str[0]
    out += ["## Planned comparisons (thesis Table 4.6)", "",
            "Wilcoxon signed-rank test over the 15 paired folds, Holm-corrected. A claim is SUPPORTED only "
            "if Holm p < 0.05 and the same side wins in at least 12 of 15 folds.", "",
            md_table(q.rename(columns={"wins_a": "a wins"}), 4), ""]

    bs = pd.read_csv(os.path.join(R, "training_budget", "summary.csv"))
    bs = bs[["condition", "auprc", "auprc_sd", "auroc", "recall", "recall_s2", "steps_total"]]
    out += ["## Training budget: is the federation cost under-training? (thesis Table 4.2)", "",
            md_table(bs), ""]

    rs = pd.read_csv(os.path.join(R, "tenure", "rates_summary.csv"))
    out += ["## Per-active-day rates: does detection survive without tenure? (thesis Table 4.7)", "",
            md_table(rs.drop(columns=["n"])), ""]

    ts = pd.read_csv(os.path.join(R, "time_cutoff", "summary.csv"), header=[0, 1], index_col=[0, 1])
    t = pd.DataFrame({"AUPRC": ts[("auprc", "mean")], "AUPRC sd": ts[("auprc", "std")],
                      "AUROC": ts[("auroc", "mean")], "Recall": ts[("recall", "mean")]}).reset_index()
    t.columns = ["Condition", "Variant", "AUPRC", "AUPRC sd", "AUROC", "Recall"]
    out += ["## Detection before the attack (thesis Tables 4.8 and 4.9)", "",
            "V0 = whole period; V1 = activity before the recorded attack start; V1b = before the first "
            "removable-drive event when it comes up to 30 days earlier.", "", md_table(t), ""]

    te = pd.read_csv(os.path.join(R, "text_event_level", "summary.csv"))
    out += ["## Email text, event level (thesis Table 4.11)", "",
            "Each row is one email. Chance AUPRC is about 0.005.", "",
            md_table(te[["model", "auprc_mean", "auprc_sd", "auroc_mean", "precision", "recall",
                         "insiders_found", "insiders_in_test"]], 4), ""]

    tb = pd.read_csv(os.path.join(R, "text_plus_behaviour", "summary.csv"))
    out += ["## Text score added to the user-level detector (thesis Table 4.12)", "",
            md_table(tb.drop(columns=["folds"])), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="docs/results_tables.md")
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    os.makedirs(os.path.dirname(args.tables), exist_ok=True)
    figures(args.results, args.figures)
    with open(args.tables, "w", encoding="utf-8") as fh:
        fh.write(tables(args.results))
    print(f"Figures written to {args.figures}/, tables to {args.tables}")


if __name__ == "__main__":
    main()
