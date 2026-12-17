#!/usr/bin/env python3
"""
Statistical analysis, Wilcoxon signed-rank tests (seed-level and instance-level),
Dolan-More performance profiles, LaTeX tables, and publication-quality figures
(PDF + PNG) for the LIPIcs paper.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})

ALGO_LABELS = {
    "random": "Random (Forgy)",
    "kmeans++": "k-means++",
    "greedy_kmeans++": "Greedy k-means++",
    "kmeans_parallel": "k-means||",
    "kmeans_parallel_1t": "k-means|| (1T)",
    "kmeans_parallel_6t": "k-means|| (6T)",
    "multi_random_eq_time": "Multi-Random (Eq.T)",
    "sklearn_kpp_lloyd": "sklearn (Lloyd)",
    "sklearn_kpp_elkan": "sklearn (Elkan)",
    "mlpack_kpp_lloyd": "mlpack stock (Lloyd)",
    "mlpack_kpp_elkan": "mlpack stock (Elkan)",
    "mlpack_fixed_kpp_lloyd": "mlpack fixed (Lloyd)",
    "mlpack_fixed_kpp_elkan": "mlpack fixed (Elkan)",
}

DS_LABELS = {
    "synth_separated": "Synth-Sep",
    "synth_overlapping": "Synth-Ovl",
    "synth_imbalanced": "Synth-Imb",
    "uci_pendigits": "UCI-PenDigits",
    "uci_shuttle": "UCI-Shuttle",
    "uci_letter": "UCI-Letter",
    "uci_covertype_100k": "UCI-Covertype",
    "mnist_784": "MNIST-784",
}


def pretty_algo(name: str) -> str:
    return ALGO_LABELS.get(name, name.replace("_", " "))


def pretty_ds(name: str) -> str:
    return DS_LABELS.get(name, name.replace("_", "-"))


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("||", r"$\parallel$")


def iqr(series: pd.Series) -> float:
    return float(series.quantile(0.75) - series.quantile(0.25))


def sig_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = b - a
    if len(diff) < 5 or np.all(np.abs(diff) <= 1e-12 * np.maximum(1.0, np.abs(a))):
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def plot_performance_profiles(summary: pd.DataFrame, fig_dir: Path) -> None:
    core_algos = [
        a for a in [
            "random",
            "kmeans++",
            "greedy_kmeans++",
            "kmeans_parallel_1t",
            "kmeans_parallel_6t",
            "multi_random_eq_time",
            "sklearn_kpp_lloyd",
            "sklearn_kpp_elkan",
        ]
        if a in summary["algorithm"].unique()
    ]
    sub = summary[summary["algorithm"].isin(core_algos)].copy()
    instances = list(sub.groupby(["dataset", "k"]).groups.keys())
    if len(instances) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    metrics = [
        ("med_sse", "Final SSE Ratio ($\\tau$)", "Performance Profile: Final Cost (SSE)", 1.5),
        ("med_total_ms", "Total Time Ratio ($\\tau$)", "Performance Profile: Total Runtime", 4.0),
    ]
    for ax, (col, xlabel, title, max_tau) in zip(axes, metrics):
        best_per_inst = sub.groupby(["dataset", "k"])[col].transform("min")
        sub["ratio"] = sub[col] / best_per_inst.clip(lower=1e-12)
        taus = np.linspace(1.0, max_tau, 250)
        for algo in core_algos:
            ratios = sub[sub["algorithm"] == algo]["ratio"].values
            if len(ratios) == 0:
                continue
            ys = [np.mean(ratios <= t) for t in taus]
            ax.plot(taus, ys, linewidth=1.8, label=pretty_algo(algo))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Fraction of Instances Solved Within $\\tau \\times$ Best")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "performance_profiles.png")
    fig.savefig(fig_dir / "performance_profiles.pdf")
    plt.close(fig)


def analyze_tuning(results_dir: Path, tab_dir: Path) -> None:
    path = results_dir / "tuning_results.csv"
    if not path.exists():
        print("[SKIP] tuning_results.csv not found")
        return
    df = pd.read_csv(path)
    summary = (
        df.groupby(["dataset", "rounds", "oversampling"])
        .agg(med_sse=("final_sse", "median"), med_time=("total_time_ms", "median"), med_seed=("seeding_time_ms", "median"))
        .reset_index()
    )
    best_per_ds = summary.groupby("dataset")["med_sse"].transform("min")
    summary["rel_sse"] = summary["med_sse"] / best_per_ds
    agg = (
        summary.groupby(["rounds", "oversampling"])
        .agg(
            mean_rel_sse=("rel_sse", "mean"),
            mean_seed_ms=("med_seed", "mean"),
            mean_total_ms=("med_time", "mean"),
        )
        .reset_index()
        .sort_values(["mean_rel_sse", "mean_total_ms"])
    )
    agg.to_csv(tab_dir / "tuning_summary.csv", index=False)

    best_r = int(agg.iloc[0]["rounds"])
    best_ov = float(agg.iloc[0]["oversampling"])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Hyperparameter tuning for \texttt{k-means$\parallel$} on the held-out training split (\texttt{Synth-Imb} $k{=}25$ and \texttt{UCI-PenDigits} $k{=}20$). Selected configuration in \textbf{bold}.}",
        r"\label{tab:tuning}",
        r"\small",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"Rounds $r$ & Oversampling $\ell/k$ & Mean Rel. SSE & Mean Seed (ms) & Mean Total (ms) \\",
        r"\midrule",
    ]
    for _, row in agg.sort_values(["rounds", "oversampling"]).iterrows():
        is_best = int(row["rounds"]) == best_r and abs(float(row["oversampling"]) - best_ov) < 1e-9
        r_s = f"{int(row['rounds'])}"
        ov_s = f"{row['oversampling']:.1f}"
        sse_s = f"{row['mean_rel_sse']:.4f}"
        sd_s = f"{row['mean_seed_ms']:.2f}"
        tot_s = f"{row['mean_total_ms']:.2f}"
        if is_best:
            lines.append(
                rf"\textbf{{{r_s}}} & \textbf{{{ov_s}}} & \textbf{{{sse_s}}} & \textbf{{{sd_s}}} & \textbf{{{tot_s}}} \\"
            )
        else:
            lines.append(f"{r_s} & {ov_s} & {sse_s} & {sd_s} & {tot_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tab_dir / "tuning_table.tex").write_text("\n".join(lines), encoding="utf-8")


def analyze_main(results_dir: Path, fig_dir: Path, tab_dir: Path) -> None:
    path = results_dir / "main_results.csv"
    if not path.exists():
        print("[SKIP] main_results.csv not found")
        return

    df = pd.read_csv(path)
    summary = (
        df.groupby(["dataset", "k", "algorithm"])
        .agg(
            med_sse=("final_sse", "median"),
            iqr_sse=("final_sse", iqr),
            med_init_sse=("initial_sse", "median"),
            med_seed_ms=("seeding_time_ms", "median"),
            med_lloyd_ms=("lloyd_time_ms", "median"),
            med_total_ms=("total_time_ms", "median"),
            iqr_total_ms=("total_time_ms", iqr),
            med_iters=("iterations", "median"),
            med_dist_evals=("total_dist_evals", "median"),
            med_mem_kb=("peak_memory_kb", "median"),
        )
        .reset_index()
    )
    summary.to_csv(tab_dir / "main_summary.csv", index=False)

    # 1) Seed-level Wilcoxon paired by (dataset, k, seed) vs kmeans++
    print("\n=== Wilcoxon Signed-Rank Tests (Seed-Paired vs. kmeans++) ===")
    kpp = df[df["algorithm"] == "kmeans++"].set_index(["dataset", "k", "seed"])
    stat_rows = []
    for algo in sorted(df["algorithm"].unique()):
        if algo == "kmeans++":
            continue
        other = df[df["algorithm"] == algo].set_index(["dataset", "k", "seed"])
        common = kpp.index.intersection(other.index)
        if len(common) < 5:
            continue
        sse_a = kpp.loc[common, "final_sse"].values
        sse_b = other.loc[common, "final_sse"].values
        t_a = kpp.loc[common, "total_time_ms"].values
        t_b = other.loc[common, "total_time_ms"].values
        it_a = kpp.loc[common, "iterations"].values
        it_b = other.loc[common, "iterations"].values

        p_sse = safe_wilcoxon(sse_a, sse_b)
        p_time = safe_wilcoxon(t_a, t_b)
        p_iter = safe_wilcoxon(it_a, it_b) if np.all(it_b > 0) else np.nan
        stat_rows.append({
            "comparison": f"{algo} vs kmeans++",
            "algorithm": algo,
            "n_pairs": len(common),
            "median_sse_ratio": float(np.median(sse_b / sse_a)),
            "wilcoxon_p_sse": p_sse,
            "sse_sig": sig_stars(p_sse),
            "median_time_ratio": float(np.median(t_b / t_a)),
            "wilcoxon_p_time": p_time,
            "time_sig": sig_stars(p_time),
            "median_iter_ratio": float(np.median(it_b / np.maximum(it_a, 1))) if np.all(it_b > 0) else np.nan,
            "wilcoxon_p_iter": p_iter,
        })
    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        print(stat_df[["comparison", "n_pairs", "median_sse_ratio", "wilcoxon_p_sse", "sse_sig", "median_time_ratio", "wilcoxon_p_time", "time_sig"]].to_string(index=False))
        stat_df.to_csv(tab_dir / "wilcoxon_tests.csv", index=False)

    # 2) Instance-level Wilcoxon paired by (dataset, k) medians vs kmeans++
    print("\n=== Wilcoxon Signed-Rank Tests (Instance-Level Medians vs. kmeans++) ===")
    kpp_inst = summary[summary["algorithm"] == "kmeans++"].set_index(["dataset", "k"])
    inst_rows = []
    for algo in sorted(summary["algorithm"].unique()):
        if algo == "kmeans++":
            continue
        other = summary[summary["algorithm"] == algo].set_index(["dataset", "k"])
        common = kpp_inst.index.intersection(other.index)
        if len(common) < 5:
            continue
        sse_a = kpp_inst.loc[common, "med_sse"].values
        sse_b = other.loc[common, "med_sse"].values
        t_a = kpp_inst.loc[common, "med_total_ms"].values
        t_b = other.loc[common, "med_total_ms"].values
        p_sse = safe_wilcoxon(sse_a, sse_b)
        p_time = safe_wilcoxon(t_a, t_b)
        inst_rows.append({
            "comparison": f"{algo} vs kmeans++",
            "algorithm": algo,
            "n_instances": len(common),
            "median_sse_ratio": float(np.median(sse_b / sse_a)),
            "wilcoxon_p_sse": p_sse,
            "sse_sig": sig_stars(p_sse),
            "median_time_ratio": float(np.median(t_b / t_a)),
            "wilcoxon_p_time": p_time,
            "time_sig": sig_stars(p_time),
        })
    inst_df = pd.DataFrame(inst_rows)
    if not inst_df.empty:
        print(inst_df.to_string(index=False))
        inst_df.to_csv(tab_dir / "wilcoxon_instances.csv", index=False)

        # Export Wilcoxon summary LaTeX table
        wlines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Paired Wilcoxon signed-rank tests against \texttt{k-means++} across all held-out instances (ratios $<1$ favor the competitor; $>1$ favor \texttt{k-means++}). Significance: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
            r"\label{tab:wilcoxon}",
            r"\small",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Competitor vs.\ \texttt{k-means++} & Inst. & SSE Ratio & $p_{\text{SSE}}$ (Inst.) & Time Ratio & $p_{\text{Time}}$ (Inst.) & $p_{\text{SSE}}$ (Seeds) \\",
            r"\midrule",
        ]
        seed_map = stat_df.set_index("algorithm") if not stat_df.empty else pd.DataFrame()
        for _, r in inst_df.iterrows():
            al = r["algorithm"]
            p_seed_s = "--"
            if not seed_map.empty and al in seed_map.index:
                ps = float(seed_map.loc[al, "wilcoxon_p_sse"])
                st = sig_stars(ps)
                p_seed_s = f"{ps:.2e}" + (f"$^{{{st}}}$" if st not in ("", "ns") else "")
            s_sig = "" if r["sse_sig"] == "ns" else f"$^{{{r['sse_sig']}}}$"
            t_sig = "" if r["time_sig"] == "ns" else f"$^{{{r['time_sig']}}}$"
            wlines.append(
                f"{tex_escape(pretty_algo(al))} & {int(r['n_instances'])} & "
                f"{r['median_sse_ratio']:.3f} & {r['wilcoxon_p_sse']:.3g}{s_sig} & "
                f"{r['median_time_ratio']:.3f} & {r['wilcoxon_p_time']:.3g}{t_sig} & {p_seed_s} \\\\"
            )
        wlines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (tab_dir / "wilcoxon_table.tex").write_text("\n".join(wlines), encoding="utf-8")

    # Per-(dataset, k) Wilcoxon lookup for main table significance markers vs kmeans++
    per_inst_sig = {}
    for (ds, k_val), grp_df in df.groupby(["dataset", "k"]):
        kpp_sub = grp_df[grp_df["algorithm"] == "kmeans++"].set_index("seed")
        for algo, a_df in grp_df.groupby("algorithm"):
            if algo == "kmeans++":
                continue
            a_sub = a_df.set_index("seed")
            common = kpp_sub.index.intersection(a_sub.index)
            if len(common) >= 5:
                p_s = safe_wilcoxon(kpp_sub.loc[common, "final_sse"].values, a_sub.loc[common, "final_sse"].values)
                p_t = safe_wilcoxon(kpp_sub.loc[common, "total_time_ms"].values, a_sub.loc[common, "total_time_ms"].values)
                per_inst_sig[(ds, k_val, algo)] = (sig_stars(p_s), sig_stars(p_t))

    # Main LaTeX table (selected representative k per dataset + full table in appendix)
    algo_order = [
        "random",
        "multi_random_eq_time",
        "kmeans++",
        "greedy_kmeans++",
        "kmeans_parallel_1t",
        "kmeans_parallel_6t",
        "sklearn_kpp_lloyd",
        "sklearn_kpp_elkan",
        "mlpack_kpp_lloyd",
        "mlpack_fixed_kpp_lloyd",
        "mlpack_fixed_kpp_elkan",
    ]
    present_order = [a for a in algo_order if a in summary["algorithm"].unique()]
    extra_algos = [a for a in sorted(summary["algorithm"].unique()) if a not in present_order]
    ordered_algos = present_order + extra_algos

    def build_main_tex(sub_summary: pd.DataFrame, caption: str, label: str) -> str:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\scriptsize",
            r"\begin{tabular}{lrlrrrrr}",
            r"\toprule",
            r"Dataset & $k$ & Algorithm & Final SSE (IQR) & Total ms & Seed ms & Iters & Dist. Evals \\",
            r"\midrule",
        ]
        for (ds, k_val), grp in sub_summary.groupby(["dataset", "k"]):
            best_sse = grp["med_sse"].min()
            best_time = grp["med_total_ms"].min()
            ds_s = tex_escape(pretty_ds(str(ds)))
            grp_map = grp.set_index("algorithm")
            first_row = True
            for algo in ordered_algos:
                if algo not in grp_map.index:
                    continue
                row = grp_map.loc[algo]
                algo_s = tex_escape(pretty_algo(algo))
                s_mark, t_mark = per_inst_sig.get((ds, k_val, algo), ("", ""))
                s_sup = f"$^{{{s_mark}}}$" if s_mark not in ("", "ns") else ""
                t_sup = f"$^{{{t_mark}}}$" if t_mark not in ("", "ns") else ""

                sse_core = f"{row['med_sse']:.3e}"
                if abs(row["med_sse"] - best_sse) <= 1e-12 * max(1.0, abs(best_sse)):
                    sse_core = r"\textbf{" + sse_core + "}"
                sse_str = f"{sse_core}{s_sup}"

                t_core = f"{row['med_total_ms']:.1f}"
                if abs(row["med_total_ms"] - best_time) <= 1e-12:
                    t_core = r"\textbf{" + t_core + "}"
                t_str = f"{t_core}{t_sup}"

                is_ext = algo.startswith("mlpack_") or algo.startswith("sklearn_")
                seed_str = "--" if is_ext else f"{row['med_seed_ms']:.1f}"
                iter_str = "--" if algo.startswith("mlpack_") else f"{row['med_iters']:.1f}"
                dist_str = "--" if is_ext else f"{row['med_dist_evals']/1e6:.2f}M"

                ds_cell = ds_s if first_row else ""
                k_cell = f"{int(k_val)}" if first_row else ""
                first_row = False
                lines.append(
                    f"{ds_cell} & {k_cell} & {algo_s} & {sse_str} & {t_str} & {seed_str} & {iter_str} & {dist_str} \\\\"
                )
            lines.append(r"\midrule")
        if lines[-1] == r"\midrule":
            lines.pop()
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)

    # Full table
    full_tex = build_main_tex(
        summary,
        r"Complete experimental results across all held-out datasets and $k$ values (medians over repeated seeds; best SSE and total time per instance in \textbf{bold}; Wilcoxon significance vs.\ \texttt{k-means++}: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$; ``--'' indicates metric not exposed by external library).",
        "tab:full-results",
    )
    (tab_dir / "main_table.tex").write_text(full_tex, encoding="utf-8")

    # Compact table: pick largest k (or representative k=25/50) per dataset for main text
    rep_rows = []
    for ds, g in summary.groupby("dataset"):
        ks = sorted(g["k"].unique())
        pick_k = 50 if 50 in ks else ks[-1]
        rep_rows.append(g[g["k"] == pick_k])
    compact_df = pd.concat(rep_rows, ignore_index=True)
    compact_tex = build_main_tex(
        compact_df,
        r"Main benchmark comparison at representative $k$ per held-out dataset (medians over repeated seeds; best SSE and total time in \textbf{bold}; Wilcoxon vs.\ \texttt{k-means++}: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).",
        "tab:main-results",
    )
    (tab_dir / "main_table_compact.tex").write_text(compact_tex, encoding="utf-8")

    # Stacked bar chart: Seeding vs Lloyd time for largest k per dataset (log y if needed)
    core_algos = [
        a for a in ["random", "kmeans++", "greedy_kmeans++", "kmeans_parallel_1t", "kmeans_parallel_6t"]
        if a in summary["algorithm"].unique()
    ]
    sub = summary[summary["algorithm"].isin(core_algos)].copy()
    max_k = sub.groupby("dataset")["k"].transform("max")
    sub = sub[sub["k"] == max_k]
    datasets = sorted(sub["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(core_algos))

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, algo in enumerate(core_algos):
        s_times, l_times = [], []
        for ds in datasets:
            row = sub[(sub["dataset"] == ds) & (sub["algorithm"] == algo)]
            s_times.append(float(row["med_seed_ms"].iloc[0]) if not row.empty else 0.0)
            l_times.append(float(row["med_lloyd_ms"].iloc[0]) if not row.empty else 0.0)
        offset = x + (idx - len(core_algos) / 2 + 0.5) * width
        col = colors[idx % len(colors)]
        ax.bar(offset, s_times, width, label=f"{pretty_algo(algo)}", color=col, alpha=0.95)
        ax.bar(offset, l_times, width, bottom=s_times, color=col, alpha=0.35, hatch="//", edgecolor=col)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{pretty_ds(d)}\n(k={int(sub[sub['dataset']==d]['k'].iloc[0])})" for d in datasets], rotation=12, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Median Runtime (ms, log scale)")
    ax.set_title("Runtime Breakdown: Seeding (solid) vs. Lloyd's Iterations (hatched)")
    ax.legend(ncol=3, frameon=True, loc="upper left")
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    fig.savefig(fig_dir / "time_breakdown.png")
    fig.savefig(fig_dir / "time_breakdown.pdf")
    plt.close(fig)

    # Performance profiles
    plot_performance_profiles(summary, fig_dir)


def analyze_scaling(results_dir: Path, fig_dir: Path) -> None:
    path = results_dir / "scaling_results.csv"
    if not path.exists():
        print("[SKIP] scaling_results.csv not found")
        return

    df = pd.read_csv(path)
    for sweep, x_col, xlabel, fname in [
        ("scale_n", "n", "Number of Points ($n$)", "scaling_n_loglog"),
        ("scale_k", "k", "Number of Clusters ($k$)", "scaling_k_loglog"),
    ]:
        sub = df[df["sweep"] == sweep]
        if sub.empty:
            continue
        grp_seed = sub.groupby(["algorithm", x_col])["seeding_time_ms"].median().reset_index()
        grp_tot = sub.groupby(["algorithm", x_col])["total_time_ms"].median().reset_index()

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        for ax, grp, ycol, ylabel, title in [
            (axes[0], grp_seed, "seeding_time_ms", "Median Seeding Time (ms)", f"Seeding Time vs. ${x_col}$ (Log-Log)"),
            (axes[1], grp_tot, "total_time_ms", "Median Total Time (ms)", f"Total Time vs. ${x_col}$ (Log-Log)"),
        ]:
            for algo, g in grp.groupby("algorithm"):
                g = g.sort_values(x_col)
                ax.loglog(g[x_col], g[ycol].clip(lower=1e-4), marker="o", linewidth=1.7, label=pretty_algo(algo))
            xs = np.sort(grp[x_col].unique())
            kpp_g = grp[grp["algorithm"] == "kmeans++"].sort_values(x_col)
            if not kpp_g.empty:
                y0 = float(kpp_g[ycol].iloc[0])
                x0 = float(kpp_g[x_col].iloc[0])
                ref_y = y0 * (xs / x0)
                ax.loglog(xs, ref_y, "k--", alpha=0.6, label=f"Theoretical $O({x_col})$ slope")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(frameon=True)
            ax.grid(True, which="both", linestyle="--", alpha=0.35)

        fig.tight_layout()
        fig.savefig(fig_dir / f"{fname}.png")
        fig.savefig(fig_dir / f"{fname}.pdf")
        plt.close(fig)


def analyze_ablations(results_dir: Path, fig_dir: Path, tab_dir: Path) -> None:
    path = results_dir / "ablation_results.csv"
    if not path.exists():
        print("[SKIP] ablation_results.csv not found")
        return

    df = pd.read_csv(path)

    # 1) Thread scaling plot
    ts = df[df["ablation"] == "thread_scaling"]
    if not ts.empty:
        grp = ts.groupby(["algorithm", "threads"]).agg(
            seed_ms=("seeding_time_ms", "median"),
            total_ms=("total_time_ms", "median"),
        ).reset_index()
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for algo, g in grp.groupby("algorithm"):
            g = g.sort_values("threads")
            t1 = float(g[g["threads"] == 1]["seed_ms"].iloc[0])
            speedup = t1 / g["seed_ms"]
            ax.plot(g["threads"], speedup, marker="s", linewidth=2.0, label=f"{pretty_algo(algo)} (seeding)")
        max_t = int(grp["threads"].max())
        ax.plot([1, max_t], [1, max_t], "k--", alpha=0.5, label="Ideal linear speedup")
        ax.set_xlabel("Worker Threads")
        ax.set_ylabel("Seeding Speedup (vs. 1 thread)")
        ax.set_title("Multicore Scaling of Seeding ($k=100$)")
        ax.legend(frameon=True)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.savefig(fig_dir / "ablation_threads.png")
        fig.savefig(fig_dir / "ablation_threads.pdf")
        plt.close(fig)

    # 2) Standard vs Elkan Lloyd ablation table & plot
    lv = df[df["ablation"] == "lloyd_variant"]
    if not lv.empty:
        grp = lv.groupby(["algorithm", "lloyd_variant"]).agg(
            med_sse=("final_sse", "median"),
            med_seed=("seeding_time_ms", "median"),
            med_lloyd=("lloyd_time_ms", "median"),
            med_total=("total_time_ms", "median"),
            med_dist=("total_dist_evals", "median"),
            med_iters=("iterations", "median"),
        ).reset_index()
        grp["seed_pct"] = 100.0 * grp["med_seed"] / grp["med_total"].clip(lower=1e-9)
        grp.to_csv(tab_dir / "ablation_lloyd.csv", index=False)

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Ablation: Standard Lloyd vs.\ Elkan triangle-inequality Lloyd on \texttt{UCI-Shuttle} ($k{=}50$, single-threaded). Faster Lloyd increases the relative share of seeding time.}",
            r"\label{tab:ablation-lloyd}",
            r"\small",
            r"\begin{tabular}{llrrrrr}",
            r"\toprule",
            r"Seeding & Lloyd Variant & Seed (ms) & Lloyd (ms) & Total (ms) & Seed Share & Dist. Evals \\",
            r"\midrule",
        ]
        for _, r in grp.sort_values(["algorithm", "lloyd_variant"]).iterrows():
            lines.append(
                f"{tex_escape(pretty_algo(r['algorithm']))} & {r['lloyd_variant']} & "
                f"{r['med_seed']:.1f} & {r['med_lloyd']:.1f} & {r['med_total']:.1f} & "
                f"{r['seed_pct']:.1f}\\% & {r['med_dist']/1e6:.2f}M \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (tab_dir / "ablation_lloyd_table.tex").write_text("\n".join(lines), encoding="utf-8")

        # Side-by-side bar chart
        algos = [a for a in ["random", "kmeans++", "greedy_kmeans++", "kmeans_parallel"] if a in grp["algorithm"].unique()]
        x = np.arange(len(algos))
        w = 0.35
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for idx, var in enumerate(["standard", "elkan"]):
            vals = [float(grp[(grp["algorithm"] == a) & (grp["lloyd_variant"] == var)]["med_total"].iloc[0]) for a in algos]
            ax.bar(x + (idx - 0.5) * w, vals, w, label=f"{var.capitalize()} Lloyd")
        ax.set_xticks(x)
        ax.set_xticklabels([pretty_algo(a) for a in algos], rotation=12, ha="right")
        ax.set_ylabel("Median Total Time (ms)")
        ax.set_title("Ablation: Impact of Elkan Acceleration on Total Runtime ($k=50$)")
        ax.legend(frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.savefig(fig_dir / "ablation_lloyd.png")
        fig.savefig(fig_dir / "ablation_lloyd.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    tab_dir = args.results_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    analyze_tuning(args.results_dir, tab_dir)
    analyze_main(args.results_dir, fig_dir, tab_dir)
    analyze_scaling(args.results_dir, fig_dir)
    analyze_ablations(args.results_dir, fig_dir, tab_dir)
    print(f"\n[OK] Figures saved in {fig_dir} and tables saved in {tab_dir}")


if __name__ == "__main__":
    main()
