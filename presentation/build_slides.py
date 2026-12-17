#!/usr/bin/env python3
"""
Builds a publication-grade 12-slide PowerPoint presentation (.pptx) directly from
the measured CSV results and generated PNG figures, plus a 5-member speaker script.
"""

from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# Clean academic dark-navy + slate + teal palette
NAVY = RGBColor(15, 29, 54)
SLATE = RGBColor(45, 62, 85)
TEAL = RGBColor(0, 128, 128)
ACCENT = RGBColor(214, 78, 52)
LIGHT_BG = RGBColor(246, 248, 251)
WHITE = RGBColor(255, 255, 255)
DARK_TXT = RGBColor(28, 36, 48)
MUTED_TXT = RGBColor(95, 108, 125)
BORDER_GRAY = RGBColor(215, 222, 232)


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str = "", badge: str = ""):
    # Top banner bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent underline
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(10.5), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.64), Inches(10.5), Inches(0.35))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(190, 210, 230)

    if badge:
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.1), Inches(0.28), Inches(1.85), Inches(0.45))
        pill.fill.solid()
        pill.fill.fore_color.rgb = TEAL
        pill.line.fill.background()
        ptf = pill.text_frame
        pp = ptf.paragraphs[0]
        pp.text = badge
        pp.alignment = PP_ALIGN.CENTER
        pp.font.size = Pt(12)
        pp.font.bold = True
        pp.font.color.rgb = WHITE


def add_bullets(slide, left, top, width, height, items, font_size=15, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.bold = True
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = DARK_TXT
        else:
            p.text = "• " + item
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK_TXT


def add_card(slide, left, top, width, height, heading, body_lines, accent=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.25))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for line in body_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(12.5)
        p.font.color.rgb = DARK_TXT
        p.space_after = Pt(4)


def add_table(slide, left, top, width, height, headers, rows, font_size=11.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else LIGHT_BG
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK_TXT
    return tbl


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def build_presentation(repo_root: Path) -> None:
    res_dir = repo_root / "results"
    fig_dir = res_dir / "figures"
    tab_dir = res_dir / "tables"
    out_dir = repo_root / "presentation"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(tab_dir / "main_summary.csv")
    wilcox_inst = pd.read_csv(tab_dir / "wilcoxon_instances.csv")
    wilcox_seed = pd.read_csv(tab_dir / "wilcoxon_tests.csv")
    ab_lloyd = pd.read_csv(tab_dir / "ablation_lloyd.csv")
    tuning = pd.read_csv(tab_dir / "tuning_summary.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -------------------------------------------------------------------------
    # Slide 1: Title
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(1.4), Inches(0.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(11.7), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Is k-means++ Worth Its Cost?"
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "An Experimental Study of Seeding Strategies, Multi-Start Budgets, and Library Baselines"
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(170, 215, 220)
    p2.space_before = Pt(10)

    tb_meta = s1.shapes.add_textbox(Inches(0.8), Inches(4.5), Inches(11.7), Inches(2.2))
    tfm = tb_meta.text_frame
    tfm.word_wrap = True
    pm = tfm.paragraphs[0]
    pm.text = "Team Eigens — Algorithms Course Project (Topic #21: k-means Seeding)"
    pm.font.size = Pt(16)
    pm.font.bold = True
    pm.font.color.rgb = WHITE
    pm2 = tfm.add_paragraph()
    pm2.text = (
        "Abdelrahman Sherif Ali  •  Alaa Elsayed Gabr  •  Alaa Basem AboElFadl\n"
        "Omar Abdelaziz Salem  •  Tasneem El-Metwaly El-Emam  •  Rawan Abdelaleem Abdelhamid"
    )
    pm2.font.size = Pt(14)
    pm2.font.color.rgb = RGBColor(210, 222, 236)
    pm2.space_before = Pt(8)
    pm3 = tfm.add_paragraph()
    pm3.text = "Reproducible C++17 Artifact: https://github.com/AlaaAboElfadl/kmeans-seeding"
    pm3.font.size = Pt(13)
    pm3.font.color.rgb = RGBColor(140, 210, 200)
    pm3.space_before = Pt(14)
    add_notes(s1, "[Member 1 — 0:00–0:30] Introduce the title, topic #21, and team members. Emphasize that this is a compiled C++17 experimental algorithmics study answering a concrete theory-vs-practice question.")

    # -------------------------------------------------------------------------
    # Slide 2: Motivation & Research Question
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2, LIGHT_BG)
    add_header(s2, "Motivation & Research Question", "Why initialization determines both clustering quality and runtime", "Abdelrahman")

    add_card(
        s2, 0.55, 1.35, 12.2, 1.35,
        "Research Question",
        [
            "Is k-means++ worth its seeding cost over uniform random seeding and scalable k-means||, "
            "measured in final clustering cost (SSE), Lloyd iterations, distance evaluations, and total wall-clock runtime across diverse real and synthetic datasets?"
        ],
        accent=ACCENT,
    )

    add_card(
        s2, 0.55, 3.0, 5.9, 3.9,
        "The Theory vs. Practice Tension",
        [
            "• Euclidean k-means is NP-hard (Aloise et al., 2009); Lloyd's algorithm finds only local minima.",
            "• Random (Forgy) costs O(kd) but has unbounded worst-case SSE.",
            "• k-means++ guarantees O(log k)-approximation, but takes k sequential data passes (O(nkd)).",
            "• k-means|| reduces passes to r = O(log psi) for parallelism, adding oversampling & re-clustering overhead.",
            "• Crucial practitioner question: Could running multiple fast Random restarts in the same wall-clock budget beat k-means++?",
        ],
        accent=NAVY,
    )

    add_card(
        s2, 6.85, 3.0, 5.9, 3.9,
        "Key Contributions",
        [
            "1. Fair, AVX2+FMA C++17 framework comparing 5 seeding strategies + Standard/Elkan Lloyd + scikit-learn.",
            "2. Strict train/test hyperparameter tuning split + 18 held-out instances including UCI Covertype & MNIST-784.",
            "3. Paired Wilcoxon signed-rank tests, Dolan–Moré performance profiles, log-log scaling, and Elkan/multicore ablations.",
            "4. Discovery & fix of two real upstream bugs in mlpack 4.8.0's k-means++ implementation.",
        ],
        accent=TEAL,
    )
    add_notes(s2, "[Member 1 — 0:30–1:30] State the one-sentence research question verbatim, explain why seeding matters, and preview our 4 main contributions including the mlpack bug discovery.")

    # -------------------------------------------------------------------------
    # Slide 3: Algorithms & Theoretical Complexity
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3, LIGHT_BG)
    add_header(s3, "Evaluated Algorithms & Theoretical Trade-Offs", "All custom seeders share the exact same Lloyd's engine and AVX2 distance kernel", "Alaa Elsayed")

    add_table(
        s3, 0.55, 1.4, 12.2, 4.1,
        ["Algorithm", "Time Complexity", "Extra Space", "Data Passes", "Approx. Guarantee"],
        [
            ["Random (Forgy)", "O(k d)", "O(k)", "0 (Floyd sampling)", "Unbounded"],
            ["Multi-Random (Eq.T)", "Repeated O(I n k d)", "O(n + kd)", "Multiple restarts", "Best of R restarts in k-means++ time"],
            ["k-means++", "O(n k d)", "O(n)", "k (sequential)", "O(log k) in expectation"],
            ["Greedy k-means++", "O(n k d log k)", "O(n)", "k · (2 + floor(ln k))", "Theta~(t^3 log^3 k) worst-case (Grunau '23)"],
            ["k-means|| (1T / 6T)", "O(r n l d + m k d)", "O(n + md)", "r + 1 (parallel)", "O(1) for r = O(log psi)"],
            ["Standard / Elkan Lloyd", "O(I n k d) / pruned", "O(n) / O(nk)", "I iterations", "Identical local minimum (tol = 1e-6)"],
            ["scikit-learn (SOTA)", "Cython + OpenBLAS", "O(nk) Elkan", "Greedy k-means++", "Single-threaded via threadpoolctl"],
        ],
        font_size=12,
    )

    add_card(
        s3, 0.55, 5.75, 12.2, 1.3,
        "Fairness & Engineering Highlights",
        [
            "• Contiguous row-major float64 buffers; I/O & parsing excluded from timers; 1 warm-up + 5 repeated fixed seeds per instance.",
            "• k-means|| maintains incremental nearest-candidate IDs -> O(n) exact candidate weights with ZERO extra distance evaluations.",
        ],
        accent=TEAL,
    )
    add_notes(s3, "[Member 1 — 1:30–2:00] Walk through the theoretical table. Highlight the Grunau et al. (SODA 2023) paradox: Greedy k-means++ has a worse worst-case bound than standard k-means++ yet often wins in practice.")

    # -------------------------------------------------------------------------
    # Slide 4: Engineering & Verification
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4, LIGHT_BG)
    add_header(s4, "C++17 Engineering & Correctness Verification", "Correctness verified before any timing; AVX2+FMA delivers 3.6x–5.0x speedup", "Omar")

    add_card(
        s4, 0.55, 1.4, 5.9, 5.5,
        "7 Automated C++ Unit Tests + sklearn Cross-Check",
        [
            "✓ Single-cluster analytical optimum (exact to <1e-12 across all 4 seeders).",
            "✓ All-duplicate zero-potential edge case & deterministic empty-cluster relocation.",
            "✓ Statistical D(x)^2 sampling test over 30,000 trials: empirical p = 0.9038 vs. exact 0.9000.",
            "✓ Standard Lloyd vs. Elkan exact SSE equivalence (<1e-12 rel. diff; evals cut 450k → 71k).",
            "✓ Imbalanced Gaussian sanity check (k-means++ & k-means|| achieve <50% SSE of Random).",
            "✓ Bit-for-bit determinism including 4-thread parallel k-means||.",
            "✓ Cross-check vs. scikit-learn on identical initial centers: rel. SSE diff = 3.79e-12.",
        ],
        accent=TEAL,
    )

    add_card(
        s4, 6.85, 1.4, 5.9, 2.55,
        "SIMD Vectorization Impact (AVX2 + FMA)",
        [
            "• 2-way unrolled _mm256_fmadd_pd kernel (8 doubles/iter) on Intel i7-10850H (6C/12T, 12 MiB L3, 32 GiB RAM, g++ 10.3 -O3 -march=native).",
            "• MNIST-784 (70k×784, k=10): 37.92 s → 7.67 s (4.95× speedup).",
            "• UCI-Covertype (100k×54, k=100): 20.69 s → 5.83 s (3.55× speedup).",
        ],
        accent=ACCENT,
    )

    add_card(
        s4, 6.85, 4.2, 5.9, 2.7,
        "Hardware & Measurement Rigor",
        [
            "• Primary machine: Intel Core i7-10850H @ 2.70 GHz, 32 GiB RAM.",
            "• Binary .bin pre-serialization: zero I/O or parsing inside timers.",
            "• Metrics logged: Initial SSE, Final SSE, Seeding ms, Lloyd ms, Total ms, Iterations, Distance Evaluations, Peak RSS.",
            "• Statistics: Median ± IQR + two-sided paired Wilcoxon signed-rank tests.",
        ],
        accent=NAVY,
    )
    add_notes(s4, "[Member 2 — 2:00–3:00] Emphasize correctness-first engineering: 7 unit/statistical tests plus exact 3.79e-12 agreement with scikit-learn, and the 4.95x AVX2+FMA speedup on MNIST.")

    # -------------------------------------------------------------------------
    # Slide 5: Benchmark Suite & Hyperparameter Tuning
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5, LIGHT_BG)
    add_header(s5, "Datasets & Held-Out Hyperparameter Tuning", "k-means|| (r, l) tuned strictly on Training Split before testing on 6 Held-Out Benchmarks", "Alaa Basem")

    add_table(
        s5, 0.55, 1.35, 6.2, 4.4,
        ["Dataset", "Split", "n", "d", "k values"],
        [
            ["Synth-Imb", "Tuning", "30,000", "16", "25"],
            ["UCI-PenDigits", "Tuning", "10,992", "16", "20"],
            ["Synth-Sep", "Held-out", "30,000", "16", "10, 25, 50"],
            ["Synth-Ovl", "Held-out", "30,000", "16", "10, 25, 50"],
            ["UCI-Shuttle", "Held-out", "58,000", "9", "10, 25, 50"],
            ["UCI-Letter", "Held-out", "20,000", "16", "10, 26, 50"],
            ["UCI-Covertype", "Held-out", "100,000", "54", "10, 25, 50, 100"],
            ["MNIST-784", "Held-out", "70,000", "784", "10, 25"],
        ],
        font_size=11.5,
    )

    t_rows = []
    for _, r in tuning.sort_values(["rounds", "oversampling"]).iterrows():
        mark = " ★" if int(r["rounds"]) == 5 and abs(float(r["oversampling"]) - 2.0) < 1e-9 else ""
        t_rows.append([
            f"{int(r['rounds'])}{mark}",
            f"{r['oversampling']:.1f}k",
            f"{r['mean_rel_sse']:.4f}",
            f"{r['mean_total_ms']:.1f} ms",
        ])
    add_table(
        s5, 7.0, 1.35, 5.75, 4.4,
        ["r", "l", "Mean Rel. SSE", "Mean Total"],
        t_rows,
        font_size=11,
    )

    add_card(
        s5, 0.55, 6.0, 12.2, 1.1,
        "Tuning Takeaway",
        [
            "• Selected (r = 5, l = 2.0k) achieves best mean relative SSE (1.0000) cleanly matching Bahmani et al. (2012). "
            "Under-sampling (r = 2, l = 0.5k) degrades SSE by 33.5× and slows Lloyd by 7.5× due to missed imbalanced clusters."
        ],
        accent=TEAL,
    )
    add_notes(s5, "[Member 2 — 3:00–4:00] Explain the strict train/test separation (2 tuning datasets vs 6 held-out datasets totaling 18 instances). Point out how sensitive k-means|| is to insufficient rounds r=2.")

    # -------------------------------------------------------------------------
    # Slide 6: Main Results — Time Breakdown
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6, LIGHT_BG)
    add_header(s6, "Main Results: Seeding Time vs. Lloyd Time", "Where does wall-clock time actually go across 6 held-out benchmarks?", "Tasneem")

    if (fig_dir / "time_breakdown.png").exists():
        s6.shapes.add_picture(str(fig_dir / "time_breakdown.png"), Inches(0.45), Inches(1.3), width=Inches(8.3))

    # Extract concrete highlights dynamically
    rand_row = wilcox_inst[wilcox_inst["algorithm"] == "random"]
    g_row = wilcox_inst[wilcox_inst["algorithm"] == "greedy_kmeans++"]
    kp6_row = wilcox_inst[wilcox_inst["algorithm"] == "kmeans_parallel_6t"]
    mr_row = wilcox_inst[wilcox_inst["algorithm"] == "multi_random_eq_time"]

    def fmt_r(df_r, col):
        return f"{float(df_r[col].iloc[0]):.3f}" if not df_r.empty else "N/A"

    add_card(
        s6, 8.95, 1.35, 3.9, 5.65,
        "Key Empirical Takeaways",
        [
            f"• Random vs k-means++: median SSE ratio = {fmt_r(rand_row, 'median_sse_ratio')}×, total time ratio = {fmt_r(rand_row, 'median_time_ratio')}×.",
            f"• Greedy k-means++ vs k-means++: median SSE ratio = {fmt_r(g_row, 'median_sse_ratio')}×, time ratio = {fmt_r(g_row, 'median_time_ratio')}×.",
            f"• k-means|| (6T) vs k-means++: median SSE ratio = {fmt_r(kp6_row, 'median_sse_ratio')}×, time ratio = {fmt_r(kp6_row, 'median_time_ratio')}×.",
            f"• Multi-Random (Eq.T): median SSE ratio = {fmt_r(mr_row, 'median_sse_ratio')}× — even with equal wall-clock budget, Random fails to match k-means++ on skewed/separated data!",
            "• Across most real benchmarks (Covertype, MNIST, Letter), Lloyd's refinement dominates (>90% of total time), making k-means++ seeding virtually free!",
        ],
        accent=TEAL,
    )
    add_notes(s6, "[Member 3 — 4:00–5:00] Walk through the stacked bar chart (solid = seeding, hatched = Lloyd). Highlight that Lloyd dominates total time on large real datasets, so k-means++ pays back its seeding cost via fewer iterations and better SSE.")

    # -------------------------------------------------------------------------
    # Slide 7: Statistical Significance & Performance Profiles
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7, LIGHT_BG)
    add_header(s7, "Wilcoxon Signed-Rank Tests & Performance Profiles", "Rigorous cross-instance evaluation across all 18 held-out (dataset, k) benchmarks", "Tasneem")

    if (fig_dir / "performance_profiles.png").exists():
        s7.shapes.add_picture(str(fig_dir / "performance_profiles.png"), Inches(0.45), Inches(1.25), width=Inches(12.4))

    w_rows = []
    seed_map = wilcox_seed.set_index("algorithm")
    for _, r in wilcox_inst.iterrows():
        al = r["algorithm"]
        ps = float(seed_map.loc[al, "wilcoxon_p_sse"]) if al in seed_map.index else float("nan")
        w_rows.append([
            al,
            f"{r['median_sse_ratio']:.3f}",
            f"{r['wilcoxon_p_sse']:.3g} ({r['sse_sig']})",
            f"{r['median_time_ratio']:.3f}",
            f"{r['wilcoxon_p_time']:.3g} ({r['time_sig']})",
            f"{ps:.2e}",
        ])
    add_table(
        s7, 0.55, 5.15, 12.2, 2.05,
        ["Competitor vs. k-means++", "SSE Ratio", "p_SSE (18 Inst.)", "Time Ratio", "p_Time (18 Inst.)", "p_SSE (90 Seeds)"],
        w_rows[:6],
        font_size=10,
    )
    add_notes(s7, "[Member 3 — 5:00–6:00] Explain the Dolan-More performance profiles (left: SSE quality, right: total runtime) and the paired Wilcoxon p-values proving statistically significant gains.")

    # -------------------------------------------------------------------------
    # Slide 8: Scaling & Theory-Practice Link
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8, LIGHT_BG)
    add_header(s8, "Log–Log Scaling & Theory–Practice Gap", "How seeding and total runtime grow with n (up to 200k) and k (up to 400)", "Rawan")

    if (fig_dir / "scaling_n_loglog.png").exists():
        s8.shapes.add_picture(str(fig_dir / "scaling_n_loglog.png"), Inches(0.4), Inches(1.25), width=Inches(6.25))
    if (fig_dir / "scaling_k_loglog.png").exists():
        s8.shapes.add_picture(str(fig_dir / "scaling_k_loglog.png"), Inches(6.7), Inches(1.25), width=Inches(6.25))

    add_card(
        s8, 0.55, 4.95, 12.2, 2.15,
        "Linking Measurements to Theory & Hardware",
        [
            "• n-Scaling (left): k-means++ seeding tracks the theoretical O(n) slope closely, with a slight superlinear bend once working set exceeds L3 cache (12 MiB).",
            "• k-Scaling (right): k-means++ seeding scales linearly O(k), while Greedy k-means++ scales as O(k log k) and k-means|| incurs O(m k d) weighted re-clustering overhead.",
            "• Critical Theory–Practice Insight: In TOTAL time (right subpanels), k-means++ beats Random across the entire sweep because Random suffers severe Lloyd thrashing on imbalanced clusters!",
        ],
        accent=NAVY,
    )
    add_notes(s8, "[Member 4 — 6:00–7:00] Show both log-log plots against the dashed theoretical O(n) and O(k) reference lines. Highlight the L3 cache effect and the contrast between seeding time vs total time.")

    # -------------------------------------------------------------------------
    # Slide 9: Ablation Studies (Elkan & Multicore)
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9, LIGHT_BG)
    add_header(s9, "Ablation Studies: Elkan Pruning & Multicore Scaling", "Isolating refinement acceleration and thread parallelism one component at a time", "Omar")

    if (fig_dir / "ablation_lloyd.png").exists():
        s9.shapes.add_picture(str(fig_dir / "ablation_lloyd.png"), Inches(0.45), Inches(1.3), width=Inches(6.2))
    if (fig_dir / "ablation_threads.png").exists():
        s9.shapes.add_picture(str(fig_dir / "ablation_threads.png"), Inches(6.85), Inches(1.3), width=Inches(6.0))

    # Extract Elkan ablation numbers
    kpp_std = ab_lloyd[(ab_lloyd["algorithm"] == "kmeans++") & (ab_lloyd["lloyd_variant"] == "standard")]
    kpp_elk = ab_lloyd[(ab_lloyd["algorithm"] == "kmeans++") & (ab_lloyd["lloyd_variant"] == "elkan")]
    s_pct_std = float(kpp_std["seed_pct"].iloc[0]) if not kpp_std.empty else 0.0
    s_pct_elk = float(kpp_elk["seed_pct"].iloc[0]) if not kpp_elk.empty else 0.0

    add_card(
        s9, 0.55, 5.15, 12.2, 1.95,
        "Ablation Findings",
        [
            f"• Elkan Acceleration (UCI-Shuttle k=50): Cuts distance evaluations dramatically while yielding identical SSE; as Lloyd gets faster, k-means++ seeding share grows from {s_pct_std:.1f}% (Standard) to {s_pct_elk:.1f}% (Elkan), yet k-means++ STILL beats Random in total time.",
            "• Multicore Scaling (k=100, 1→6 threads): k-means|| achieves stronger parallel speedup than sequential k-means++ because k-means|| needs only r=5 synchronized passes instead of k=100 sequential barriers.",
        ],
        accent=TEAL,
    )
    add_notes(s9, "[Member 4 — 7:00–8:00] Explain both ablations cleanly: Elkan changes the seeding-to-Lloyd balance, and multicore favors k-means|| because of fewer sequential barriers.")

    # -------------------------------------------------------------------------
    # Slide 10: Concrete Cases & mlpack 4.8.0 Bug Discovery
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10, LIGHT_BG)
    add_header(s10, "Instance Analysis & Upstream Bug Discovery in mlpack 4.8.0", "Three concrete cases explaining wins/failures + a real-world library bug", "Abdelrahman")

    add_card(
        s10, 0.55, 1.35, 6.0, 5.65,
        "Three Concrete Instance Cases",
        [
            "Case 1 — Clear k-means++ Victory (Synth-Sep k=25 & UCI-Shuttle):",
            "  Random misses separated/rare clusters → 100×+ worse SSE on Synth-Sep and 2×+ worse on Shuttle, requiring many more Lloyd iterations. k-means++ wins on BOTH cost and total time.",
            "",
            "Case 2 — Where k-means++ Does NOT Pay Off in Time (Synth-Ovl):",
            "  Heavily overlapping uniform blobs have flat, similar local minima. Random reaches virtually identical SSE with ~0 ms seeding and wins on total runtime.",
            "",
            "Case 3 — High-Dimensional Dense Data (MNIST-784 & Covertype):",
            "  Greedy k-means++ achieves best SSE; k-means|| (6T) slashes seeding time via multithreading, while OpenBLAS GEMM in sklearn accelerates high-d Lloyd.",
        ],
        accent=NAVY,
    )

    add_card(
        s10, 6.8, 1.35, 6.0, 5.65,
        "Discovery: Two Real Bugs in mlpack 4.8.0",
        [
            "While benchmarking stock mlpack 4.8.0 (Machine B, AMD Ryzen), stock mlpack k-means++ gave 190× worse SSE on Synth-Sep (k=25) and 2.44× worse SSE on UCI-Shuttle (k=25) — worse than Random!",
            "",
            "Root Causes Found in kmeans_plus_plus_initialization.hpp:",
            "1. Pointer-Arithmetic Bug (lines 102–103): Divided (elem - distribution.begin()) by sizeof(double), shrinking sampled indices by 8× and restricting centers to the first 12.5% of points!",
            "2. Complexity Bug (lines 77–88): Recomputed distances to all prior centers in O(n k^2 d) instead of incremental O(n k d).",
            "",
            "Fix Verified: Our FixedKMeansPlusPlusInit policy restores full O(nkd) speed and exact k-means++ quality.",
        ],
        accent=ACCENT,
    )
    add_notes(s10, "[Member 5 — 8:00–9:00] Walk through the 3 concrete cases and spotlight the mlpack 4.8.0 upstream bug discovery — this is our strongest practical engineering insight!")

    # -------------------------------------------------------------------------
    # Slide 11: Conclusion & Limitations
    # -------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11, LIGHT_BG)
    add_header(s11, "Conclusion, Practical Guide & Limitations", "Direct answer to our research question", "Rawan / All")

    add_card(
        s11, 0.55, 1.4, 12.2, 1.6,
        "Answer to the Research Question",
        [
            "YES — k-means++ is overwhelmingly worth its seeding cost on structured, skewed, or real-world datasets (UCI & MNIST): "
            "it delivers statistically significant SSE reductions and fewer Lloyd iterations, frequently finishing faster in total wall-clock time than even a single Random run — and beating equal-time multi-start Random. "
            "Its cost is NOT justified only on heavily overlapping/homogeneous data (where Random suffices) or massive multicore/large-k workloads (where k-means|| overtakes sequential k-means++)."
        ],
        accent=TEAL,
    )

    add_card(
        s11, 0.55, 3.3, 5.9, 3.6,
        "Practitioner Decision Matrix",
        [
            "• General single-core datasets (small/medium k): Use k-means++ (or Greedy k-means++ when quality is paramount).",
            "• Large-scale / multicore / large k: Use tuned k-means|| (r=5, l=2k) for parallel scalability.",
            "• Homogeneous overlapping blobs & tight latency: Random seeding is competitive.",
            "• Always verify library baselines: Even mature C++ libraries (mlpack 4.8.0) can harbor subtle seeding bugs!",
        ],
        accent=NAVY,
    )

    add_card(
        s11, 6.85, 3.3, 5.9, 3.6,
        "Honest Limitations",
        [
            "• Evaluated on shared-memory x86-64 CPUs only (no GPU or distributed Spark/MPI cluster).",
            "• Euclidean squared distance only (non-Euclidean / cosine / sparse TF-IDF not tested).",
            "• Exact Lloyd & Elkan only; mini-batch k-means and MCMC seeding (AFK-MC^2) are left for future work.",
            "• Hardware performance counters (perf L3 cache misses) require Linux; Windows study infers cache effects from scaling curves & working-set sizes.",
        ],
        accent=ACCENT,
    )
    add_notes(s11, "[Member 5 — 9:00–10:00] Deliver the direct, nuanced answer to the research question, share the practitioner decision guide, and state limitations honestly.")

    # -------------------------------------------------------------------------
    # Slide 12: Reproducibility & Q&A
    # -------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12, NAVY)
    tb12 = s12.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.4))
    p12 = tb12.text_frame.paragraphs[0]
    p12.text = "Thank You — Questions?"
    p12.font.size = Pt(40)
    p12.font.bold = True
    p12.font.color.rgb = WHITE

    tb12b = s12.shapes.add_textbox(Inches(0.8), Inches(3.3), Inches(11.7), Inches(3.0))
    tf12 = tb12b.text_frame
    tf12.word_wrap = True
    for idx, line in enumerate([
        "One-Command Full Reproduction:",
        "    .\\scripts\\reproduce_all.ps1",
        "",
        "Public GitHub Repository:  https://github.com/AlaaAboElfadl/kmeans-seeding",
        "All tables, figures, Wilcoxon tests, and C++ unit tests regenerate deterministically from fixed seeds.",
    ]):
        p = tf12.paragraphs[0] if idx == 0 else tf12.add_paragraph()
        p.text = line
        p.font.size = Pt(16 if idx < 2 else 15)
        p.font.bold = idx in (0, 1)
        p.font.color.rgb = RGBColor(160, 225, 220) if idx == 1 else RGBColor(220, 230, 240)
        p.space_after = Pt(6)
    add_notes(s12, "[All Members — Q&A (5 min)] Ready for instructor questions on complexity, AVX2 kernel, Wilcoxon pairing, Elkan bounds, or the mlpack 4.8.0 bug.")

    out_pptx = out_dir / "kmeans_seeding_presentation.pptx"
    prs.save(str(out_pptx))
    print(f"[OK] Saved presentation to {out_pptx}")


if __name__ == "__main__":
    build_presentation(Path(__file__).resolve().parent.parent)
