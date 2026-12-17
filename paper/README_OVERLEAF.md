# Compiling the LIPIcs Paper on Overleaf (2 Minutes)

This folder contains the complete LIPIcs-formatted manuscript (`main.tex`) and verified bibliography (`references.bib`).

## How to Generate the Final PDF on Overleaf
1. Open [Overleaf](https://www.overleaf.com/) and click **New Project → Search Templates → "LIPIcs"** (select the official *LIPIcs — Leibniz International Proceedings in Informatics* template, `lipics-v2021`).
2. Delete the sample `lipics-v2021-sample-article.tex` (keep `lipics-v2021.cls`, `lipics-logo-bw.pdf`, `cc-by.pdf`, and `plainurl.bst`).
3. Upload:
   - `paper/main.tex` and `paper/references.bib` to the Overleaf root folder.
   - All `.tex` tables from `results/tables/` (`tuning_table.tex`, `wilcoxon_table.tex`, `main_table_compact.tex`, `main_table.tex`, `ablation_lloyd_table.tex`) into a folder named `tables/` (or update the `\input{../results/tables/...}` paths — note: `main.tex` uses `\graphicspath{{../results/figures/}{figures/}}` and `\def\tabdir{../results/tables}` so for Overleaf simply upload `figures/` and `tables/` to root and set `\def\tabdir{tables}` at the top of `main.tex`!).
   - All `.pdf` figures from `results/figures/` (`time_breakdown.pdf`, `performance_profiles.pdf`, `scaling_n_loglog.pdf`, `scaling_k_loglog.pdf`, `ablation_threads.pdf`, `ablation_lloyd.pdf`) into a folder named `figures/`.
4. Replace the 4 placeholder teammate names (`Team Member 2..5`) in `\author{...}` and `Author Contributions`.
5. Click **Recompile** (compiler: `pdfLaTeX`) and download the final PDF!
