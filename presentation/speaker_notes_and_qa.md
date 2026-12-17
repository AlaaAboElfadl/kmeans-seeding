# Team Eigens — 10-Minute Presentation Plan & Q&A Prep Guide

Total time: **10 minutes** (~1 min 40 sec per member across 6 members) + **5 minutes Q&A**.

## Member-by-Member Timing Breakdown

- **Abdelrahman Sherif Ali** — Slides 1–2 (Motivation & Research Question, 0:00–1:15) + Slide 10 (Case Studies & `mlpack 4.8.0` Upstream Bug Discovery, 8:15–9:15)
- **Alaa Elsayed Gabr** — Slide 3 (Evaluated Algorithms & Theoretical Complexity Table, 1:15–2:45)
- **Omar Abdelaziz Salem** — Slide 4 (C++17 AVX2+FMA Engineering & 7 Automated Correctness Tests, 2:45–3:50) + Slide 9 (Ablations: Elkan Acceleration & Multicore Scaling, 7:15–8:15)
- **Alaa Basem AboElFadl** — Slide 5 (Benchmark Datasets & Strict Train/Held-Out Tuning Split, 3:50–5:00)
- **Tasneem El-Metwaly El-Emam** — Slides 6–7 (Main Results: Seeding vs. Lloyd Breakdown, Paired Wilcoxon Tests & Dolan–Moré Profiles, 5:00–6:30)
- **Rawan Abdelaleem Abdelhamid** — Slide 8 (Log–Log Scaling vs. Theory & Cache Effects, 6:30–7:15) + Slides 11–12 (Conclusion, Practitioner Decision Guide & Limitations, 9:15–10:00)

---

## Top 10 Expected Instructor Q&A Questions (and Crisp Answers)

1. **Q: Why did you implement an equal-time multi-start Random baseline?**
   - **A:** Because comparing one Random run against one `k-means++` run only tests single-run quality; a practitioner could argue "Random is so fast I can just run it multiple times in the same time budget." Our `multi_random_eq_time` tests that exact hypothesis fairly—and shows that on skewed/separated datasets (like `Synth-Sep` and `UCI-Shuttle`), even multiple random restarts within `k-means++`'s time budget still yield worse SSE.

2. **Q: Why did you not time Python code?**
   - **A:** All custom seeding and Lloyd algorithms are compiled C++17 (`g++ -O3 -march=native -DNDEBUG`) with explicit AVX2+FMA vectorization. Even our external `scikit-learn` baseline runs compiled Cython/C++ + OpenBLAS restricted to 1 thread via `threadpoolctl`, and I/O is excluded by loading pre-serialized `.bin` arrays before timers start.

3. **Q: How do you know your `k-means++` actually samples proportionally to $D(x)^2$?**
   - **A:** We wrote a dedicated statistical unit test (`test_kmeans_pp_d2_distribution`) on 3 points `{0, 1, 3}` over 30,000 seeds: given first center `0`, exact theory predicts $P(x_2 = 3 \mid x_0 = 0) = 9/(1+9) = 0.9000$. Our implementation measured `0.9038` (well within standard error).

4. **Q: Why did `k-means||` lose to `k-means++` on single-core small datasets?**
   - **A:** `k-means||` oversamples $m \approx r\ell = 5 \times 2k = 10k$ candidates across 5 rounds, performing ~$10\times$ more seeding distance evaluations than `k-means++`'s $k-1$ passes, plus a weighted `k-means++` reduction step ($O(mkd)$). Its strength is reducing $k$ sequential synchronization barriers to just $r=5$ rounds, which pays off under multithreading and very large $k$.

5. **Q: How did you verify Elkan's algorithm gives the exact same clustering as Standard Lloyd's?**
   - **A:** Both `test_standard_vs_elkan_equivalence` and `verify_vs_sklearn.py` check identical initial centers with exact convergence: Elkan matches Standard Lloyd to `<1e-12` relative SSE while cutting distance evaluations by >80% (e.g., 450,000 → 71,398 on the unit test).

6. **Q: Why did Elkan acceleration matter for a *seeding* study?**
   - **A:** Because faster Lloyd's refinement shrinks the Lloyd portion of total runtime, increasing seeding's relative percentage of wall-clock time. Our ablation tests whether `k-means++` still wins in total time when paired with Elkan—and confirms it still beats Random on structured datasets.

7. **Q: Explain the two bugs you found in `mlpack 4.8.0`.**
   - **A:** In `mlpack/methods/kmeans/kmeans_plus_plus_initialization.hpp`: (1) lines 102–103 computed `(elem - distribution.begin()) / sizeof(double)`. In C++, subtracting two `double*` pointers ALREADY returns an element index, so dividing by `8` forced all sampled centers into the first $12.5\%$ of the dataset! (2) lines 77–88 recomputed distances from every point to all previously chosen centers in $O(nk^2d)$ instead of maintaining a running minimum in $O(nkd)$. Our `FixedKMeansPlusPlusInit` fixes both.

8. **Q: Why report Median + IQR and Wilcoxon instead of Mean + t-test?**
   - **A:** Clustering SSE and iteration counts under random seeding are heavily right-skewed (occasional catastrophic local minima produce huge outliers). Median + IQR are robust to outliers, and the Wilcoxon signed-rank test is non-parametric (requires no normality assumption).

9. **Q: Why did you split datasets into Tuning vs. Held-out?**
   - **A:** Tuning `k-means||`'s $(r, \ell)$ on the same datasets we report results on would cause data leakage and overstate `k-means||`'s performance. We tuned solely on `Synth-Imb` and `UCI-PenDigits`, froze `(r=5, l=2.0k)`, and evaluated blindly on the 6 held-out benchmarks.

10. **Q: What is the honest limitation of your study?**
    - **A:** We evaluated shared-memory x86-64 CPUs only (no GPUs or distributed Spark/MPI clusters where `k-means||` shines even more), dense Euclidean distance only, and exact Lloyd/Elkan rather than mini-batch k-means or MCMC seeders like `AFK-MC^2`.
