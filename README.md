# Interpolation and Separability Thresholds of Bradley–Terry Regression on Comparison Graphs

Code, numerical checks and results for the paper

> **Interpolation and Separability Thresholds of Bradley–Terry Regression on Comparison Graphs**
> Yuxin Zhang
> arXiv: [2612.03258](https://arxiv.org/abs/2612.03258)

## Summary

Linear Bradley–Terry heads on fixed features are fitted to pairwise comparisons in ranking and in reward modeling. For linear models, classical theory gives two thresholds, both stated in terms of the number of samples: the test error of the unregularized fit peaks when the number of parameters reaches the number of samples, and the logistic maximum-likelihood estimate ceases to exist beyond a critical ratio of parameters to samples. For comparison data the number of samples is unclear.

We represent a comparison dataset as a graph, with the items as nodes and the comparisons as edges. A comparison reveals only the difference of two scores, and differences add along paths, so the number of independent differences is the rank of the graph, `q = n - c` (items minus connected components).

- **Soft labels.** The rank is the sample size: for Gaussian features, the expected test loss of the unregularized head diverges exactly when its width equals the graph rank, unless the preferences cancel around cycles.
- **Hard labels.** No count plays this role: the threshold depends on how the votes are oriented, and graphs with equal counts and rank can have different thresholds. Its exact distribution is given by the intrinsic volumes of the order cone of the votes, and for repeated motifs there is a phase transition that extends the threshold of Candès and Sur to shared items.
- **Experiments.** On frozen Qwen2.5 features, the graph rank located the loss peak in all 72 test instances; for personal heads on PRISM, its median error was zero. On MT-Bench, changing only the votes on fixed pairs moved the separability width in the direction that the order cone predicts.

## Repository layout

This version matches arXiv v2. The code and results for arXiv v1 are kept under the tag [`arxiv-v1`](https://github.com/zyx0030412-commits/comparison-graph-thresholds/tree/arxiv-v1).

Each study has a `code/` directory and a `results/` directory. The nine PDFs in `figures/` are the figures of the paper, and `theory/` contains proof notes and numerical checks of the derivations. Standard errors reported in the paper are computed in `standard_errors/`. All paths and commands below are relative to the repository root unless a command first changes directory. The table below maps every table, figure and appendix of the paper to the code that computes it and the files that hold the results.

### Paper index

| Paper location | Calculation | Results |
|---|---|---|
| Figure 1, §1. Design schematic, frozen-feature losses and triangle separability distributions | [Draw all panels](code/paper_figures/plot_fig1.py) | [Loss curves](frozen_benchmark/results/loss_curves.csv), [width distributions](vote_distributions/results/onset_cdf.csv), [figure](figures/overview.pdf) |
| Figure 2, §4.2. Order cone of an ordered triangle | [Construct the wedge, projections and face probabilities](code/paper_figures/plot_cone.py) | [Analytic diagram](figures/cone_body.pdf) |
| A. Gaussian soft-label law, Theorem 1 and Corollary 2 | [Gaussian statistic](proofs_numerical/code/soft.py), [Gaussian draws](graph_families/code/soft.py) | [Distribution checks](proofs_numerical/results/soft.json), [draws](graph_families/results/soft_draws.csv) |
| §4.3 and B.1–B.3. Finite fits on a fixed design, proof of Theorem 3, Corollaries 7–8, intrinsic volumes and the Tutte polynomial for fair votes | [Order cones](proofs_numerical/code/cones.py), [integer counts for Proposition 4](ridge_bound/code/graphs.py), [proof notes](theory/thresholds.md) | [Cone frequencies](proofs_numerical/results/cones.csv), [orientation polynomials](ridge_bound/results/graphs.json) |
| C. Teacher-aligned and omitted coordinates, Proposition 10 through Corollary 14 | [Conditional law](teacher_geometry/code/check_soft.py), [omitted coordinate](teacher_geometry/code/check_partial.py) | [Teacher law](teacher_geometry/results/soft.json), [larger simulation](teacher_geometry/results/replication.json), [omitted coordinate](teacher_geometry/results/partial.json) |
| §4.4 and D.1. Repeated motifs, Theorem 5, Corollaries 6 and 15 | [Random-half ranks and simple graphs](motif_halfrank/halfrank.py) ([output](motif_halfrank/halfrank_output.txt)), [Matched motifs](teacher_geometry/code/check_hard.py), [shared-shift calculation](motif_teacher/code/d_predict.py) | [Matched-design checks](teacher_geometry/results/hard.json), [critical ratios](motif_teacher/results/d_predictions.csv) |
| Figure 3, §4.5 and D.2. Median width divided by rank at three copy counts, with median intervals | [Plot simulated and theoretical widths](motif_teacher/code/figure.py) | [Scores and median intervals](motif_teacher/results/d_scores.csv), [realized-orientation forecast](motif_teacher/results/d_realized_marginal.csv), [figure](figures/teacher_signal.pdf) |
| Table 1, D.2. Mean teacher-forecast error over twelve positive-strength configurations at each copy count | [Table replay](code/replay/tables.py), [motif forecasts](motif_teacher/code/d_predict.py) | [18,000 measured widths](motif_teacher/results/d_designs.csv.gz), [errors by copy count](motif_teacher/results/d_positive_by_n.csv) |
| Table 2, D.2. Median widths and four forecast errors for every motif and teacher strength | [Design aggregation](motif_teacher/code/d_summary.py), [table replay](code/replay/tables.py) | [Designs](motif_teacher/results/d_designs.csv.gz), [configuration scores](motif_teacher/results/d_scores.csv) |
| E.1–E.3. Vanishing ridge, weak-ridge peak height, sufficient ridge | [Fixed-design path](proofs_numerical/code/ridge.py), [ridge simulation](ridge_bound/code/simulate.py), [Proposition 18 on features](benchmark_inference/code/bench.py) | [Path checks](proofs_numerical/results/ridge.json), [slopes](ridge_bound/results/slopes.csv), [instance bounds](benchmark_inference/results/e_instances.csv) |
| Figure 4, E.2. Proposition 17 at ranks 24 and 96 | [Paired slopes and plot](ridge_bound/code/summarize.py) | [Rank 24](ridge_bound/results/designs_q24.csv.gz), [rank 96](ridge_bound/results/designs_q96.csv.gz), [figure](figures/ridge_scaling.pdf) |
| F.1–F.2. Frozen benchmark protocol, Proposition 19, rank-free peak rule and hierarchical resampling | [Frozen designs](frozen_benchmark/code/design.py), [peak rule](rank_free_peaks/code/benchmark.py), [forecast maxima](fisher_position/code/locations.py), [resampling](benchmark_inference/code/bootstrap.py) | [Rank-free peaks](rank_free_peaks/results/peak_instances.csv), [forecast maxima](fisher_position/results/peak_summary.csv), [resampled locations](benchmark_inference/results/a_distributions.csv) |
| Table 3, §3.3 and F.1. Peak-location error, qualifying peaks and slope signs on 72 frozen-feature instances | [Forecast transfer and first Fisher maximum](benchmark_inference/code/bench.py), [table replay](code/replay/tables.py) | [Instance records](benchmark_inference/results/b_instances.csv), [summary](benchmark_inference/results/b_forecast_summary.csv) |
| Figure 5, F.3. Graph-optimum cancellation, retained teacher direction and tail exponents | [Experiments](mechanism/code/experiment.py), [three-panel plot](mechanism/code/figure.py) | [Mixtures](mechanism/results/A.json), [teacher direction](mechanism/results/B.json), [tails](mechanism/results/C.json), [figure](figures/mechanism.pdf) |
| Table 4, F.4. Peak heights on PCA, raw and matched random coordinates | [Peak estimates](coordinate_prefixes/code/summary.py), [table replay](code/replay/tables.py) | [Peak heights](coordinate_prefixes/results/peaks.csv) |
| Figure 6, F.4. Loss curves on principal-component prefixes | [PCA plot](code/paper_figures/pca_prefix.py) | [Curves](coordinate_prefixes/results/curves.csv), [figure](figures/pca_prefix.pdf) |
| Figure 7, F.5. Zero, global and per-width ridge on new prompts | [Ridge fits](tuned_ridge/code/e1.py), [plot](code/paper_figures/tuned_ridge.py) | [Curves](tuned_ridge/results/e1_curves.csv), [figure](figures/tuned_ridge.pdf) |
| F.5. The graph under a tuned ridge | [Fit heads](tuned_ridge_graph/code/experiment.py), [compare designs](tuned_ridge_graph/code/summary.py), [verify intervals](tuned_ridge_graph/code/verify.py) | [Selected ridges](tuned_ridge_graph/results/selection_lock.json), [best-width differences](tuned_ridge_graph/results/comparisons.csv), [fixed-width differences](tuned_ridge_graph/results/fixed_width.csv), [verification](tuned_ridge_graph/results/verification.json) |
| Figure 8, F.5. Tuned-loss difference against teacher dimension | [Teacher scales and fits](tuned_ridge_graph/teacher_sweep/scale_lock.py), [shared code](tuned_ridge_graph/teacher_sweep/common.py), [plot](code/paper_figures/plot_teacher_sweep.py) | [Differences, intervals and best attainable losses](tuned_ridge_graph/teacher_sweep/k_sweep.csv), [figure](figures/teacher_sweep.pdf) |
| Table 5, F.5. Ridge of Proposition 18, losses and paired block intervals | [Calculate bounds](benchmark_inference/code/bench.py), [recompute intervals](benchmark_inference/code/summarize.py) | [Instance records](benchmark_inference/results/e_instances.csv), [intervals](benchmark_inference/results/e_summary.csv) |
| F.5–F.7. Cross-validation, oracle gains, Gaussian quantiles and single votes | [Ridge selection](ridge_validation/code/selection.py), [benchmark summaries](benchmark_inference/code/summarize.py), [Gaussian simulation](gaussian_quantiles/code/gaussian.py) | [Selected ridge](ridge_validation/results/selected_lambda.csv.gz), [gains](benchmark_inference/results/f_main_summary.csv), [Gaussian quantiles](gaussian_quantiles/results/gaussian.json), [96 single-vote runs](benchmark_inference/results/c_undefined_96.csv) |
| Table 6, §4.5 and G. Twelve triangles at three cycle probabilities | [Exact forecast](vote_distributions/code/model.py), [LP measurement](vote_distributions/code/observe.py), [table replay](code/replay/tables.py) | [769 designs per condition](vote_distributions/results/heldout.csv), [96 risk curves per condition](vote_distributions/results/risk_runs.csv) |
| Figure 9, G. Width distributions and positive-ridge risk | [Plot the distributions and risks](code/paper_figures/plot_vote_law.py) | [CDFs](vote_distributions/results/onset_cdf.csv), [risk curves](vote_distributions/results/risk_curves.csv), [figure](figures/hard_onset.pdf) |
| G. Clique and star families | [Graph forecasts](graph_families/code/predict.py), [fits](graph_families/code/fresh.py), [exact counts](proofs_numerical/code/holdout_counts.py) | [Curves](graph_families/results/fresh_curves.csv), [exact distributions](proofs_numerical/results/holdout_counts.json) |
| H.1. MT-Bench questions, projections and vote sets | [Prepare judgments](mtbench/code/prepare.py), [extract features](mtbench/code/embed_mt.py), [construct blocks](mtbench/code/mt.py), [save forecasts](mtbench/code/prereg.py), [measure widths and peaks](mtbench/code/measure.py) | [Block forecasts](mtbench/results/prereg.json), [calibration](mtbench/results/calibration.json), [five-question test blocks](mtbench/results/measure_B5_test.json), [ten-question test blocks](mtbench/results/measure_B10_test.json) |
| Table 7, H.2. Errors in $T$ and loss-peak forecasts pooled over vote sets | [Score forecasts and resample blocks](mtbench/code/analyze.py) | [Median errors and intervals](mtbench/results/metrics_forecast.csv), [full metrics](mtbench/results/metrics.json) |
| Table 8, H.2. Errors in $T$ by vote set | [Score each vote set](mtbench/code/analyze.py) | [Error columns `err_H` through `err_Rall`](mtbench/results/metrics_forecast.csv) |
| Table 9, H.3. Paired shifts in $T$ on fixed pairs | [Compare vote sets](mtbench/code/analyze.py) | [Shifts and intervals](mtbench/results/metrics_shift.csv), [block differences](mtbench/results/shift_blocks.csv) |
| H.4. Distribution of $T$ on 64 new projections, Brier scores and width selection | [Forecast probabilities](mtbench/code/p0_prereg.py), [measure $T$](mtbench/code/p0_measure.py), [score probabilities](mtbench/code/p0_analyze.py) | [Forecasts](mtbench/results/p0_prereg.json), [measurements](mtbench/results/p0_measure.json), [scores](mtbench/results/p0_metrics.csv), [full metrics](mtbench/results/p0_metrics.json) |
| H.5. Soft labels at fixed width, random and grouped orders | [Construct orders](mtbench/code/prereg_amend.py), [add pairs](mtbench/code/sweep.py), [score peaks](mtbench/code/analyze.py) | [Order definitions](mtbench/results/prereg_amendment.json), [curves](mtbench/results/sweep_soft.json), [errors](mtbench/results/metrics_sweep_soft.csv), [per-order results](mtbench/results/sweep_soft_orders.csv) |
| H.5. Hard labels at fixed width, first prefix with a finite estimate | [Scan prefixes](mtbench/code/scan.py), [add votes](mtbench/code/sweep_fix.py), [simulate covariance forecasts](mtbench/code/sweep_cov_fix.py), [score forecasts](mtbench/code/analyze_fix.py) | [Measured prefixes](mtbench/results/sweep_single_fixed.json), [errors](mtbench/results/metrics_sweep_single_fixed.csv), [covariance forecasts](mtbench/results/sweep_cov_fixed.json) |
| Table 10, I.1. Users with rank within a factor of two of the head width | [Table replay](code/replay/human_tables.py), [graph readers](graph_census/code/sources.py), [capacity counts](graph_census/code/summarize.py) | [PRISM users](graph_census/results/participants_prism.csv), [MultiPref users](graph_census/results/participants_multi.csv), [counts](graph_census/results/personal_capacity.csv) |
| Table 11, §5 and I.1. PRISM pure and residual heads, raw and rescaled forecasts | [User-level scoring](prism_fisher/code/summary.py), [table replay](code/replay/human_tables.py) | [Errors](prism_fisher/results/peak_errors.csv.gz), [scale factors](prism_fisher/results/scales.csv) |
| Table 12, I.1. Forecasts of measured PRISM widths and risk peaks at three ridges | [Table replay](code/replay/human_tables.py), [measure recession](measured_widths/code/separation.py), [score widths and peaks](measured_widths/code/analyze.py) | [Measurements](measured_widths/results/measurements.csv), [metrics](measured_widths/results/metrics.csv), [ridge comparison](measured_widths/results/sensitivity.csv) |
| Table 13, I.1. Learning and forecasts with reward-model features | [Feature extraction](prism_rm/code/embed_rm.py), [learning and forecasts](prism_rm/code/learning.py) | [Learning summaries](prism_rm/results/learning_summary_rmq.csv), [paired gains](prism_rm/results/learning_paired_rml.csv), [peak forecasts](prism_rm/results/peak_summary_rmq.csv), [reward scores](prism_rm/results/zeroshot_rm_diagnostic.json) |
| I.1. Learning gains and randomized-choice controls | [Personal learning](prism_fisher/code/learning.py), [choice randomization](tuned_ridge/code/e3.py) | [Paired gains](prism_fisher/results/learning_paired.csv), [randomization results](tuned_ridge/results/e3_summary.json) |
| Standard errors reported as ± in Appendices E–I and §3.4 | [Package results](standard_errors/code/se_supplement.py), [teacher sweep](standard_errors/code/se_teacher_sweep.py), [MT-Bench](standard_errors/code/se_mtbench.py); each reuses the resamples of the original analysis and reports the standard deviation of the resampled statistic | [Package results](standard_errors/results/supplement_se.csv), [teacher sweep, best width](standard_errors/results/teacher_sweep_best_width_se.csv), [fixed width](standard_errors/results/teacher_sweep_fixed_width_se.csv), [MT-Bench forecasts](standard_errors/results/mtbench_forecast_se.csv), [shifts](standard_errors/results/mtbench_shift_se.csv), [Community Alignment](standard_errors/results/community_alignment_se.csv) |
| J. Further related work | Literature discussion | — |

### Environment and reproduction

| Recorded environment | Versions |
|---|---|
| Frozen features and rating-to-human experiments | Python 3.12.3, PyTorch 2.11.0+cu128, NumPy 2.5.5, SciPy 1.18.1, Transformers 4.57.6, PyArrow 26.0.1 |
| CPU theory checks | Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Matplotlib 3.10.0 |

The offline table and figure commands use Python, NumPy, SciPy, pandas and Matplotlib. NetworkX is used for the graph-polynomial enumeration. Full motif simulations also use threadpoolctl. The inputs for the following commands are included.

```sh
python code/replay/tables.py
python code/replay/human_tables.py
python code/replay/study_numbers.py
python motif_teacher/code/d_summary.py
python benchmark_inference/code/summarize.py
python prism_fisher/code/summary.py
python measured_widths/code/analyze.py
python proofs_numerical/code/verify.py
python graph_families/code/summarize.py
python code/paper_figures/draw.py redrawn_figures
```

The CPU replay covers Tables 1–6 and 10–12. For Tables 7–9 and 13, the index links directly to the study summaries. The replay uses the observed median across 400 designs per teacher configuration, the 72 held-out frozen-feature instances, and per-user errors for 128 PRISM users. In Tables 3 and 11 the Fisher location is the first width within a relative tolerance of $10^{-8}$ of the maximal score. In Table 11 each rescaled forecast has its own scale estimated from the 32 development users. The [comparison record](tables/README.md) gives the paper and replay entries at publication precision.

For H.4, the [measurement record](mtbench/results/p0_measure.json) retains the SHA-256 digest of the original forecast file in `original_forecast_sha256`. The second digest verifies the distributed copy with revised wording. The forecast values are unchanged.

For a new simulation of the repeated motifs, run `bash motif_teacher/code/run.sh 1` in a working copy. The argument is the number of CPU workers. This calculates orientation probabilities, simulates 18,000 designs, checks the LP brackets, and writes new scores and a figure. The packaged design records support the shorter replay above.

Feature-extraction programs use the recorded model environment and locally available model snapshots. Full fits require external inputs, including the frozen-benchmark rollout and projection cache, PRISM feature matrices and MT-Bench judgments. Set `MODEL_DIR` to the model directory for MT-Bench feature extraction. The tuned-ridge graph experiment requires its original protocol file in `tuned_ridge_graph/` and external benchmark inputs under `ROOT`. See the [reward-model study](prism_rm/README.md) for its additional dependencies. All table and figure replays use the included files. Run full fit programs from their study directories in a working copy, keeping the distributed estimates available for comparison.

### Public data and models

- UltraFeedback provides the prompts and native multi-dimensional response ratings. Revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`. [Dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)
- MultiPref contributes individual comparison graphs to the user counts in Table 10. Revision `12910233a0238a997ebe425656e9dfed7b0ff031`. [Dataset](https://huggingface.co/datasets/allenai/multipref)
- PRISM Alignment provides participant conversations, ratings and choices. Revision `18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6`. [Dataset](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment)
- Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct provide the frozen features. Revisions `7ae557604adf67be50417f59c2c2f167def9a775` and `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. [0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [1.5B model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## Installation

```sh
pip install -r requirements.txt
```

The table and figure replays need only the packages in `requirements.txt`. Feature extraction additionally needs PyTorch, Transformers and PyArrow, with the versions listed under *Environment and reproduction*.

## Citation

```bibtex
@article{zhang2026thresholds,
  title   = {Interpolation and Separability Thresholds of {Bradley--Terry} Regression on Comparison Graphs},
  author  = {Zhang, Yuxin},
  journal = {arXiv preprint arXiv:2612.03258},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.03258}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). Contact: zyx0030412@gmail.com
