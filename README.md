# Interpolation and Separability Thresholds of Bradley–Terry Regression on Comparison Graphs

Code, numerical checks and results for the paper

> **Interpolation and Separability Thresholds of Bradley–Terry Regression on Comparison Graphs**
> Yuxin Zhang
> arXiv: [2612.03258](https://arxiv.org/abs/2612.03258)

## Summary

Linear Bradley–Terry heads on fixed features are fitted to pairwise comparisons in ranking and in reward modeling. For linear models, classical theory gives two thresholds, both stated in terms of the number of samples: the test error of the unregularized fit peaks when the number of parameters reaches the number of samples, and the logistic maximum-likelihood estimate ceases to exist beyond a critical ratio of parameters to samples. For comparison data the number of samples is unclear, because the same item appears in several comparisons.

We represent a comparison dataset as a graph, with the items as nodes and the comparisons as edges. A comparison reveals only the difference of two scores, and differences add along paths, so what counts is the number of independent differences, which is the rank of the graph, `q = n - c` (items minus connected components).

- **Soft labels.** For Gaussian and randomly projected features, the expected test loss of the unregularized head diverges exactly when its width equals the graph rank, and at no other width.
- **Single votes.** The width at which the estimate ceases to exist also depends on how the votes are oriented. Its exact distribution is given by the intrinsic volumes of the order cone of the votes, and for repeated motifs there is a phase transition that extends the threshold of Candès and Sur to shared items.
- **Experiments.** On frozen Qwen2.5 features, the graph rank located the loss peak in all 72 test instances. On the rating graphs of PRISM users, its median error was zero.

## Repository layout

Each study has a `code/` directory and a `results/` directory. The ten PDFs in `figures/` are the figures of the paper, and `theory/` contains proof notes and numerical checks of the derivations. All paths and commands below are relative to the repository root unless a command first changes directory. The table below maps every table, figure and appendix of the paper to the code that computes it and the files that hold the results.

### Paper index

| Paper location | Calculation | Results |
|---|---|---|
| Figure 1, §1. Frozen-feature losses and triangle separability distributions | [Draw both panels](code/paper_figures/plot_fig1.py) | [Loss curves](frozen_benchmark/results/loss_curves.csv), [width distributions](vote_distributions/results/onset_cdf.csv), [figure](figures/overview.pdf) |
| Figure 3, §4.2. Order cone of an ordered triangle | [Construct the wedge, projections and face probabilities](code/paper_figures/plot_cone.py) | [Analytic diagram](figures/cone_body.pdf) |
| Table 1, D.2. Mean teacher-forecast error over twelve positive-strength configurations at each copy count | [Table replay](code/replay/tables.py), [motif forecasts](motif_teacher/code/d_predict.py) | [18,000 measured widths](motif_teacher/results/d_designs.csv.gz), [errors by copy count](motif_teacher/results/d_positive_by_n.csv) |
| Table 3, §3.3 and F.1. Peak-location error, qualifying peaks and slope signs on 72 frozen-feature instances | [Forecast transfer and first Fisher maximum](benchmark_inference/code/bench.py), [table replay](code/replay/tables.py) | [Instance records](benchmark_inference/results/b_instances.csv), [summary](benchmark_inference/results/b_forecast_summary.csv) |
| B.1–B.3. Finite fits on a fixed design, proof of Theorem 3, intrinsic volumes and fair votes | [Order cones](proofs_numerical/code/cones.py), [integer counts for Proposition 8](ridge_bound/code/graphs.py), [proof notes](theory/thresholds.md) | [Cone frequencies](proofs_numerical/results/cones.csv), [orientation polynomials](ridge_bound/results/graphs.json) |
| D.1. Repeated motifs, Theorem 4 and Corollary 14 | [Matched motifs](teacher_geometry/code/check_hard.py), [shared-shift calculation](motif_teacher/code/d_predict.py) | [Matched-design checks](teacher_geometry/results/hard.json), [critical ratios](motif_teacher/results/d_predictions.csv) |
| Figure 4, §4.5 and D.2. Median width divided by rank at three copy counts, with median intervals | [Plot simulated and theoretical widths](motif_teacher/code/figure.py) | [Scores and median intervals](motif_teacher/results/d_scores.csv), [realized-orientation forecast](motif_teacher/results/d_realized_marginal.csv), [figure](figures/teacher_signal.pdf) |
| Table 2, D.2. Median widths and four forecast errors for every motif and teacher strength | [Design aggregation](motif_teacher/code/d_summary.py), [table replay](code/replay/tables.py) | [Designs](motif_teacher/results/d_designs.csv.gz), [configuration scores](motif_teacher/results/d_scores.csv) |
| A. Gaussian soft-label law, Theorem 1 and Corollary 2 | [Gaussian statistic](proofs_numerical/code/soft.py), [Gaussian draws](graph_families/code/soft.py) | [Distribution checks](proofs_numerical/results/soft.json), [draws](graph_families/results/soft_draws.csv) |
| C. Teacher-aligned and omitted coordinates, Proposition 9 through Corollary 13 | [Conditional law](teacher_geometry/code/check_soft.py), [omitted coordinate](teacher_geometry/code/check_partial.py) | [Teacher law](teacher_geometry/results/soft.json), [larger simulation](teacher_geometry/results/replication.json), [omitted coordinate](teacher_geometry/results/partial.json) |
| E.1–E.3. Vanishing ridge, weak-ridge peak height, sufficient ridge | [Fixed-design path](proofs_numerical/code/ridge.py), [ridge simulation](ridge_bound/code/simulate.py), [Proposition 17 on features](benchmark_inference/code/bench.py) | [Path checks](proofs_numerical/results/ridge.json), [slopes](ridge_bound/results/slopes.csv), [instance bounds](benchmark_inference/results/e_instances.csv) |
| Figure 5, E.2. Proposition 16 at ranks 24 and 96 | [Paired slopes and plot](ridge_bound/code/summarize.py) | [Rank 24](ridge_bound/results/designs_q24.csv.gz), [rank 96](ridge_bound/results/designs_q96.csv.gz), [figure](figures/ridge_scaling.pdf) |
| F.1–F.2. Frozen benchmark protocol, Proposition 18, rank-free peak rule and hierarchical resampling | [Frozen designs](frozen_benchmark/code/design.py), [peak rule](rank_free_peaks/code/benchmark.py), [forecast maxima](fisher_position/code/locations.py), [resampling](benchmark_inference/code/bootstrap.py) | [Rank-free peaks](rank_free_peaks/results/peak_instances.csv), [forecast maxima](fisher_position/results/peak_summary.csv), [resampled locations](benchmark_inference/results/a_distributions.csv) |
| Figure 2, §3.3 and F.3. Graph-optimum cancellation, retained teacher direction and tail exponents | [Experiments](mechanism/code/experiment.py), [three-panel plot](mechanism/code/figure.py) | [Mixtures](mechanism/results/A.json), [teacher direction](mechanism/results/B.json), [tails](mechanism/results/C.json), [figure](figures/mechanism.pdf) |
| Table 4, F.4. Peak heights on PCA, raw and matched random coordinates | [Peak estimates](coordinate_prefixes/code/summary.py), [table replay](code/replay/tables.py) | [Peak heights](coordinate_prefixes/results/peaks.csv) |
| Figure 6, F.4. Loss curves on principal-component prefixes | [PCA plot](code/paper_figures/pca_prefix.py) | [Curves](coordinate_prefixes/results/curves.csv), [figure](figures/pca_prefix.pdf) |
| Figure 7, F.5. Zero, global and per-width ridge on new prompts | [Ridge fits](tuned_ridge/code/e1.py), [plot](code/paper_figures/tuned_ridge.py) | [Curves](tuned_ridge/results/e1_curves.csv), [figure](figures/tuned_ridge.pdf) |
| Table 5, F.5. Ridge of Proposition 17, losses and paired block intervals | [Calculate bounds](benchmark_inference/code/bench.py), [recompute intervals](benchmark_inference/code/summarize.py) | [Instance records](benchmark_inference/results/e_instances.csv), [intervals](benchmark_inference/results/e_summary.csv) |
| F.5–F.7. Cross-validation, oracle gains, Gaussian quantiles and single votes | [Ridge selection](ridge_validation/code/selection.py), [benchmark summaries](benchmark_inference/code/summarize.py), [Gaussian simulation](gaussian_quantiles/code/gaussian.py) | [Selected ridge](ridge_validation/results/selected_lambda.csv.gz), [gains](benchmark_inference/results/f_main_summary.csv), [Gaussian quantiles](gaussian_quantiles/results/gaussian.json), [96 single-vote runs](benchmark_inference/results/c_undefined_96.csv) |
| Table 6, §4.5 and G. Twelve triangles at three cycle probabilities | [Exact forecast](vote_distributions/code/model.py), [LP measurement](vote_distributions/code/observe.py), [table replay](code/replay/tables.py) | [769 designs per condition](vote_distributions/results/heldout.csv), [96 risk curves per condition](vote_distributions/results/risk_runs.csv) |
| Figure 8, G. Width distributions and positive-ridge risk | [Plot the distributions and risks](code/paper_figures/plot_vote_law.py) | [CDFs](vote_distributions/results/onset_cdf.csv), [risk curves](vote_distributions/results/risk_curves.csv), [figure](figures/hard_onset.pdf) |
| G. Clique and star families | [Graph forecasts](graph_families/code/predict.py), [fits](graph_families/code/fresh.py), [exact counts](proofs_numerical/code/holdout_counts.py) | [Curves](graph_families/results/fresh_curves.csv), [exact distributions](proofs_numerical/results/holdout_counts.json) |
| Table 7, H.1. Users with rank within a factor of two of the head width | [Graph readers](graph_census/code/sources.py), [capacity counts](graph_census/code/summarize.py) | [PRISM users](graph_census/results/participants_prism.csv), [MultiPref users](graph_census/results/participants_multi.csv), [counts](graph_census/results/personal_capacity.csv) |
| Table 8, §5 and H.1. PRISM pure and residual heads, raw and rescaled forecasts | [User-level scoring](prism_fisher/code/summary.py), [table replay](code/replay/human_tables.py) | [Errors](prism_fisher/results/peak_errors.csv.gz), [scale factors](prism_fisher/results/scales.csv) |
| Table 9, H.1. Forecasts of measured PRISM widths and risk peaks at three ridges | [Measure recession](measured_widths/code/separation.py), [score widths and peaks](measured_widths/code/analyze.py) | [Measurements](measured_widths/results/measurements.csv), [metrics](measured_widths/results/metrics.csv), [ridge comparison](measured_widths/results/sensitivity.csv) |
| H.1. Learning gains and randomized-choice controls | [Personal learning](prism_fisher/code/learning.py), [choice randomization](tuned_ridge/code/e3.py) | [Paired gains](prism_fisher/results/learning_paired.csv), [randomization results](tuned_ridge/results/e3_summary.json) |
| Table 10, H.2. Peak forecasts for five MultiPref designs | [Five-design fits](multipref_designs/code/study.py), [table replay](code/replay/human_tables.py) | [Predicted widths](multipref_designs/results/predictions_extension.csv), [observed peaks](multipref_designs/results/peaks.csv) |
| Table 11, H.2. Forecast errors on ranks 20 and 24 at both model sizes | [Two-design scores](multipref/code/summarize.py), [table replay](code/replay/human_tables.py) | [Observed curves](multipref/results/curves.csv), [forecast errors](multipref/results/criteria.csv) |
| Figure 9, H.2. Peak versus graph rank | [Five-design plot](multipref_designs/code/redraw.py) | [Peaks and slopes](multipref_designs/results/summary.json), [figure](figures/peak_rank.pdf) |
| Figure 10, H.2. MultiPref loss curves on ranks 20 and 24 | [Transfer plot](code/paper_figures/plot_transfer.py) | [Loss curves](multipref/results/curves.csv), [figure](figures/human_transfer.pdf) |
| H.2. Clipped targets, measured single-vote widths and feature covariance | [Target clipping](tuned_ridge/code/e2.py), [measured widths](measured_widths/code/run.py), [covariance forecast](feature_covariance/code/anisotropy.py) | [Clipped peaks](tuned_ridge/results/e2_peaks.json), [measured widths by design](measured_widths/results/unit_summary.csv), [covariance results](feature_covariance/results/results.json) |
| I. Related work | Literature discussion | — |

## Environment and reproduction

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

The table replay uses the observed median across 400 designs per teacher configuration, the 72 held-out frozen-feature instances, per-user errors for 128 PRISM users, and the model-specific MultiPref forecasts and curves. In Tables 3, 8, 10 and 11 the Fisher location is the first width within a relative tolerance of $10^{-8}$ of the maximal score. In Table 8 each rescaled forecast has its own scale estimated from the 32 development users. The [comparison record](tables/README.md) gives the paper and replay entries at publication precision.

The two MultiPref designs with ranks 20 and 24 can also be refitted from the included feature matrices and vote records. Run these commands from the indicated directory.

```sh
cd multipref_designs
python code/refit_ledgers.py --model 05
python code/refit_ledgers.py --model 15
```

For a new simulation of the repeated motifs, run `bash motif_teacher/code/run.sh 1` in a working copy. The argument is the number of CPU workers. This calculates orientation probabilities, simulates 18,000 designs, checks the LP brackets, and writes new scores and a figure. The packaged design records support the shorter replay above.

Feature-extraction programs use the recorded model environment and locally available model snapshots. The complete frozen-benchmark rollout and projection cache, PRISM feature matrices, and the original MultiPref development and evaluation label files are external inputs to those fits. The two-design ledger refit and all table and figure replays use the included files. Run full fit programs from their study directories in a working copy, keeping the distributed estimates available for comparison.

## Public data and models

- UltraFeedback provides the prompts and native multi-dimensional response ratings. Revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`. [Dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)
- MultiPref provides the observed individual preference votes. Revision `12910233a0238a997ebe425656e9dfed7b0ff031`. [Dataset](https://huggingface.co/datasets/allenai/multipref)
- PRISM Alignment provides participant conversations, ratings and choices. Revision `18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6`. [Dataset](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment)
- Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct provide the frozen features. Revisions `7ae557604adf67be50417f59c2c2f167def9a775` and `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. [0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [1.5B model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

The included files are derived numerical quantities (features, design records, fitted losses and per-user summaries). The only text from these datasets is one UltraFeedback record in `frozen_benchmark/results/benchmark_shard/`, kept as an input sample; no text from MultiPref or PRISM is redistributed. Please follow the licenses of the original datasets and models when using them: UltraFeedback (MIT), MultiPref (ODC-BY), PRISM (CC-BY-4.0 for human-written text, CC-BY-NC-4.0 for model responses) and Qwen2.5 (Apache-2.0).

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
