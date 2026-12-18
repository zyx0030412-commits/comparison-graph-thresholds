# PRISM with reward-model features

Table 14 and I.1, paragraph "Reward-model features".

The study repeats the PRISM personal-head study of `prism/` and `prism_fisher/` with the features of two reward models, `Skywork/Skywork-Reward-V2-Qwen3-1.7B` (tag `rmq`) and `Skywork/Skywork-Reward-V2-Llama-3.1-8B` (tag `rml`). Only the feature matrix changes. Users, splits, widths, projections, targets, ridges, forecasts and peak rules are those of `prism/` and `prism_fisher/`.

Each response is represented by the final hidden state at the token that the reward model's score head reads, for the chat history (last 256 tokens) followed by the response (first 128 tokens) in the reward model's own chat template. The completion log-probabilities used by the Fisher reference are taken unchanged from the Qwen2.5-0.5B features.

## Calculation scripts

The archived results below can be read directly. Full fits require the original PRISM inputs, model snapshots and study modules on `PYTHONPATH`, including `pilot_fit` and `preseal`. These modules are external to this package.

- [download_models.py](code/download_models.py) downloads the two reward models into `models/` and checks their hashes.
- [embed_rm.py](code/embed_rm.py) extracts the features and checks on 200 responses that the score head applied to them reproduces the reward.
- [check_reproduction.py](code/check_reproduction.py) reruns the original pipeline on the Qwen2.5-0.5B features for the development users and compares it with the published calibration.
- [record_inputs.py](code/record_inputs.py), [summarize_results.py](code/summarize_results.py) and [learning.py](code/learning.py) run the forecasts, outcomes and learning comparisons of `prism/` and `prism_fisher/` for the new tags.
- [diagnostics.py](code/diagnostics.py) scores the reward models' own outputs on the held-out choices.

## Results

- `learning_summary_<tag>.csv`, `learning_paired_<tag>.csv`, `learning_users_<tag>.csv.gz`: constant, population, global-ridge, cross-validated and zero-ridge heads, with paired bootstrap intervals over users.
- `peak_summary_<tag>.csv`, `outcomes_<tag>.json`, `predictions_<tag>.json`, `calibration_<tag>.json`: observed peaks and forecasts.
- `zeroshot_rm_diagnostic.json`: the reward models' own scores on the held-out choices.
- `reproduction_05.json`, `verification.json`, `features_<tag>.json`: reproduction and integrity checks.
