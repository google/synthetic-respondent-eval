# Output File and Metric Dictionary

Files and columns produced by `synthetic-respondent-eval` v1 commands.

## 1. Ledger and Lock Outputs (`catalog`, `lock`, `status`)

- **`ledger.jsonl`** (default `<out>/../ledger.jsonl`, override with `--ledger`):
  Append-only JSONL chain with `event` (`catalog_draft`, `spec_lock`,
  `eval_run`), `timestamp_utc`, `tool_version`, spec/prediction SHA-256 hashes,
  and `prev_line_sha256`.
- **`questions_catalog.csv`** (written by `catalog` and copied to `00_locked_specs/`):
  `study_id`, `question_text`, `question_id`, `question_type`,
  `question_role`, `notes`.
- **`00_locked_specs/`** (written by `lock`):
  - `frozen_ceilings.json`: List of `{"study_id", "rq_id", "ceiling"}` records sorted by `(study_id, rq_id)`.
  - `hashes.json`: Canonical SHA-256 hashes for `catalog`, `rq_specs`, `coding_spec`, `human_codes`, `frozen_ceilings`.
  - `lock_entry.json`: Copy of the `spec_lock` ledger entry for offline verification.
  - `rq_specs.json`: Locked copy of `rq_specs.json`.
  - `questions_catalog.csv`: Locked catalog copy (when `--catalog` is passed).
  - `stance_coding.json`: Locked coding spec copy (when `--coding_spec` is passed).
  - `frozen_human_codes.csv`: `study_id`, `rq_id`, `user_id`, `coded_variable`,
    `human_label`, `twin_label`, `human_valid`, `twin_valid`, `options_json`,
    `iteration_id`, `multi`.

## 2. Open-Ended Coding Outputs (`code`)

- **`coded_labels.csv`**:
  `study_id`, `rq_id`, `user_id`, `coded_variable`, `human_label`,
  `twin_label`, `human_valid`, `twin_valid`, `options_json`, `iteration_id`,
  `multi`, `human_evidence`, `twin_evidence`, `coding_error` (empty unless
  the backend failed on that text). (Plus optional
  `human_label_coder2`, `human_valid_coder2` when `--second_llm` is used.)
- **`coding_agreement.csv`**:
  `study_id`, `rq_id`, `coded_variable`, `multi`, `n_pairs`,
  `n_pairs_informative`, `raw_agreement`, `cohens_kappa`,
  `kappa_excl_both_ne`, `mean_jaccard`, `coder_kappa`, `n_backend_errors`.

## 3. Forecaster Outputs (`forecast`)

- **`prompts.jsonl`**: Prompts sent per RQ.
- **`raw_forecasts.jsonl`**: Per-sample records (`study_id`, `rq_id`,
  `sample_index`, `shares`, `error`, `prompt_sha`).
- **`forecast_rqs.csv`**:
  `study_id`, `rq_id`, `research_question`, `status`, `human_state`,
  `human_verdict`, `other_verdict`, `pass`, `checks_matched`, `n_checks`,
  `min_checks_pass`, `ceiling`, `twin_boot_pass_rate`, `stakes`,
  `stakes_weight`, `detail`, `pass_rate`, `modal_share`,
  `mean_forecast_pass`, `num_valid_samples`.
- **`forecast_checks.csv`**:
  `study_id`, `rq_id`, `check_id`, `check_type`, `human`, `other`,
  `human_stat`, `other_stat`, `match`.
- **`forecast_summary.json`**:
  `raw_parity`, `normalized_parity`, `normalized_pass_rate`, `mean_pass_rate`,
  `mean_ceiling`, `mean_forecast_parity`, `n_scored`, `n_not_scorable`,
  `n_human_conclusive`, `n_rqs`, `n_rqs_error`, `invalid_samples`,
  `total_samples`, `forecast_crowd_fidelity`, `forecast_crowd_n_items`,
  `preregistered`, `lock_id`, `hashes`.
- **`forecast_manifest.json`**:
  `tool_version`, `preregistered`, `lock_id`, `hashes`, `flags`, `counts`,
  `ledger_head_sha256`.

## 4. Scoring Outputs (`score`)

- **`scorecard.md`**: Human-readable summary. Line 1 is `Pre-registered: yes`
  or `NOT PRE-REGISTERED`.
- **`metrics.csv`**:
  `metric`, `question_type`, `bucket`, `estimate`, `ci_low`, `ci_high`,
  `bootstrap_se`, `bootstrap_bias`, `n_items`, `n_rows`, `n_personas`,
  `n_items_uninformative`, `n_boot_nonfinite` (resamples where the metric was
  undefined; above 5% the CI is left blank).
  Buckets: `headline` (`standard_target` and `concept_or_ab_stimulus`) and
  `profile_duplicate` (`profile_duplicate_target`).
  Metrics:
  - `twin_accuracy`: Mean per-row match (`1 - |va - vh|` on `[0, 1]` Likert,
    exact match on nominal, Hamming accuracy on multi-select).
  - `jaccard`: Per-row Jaccard on `multi_select`.
  - `loo_crowd_accuracy`: Leave-one-out human crowd guess accuracy.
  - `persona_lift`: `twin_accuracy - loo_crowd_accuracy` (reported in `pp` in `scorecard.md`).
  - `shuffled_persona_accuracy`: Accuracy after permuting synthetic answers across users within item.
  - `persona_lift_vs_shuffled`: `twin_accuracy - shuffled_persona_accuracy`.
  - `crowd_fidelity`: `(mean F_t - mean F_uni) / (mean F_ceil - mean F_uni)` (`0%` uniform, `100%` same-size human sample).
  - `spread_fidelity`: `(mean e_col - mean e_t) / (mean e_col - mean e_ceil)` (`0%` mode collapse, `100%` human spread).
  - `relationship_fidelity_incl_collapsed`: Likert inter-item correlation recovery retaining zero-variance synthetic pairs as `0.0`.
  - `relationship_fidelity`: Secondary variant dropping zero-variance synthetic pairs.
  - When `--zero_shot` is passed, `metrics.csv` also emits `twin_accuracy_zero_shot`,
    `twin_accuracy_lift_over_zero_shot`, `persona_lift_zero_shot`,
    `persona_lift_over_zero_shot`, `crowd_fidelity_zero_shot`,
    `crowd_fidelity_lift_over_zero_shot`, `spread_fidelity_zero_shot`, and
    `spread_fidelity_lift_over_zero_shot` in `bucket="headline"`.
- **`parity_rqs.csv`** (when `--rq_specs` is passed):
  `study_id`, `rq_id`, `research_question`, `status`, `human_state`,
  `human_verdict`, `other_verdict`, `pass`, `checks_matched`, `n_checks`,
  `min_checks_pass`, `ceiling`, `twin_boot_pass_rate`, `stakes`,
  `stakes_weight`, `detail`.
- **`parity_checks.csv`** (when `--rq_specs` is passed):
  `study_id`, `rq_id`, `check_id`, `check_type`, `human`, `other`,
  `human_stat`, `other_stat`, `match`.
- **`coding_agreement.csv`** (when `--coded_labels` is passed):
  Same columns as `code`.
- **`run_manifest.json`**: `tool_version`, `preregistered`, `hashes`, `flags`,
  `counts`, `ledger_head_sha256`.
