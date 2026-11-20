# Output CSV and Metric Dictionary

This reference lists the output files of ``synthetic-respondent-eval`` and describes
the columns behind the six scorecard metrics, the validity report and the paired
comparison, as produced by the evaluation binaries in the
[synthetic_respondent_eval package](../../../src/synthetic_respondent_eval/).
Files without a section are not documented here.

## Table of Contents

-   [1. Directory Layout of `--output_dir`](#1-directory-layout-of---output_dir-evaluate_predictions)
-   [2. File-by-File Column Reference](#2-file-by-file-column-reference)
    -   [A. Baseline Skill Metrics](#a-baseline_skill_metricscsv-and-baseline_skillcsv)
    -   [B. Distribution Fidelity Summary](#b-distribution_fidelitydistribution_fidelity_summarycsv)
    -   [C. RQ Summary and Evaluation](#c-rq_levelrq_level_summarycsv-and-rq_levelrq_level_rqscsv)
    -   [D. Coded Stance Agreement](#d-coded_stance_kappa_by_studycsv-and-coded_stance_kappacsv)
-   [3. Validity Extensions](#3-validity-extensions-validity_extensions_report)
    -   [A. Inter-Item Structure](#a-validity_extensionsstructurecsv)
    -   [B. Prediction-Powered Inference (PPI++)](#b-validity_extensionsppicsv)
-   [4. Paired Multi-Arm Comparison](#4-paired-multi-arm-comparison-paired_run_comparison)

--------------------------------------------------------------------------------

## 1. Directory Layout of `--output_dir` (``synthetic-respondent-eval``)

```
<output_dir>/
├── evaluation_summary.json
├── questions_catalog.csv
├── baseline_skill.csv
├── baseline_skill_metrics.csv
├── baseline_skill_metrics_by_position.csv
├── baseline_skill_profile_duplicate.csv
├── coded_stance_kappa.csv
├── coded_stance_kappa_by_study.csv
├── 00_locked_specs/
│   ├── eval_manifest.json
│   ├── questions_catalog.csv
│   └── rq_specs.json
├── prev_study_baseline/
│   ├── prev_predictions.parquet
│   ├── prev_baseline_overall.csv
│   ├── prev_baseline_by_question_type.csv
│   ├── prev_baseline_by_source.csv
│   ├── prev_baseline_by_target_study.csv
│   ├── prev_baseline_by_type_source.csv
│   └── prev_baseline_summary.json
├── distribution_fidelity/
│   ├── distribution_fidelity_summary.csv
│   ├── distribution_fidelity_per_question.csv
│   ├── distribution_fidelity_distributions.csv
│   └── profile_duplicate/
├── slices/
│   ├── slice_attributes.csv
│   ├── slice_items.csv
│   ├── slice_concept_items.csv
│   ├── ab_variant_recovery.csv
│   ├── ambiguity_flag_per_question.csv
│   ├── slice_ambiguity_buckets.csv
│   ├── ambiguity_flag_summary.csv
│   ├── slice_ambiguity_correlations.csv
│   ├── cost_time.csv
│   └── slice_cost_time.csv
└── rq_level/
    ├── rq_level_summary.csv
    ├── rq_level_rqs.csv
    ├── rq_level_checks.csv
    ├── rq_level_summary_self_check.csv
    ├── rq_level_rqs_self_check.csv
    └── rq_level_checks_self_check.csv
```

`prev_study_baseline/` is written only with `--analyses=...,prev_marginals`; its
population fallback tiers use other personas' answers from all non-target
studies regardless of date. `00_locked_specs/` is overwritten on each run into
the same directory. The `--ledger_jsonl` file is rewritten on each run and is
not tamper-evident. In the ledger, `spec_versions_evaluated_on_predictions`
counts the distinct `combined_spec_sha256` values over all ledger lines for the
same `predictions_sha256`, self-check lines included.
`locked_before_predictions: true` alone is not evidence: it is true again after
a self-check rerun on edited specs, and it stays true when only the catalog
changed. With predictions that already exist, the lock shows only that specs
were fixed before this evaluator scored them. With
`--headline_drop_roles=profile_duplicate_target` (the default) the evaluator
strips `profile_duplicate_target` items from `baseline_skill_metrics.csv`,
`distribution_fidelity/`, and `rq_level/` and writes the profile-duplicate
tables separately to `baseline_skill_profile_duplicate.csv` and
`distribution_fidelity/profile_duplicate/`.

--------------------------------------------------------------------------------

## 2. File-by-File Column Reference

### A. `baseline_skill_metrics.csv` and `baseline_skill.csv`

Aggregates individual-level prediction accuracy against the study's empirical
human crowd answer (mode; median for Likert; per-option majority for
multi-select; `population_baseline_accuracy`) and shuffled persona guessing
(`shuffled_persona_accuracy`) in tidy rows (`segment`, `question_type`,
`metric`, `estimate`, `ci_low`, `ci_high`, `n_rows`, `n_personas`) across item
subsets (`all_closed`, `likert_ordinal`, `categorical_nominal`, `multi_select`).
Filter to `segment == "all"` for headline cohort numbers.

Metric (`metric` column)       | Description
:----------------------------- | :----------
`twin_accuracy`                | Mean individual agreement between the synthetic respondent and its paired human (`1 - abs(y - y_hat)` on `[0, 1]` for ordinal, exact match for nominal, option-level accuracy for multi-select).
`population_baseline_accuracy` | Accuracy achieved by predicting the leave-one-out human crowd modal option (median for Likert) for every respondent.
`shuffled_persona_accuracy`    | Accuracy achieved when permuting synthetic predictions across respondents within the same question.
`persona_lift`                 | **Headline Metric #2**: `twin_accuracy - population_baseline_accuracy` (in percentage points when multiplied by `100`, on `segment == "all"` and `question_type == "all_closed"`). Measures idiosyncratic individual signal beyond crowd guessing.
`skill_vs_population`          | Chance-adjusted skill score over the crowd guess: `(twin_accuracy - population_baseline_accuracy) / (1.0 - population_baseline_accuracy)`.
`within_question_r`            | Pearson correlation between human and twin answers after subtracting each question's mean, pooled over all Likert rows.

### B. `distribution_fidelity/distribution_fidelity_summary.csv`

Measures how closely the synthetic panel's marginal option distributions match
the human panel's distributions, calibrated between a uniform random floor
(`0%`) and the empirical finite-sample human ceiling (`100%`). Rows are keyed by
`slice_type` (`all`, `question_type`, `study_id`), `slice_value` (`all`,
`likert_ordinal`, `categorical_nominal`, `multi_select`, `<study_id>`),
`metric`, and `aggregation` (`mean`, `median`, `sum`, `ratio_of_means`), with
value columns `estimate`, `ci_low`, `ci_high`. Headline fidelity rows have
`aggregation == "ratio_of_means"`.

Metric (`metric` column)    | Description
:-------------------------- | :----------
`tvd`                       | Total Variation Distance $\frac{1}{2}\sum_k \lvert p_k - \hat{p}_k \rvert$ between human and twin option share vectors ($F$ is `1 - tvd` for categorical, `1 - wasserstein_norm` for Likert, `1 - selection_rate_mae` for multi-select).
`wasserstein_norm`          | 1D Wasserstein distance (Earth Mover's Distance) on normalized `[0, 1]` ordinal scales.
`crowd_fidelity`            | Achievable distribution similarity using within-cohort bootstrap reference `(F - F_uniform) / (F_ref - F_uniform)`.
`crowd_fidelity_fixed_ref`  | **Headline Metric #1**: `(F - F_uniform) / (F_ref - F_uniform)` evaluated against the full-panel human reference (`--distribution_reference_csv`). Can be negative when worse than uniform random or exceed `100%` under finite-sample variance.
`spread_fidelity`           | Achievable Miller-Madow entropy recovery `(E_collapse - E) / (E_collapse - E_ref)` using within-cohort reference.
`spread_fidelity_fixed_ref` | **Headline Metric #3**: `(E_collapse - E) / (E_collapse - E_ref)` evaluated against the full-panel human reference. `100%` means the synthetic panel matches real human response diversity; `0%` means a spread error as large as that of a fully collapsed panel (even if `crowd_fidelity_fixed_ref` looks moderate on a skewed item).

### C. `rq_level/rq_level_summary.csv` and `rq_level/rq_level_rqs.csv`

Grades research hypotheses (`rq_specs.json`) by comparing the synthetic panel's
point-estimate verdict against the human cohort's verdict.

Column                                                  | Description
:------------------------------------------------------ | :----------
`study_id`                                              | Study slice (`ALL` for the aggregate headline row, or per-study `<study_id>` rows).
`n_rqs_scored`, `n_rqs_decidable`                       | Total scored research questions and decidable conclusive research questions in the slice.
`rq_match_rate`                                         | **Headline Metric #6**: Fraction of decidable RQs where `pass == True` (the twin agreed with the human panel on at least `min_checks_pass` checks; not the same as equal verdicts when that is below the check count). Report `mean_human_ceiling` next to it.
`mean_human_ceiling`                                    | Mean across decidable RQs of the cohort's bootstrap `human_ceiling` (same-n persona resamples with replacement, `--num_resamples`, default 500, frozen when `--human_ceiling_ref_csv` is supplied). Per RQ, `human_ceiling` is the share of those resamples in which the resampled human panel reaches the full cohort's verdict; it depends only on the human rows.
`normalized_parity`                                     | Secondary: `rq_match_rate / mean_human_ceiling`. A point-estimate rate over a bootstrap reproducibility rate, so it can exceed 100%.
`normalized_boot_pass`                                  | Secondary: mean paired-bootstrap twin pass rate / mean ceiling.
`stakes_weighted_parity`                                | Secondary: decision parity weighted by `stakes` (`p0_high = 9.0`, `p1_medium = 3.0`, `p2_low = 1.0`).
`zero_shot_rq_match_rate`, `parity_lift_over_zero_shot` | Decision parity of the paired `--zero_shot_run_dir` / `--zero_shot_predictions_parquet` baseline and `rq_match_rate - zero_shot_rq_match_rate`.
`rq_match_rate_high_sep`, `normalized_parity_high_sep`  | Raw and ceiling-normalized decision parity restricted to RQs whose spec sets `separability: "high"` (the default); not derived from `human_ceiling`.
`n_sampling_risk_caveat`                                | RQs with `human_ceiling < 0.80`.

### D. `coded_stance_kappa_by_study.csv` and `coded_stance_kappa.csv`

Summarizes blind open-ended stance agreement (``synthetic-respondent-eval`` and
`human_twin_agreement.csv` from ``stance_coder``) per study (`study_id`) and per
coded variable (`study_id`, `rq_id`, `coded_variable`).

Column                           | Description
:------------------------------- | :----------
`study_id`                       | Study identifier. In `coded_stance_kappa_by_study.csv`, `ALL` is the pair-weighted mean of per-variable kappas; no interval is computed.
`rq_id`, `coded_variable`        | Research question identifier and `CodingVariable` name (in `coded_stance_kappa.csv` and `human_twin_agreement.csv`).
`n_vars`, `n_vars_kappa`         | Number of coded variables and variables with a defined kappa (at least 5 pairs and chance agreement below 1).
`n_pairs`, `n_pairs_informative` | Total paired `(persona, variable)` coded open-ended responses and pairs where at least one side expressed a stance.
`raw_agreement`                  | Unadjusted fraction of pairs where the twin's blind-coded category matches the human's blind-coded category.
`cohens_kappa`                   | **Headline Metric #5**: Chance-corrected Cohen's $\kappa = (p_o - p_e) / (1 - p_e)$.
`cohens_kappa_excl_both_ne`      | Cohen's $\kappa$ computed on pairs where at least one respondent was not coded `"Not expressed"`.

--------------------------------------------------------------------------------

## 3. Validity Extensions (``synthetic-respondent-validity``)

### A. `validity_extensions/structure.csv`

Measures whether the synthetic panel preserves the empirical inter-item Pearson
correlation matrix $R$ across Likert items (reference rows need
`--structure_reference_csv`). Tidy rows are keyed by `metric`, `item_pool`,
`pair_scope` (`all`, `within_study`, `cross_study`), and `pair_set` (`own`,
`common`).

Metric (`metric` column)               | Description
:------------------------------------- | :----------
`n_reference_pairs`                    | Number of question pairs $(i, j)$ where both items vary in both the human and synthetic panels.
`n_reference_pairs_incl_collapsed`     | Total question pairs $(i, j)$ that vary in the human reference panel (pairs kept when an undefined twin correlation is scored as 0).
`corr_with_reference_twin`             | Pearson correlation $r(r_{\text{twin}}, r_{\text{ref}})$ on non-collapsed pairs.
`corr_with_reference_same_n_human`     | Expected correlation between a same-$N$ real human subsample's correlation matrix and the full reference matrix.
`relationship_fidelity`                | `corr_with_reference_twin / corr_with_reference_same_n_human` (unpenalized for collapsed pairs).
`relationship_fidelity_incl_collapsed` | **Headline Metric #4**: the code writes one row per `pair_scope` and `pair_set` and marks none as headline. This skill quotes the `pair_scope == "all"`, `pair_set == "own"` row for a single arm, and the `pair_set == "common"` row when arms are compared. The same ratio as `relationship_fidelity`, computed with undefined twin correlations scored as 0. A fully collapsed arm scores 0; for a partly collapsed arm the score can move either way.

`relationship_fidelity_incl_collapsed` scores an undefined twin correlation as
0; a fully collapsed arm scores 0. For a partly collapsed arm the imputed zeros
can move the score in either direction, so state how many pairs were imputed.
The pair set still depends on each arm's missing answers; pass
`--structure_common_pairs_with` to compare arms on the same pairs. The metric
uses Likert items only and needs a reference panel with at least 30 respondents
per item pair outside the evaluated cohort.

### B. `validity_extensions/ppi.csv`

Implements Prediction-Powered Inference (`PPI++`) to estimate the realized
variance reduction and effective human sample multiplier when augmenting a small
gold human sample with synthetic predictions.

Metric (`metric` column)         | Description
:------------------------------- | :----------
`mean_lambda`                    | Optimal `PPI++` tuning weight $\hat{\lambda} \in [0, 1]$ balancing synthetic prediction covariance against variance.
`median_realized_ess_multiplier` | Realized ratio of classical human-only variance to `PPI++` variance ($N_{\text{eff}} / N_{\text{human}}$). A multiplier of `1.00x` indicates zero effective sample gain; `1.20x` equates to a 20% human sample expansion. One row per `labeled_n` (10, 20, 40) and estimand type; quote the `labeled_n` and the `coverage` row with it. $\hat{\lambda}$ is clipped to [0, 1].

--------------------------------------------------------------------------------

## 4. Paired Multi-Arm Comparison (``synthetic-respondent-compare``)

Written to `--output_dir` when comparing $K \ge 2$ evaluation runs against a
reference arm (first entry in `--run_dirs`). Each directory in `--run_dirs`
needs `all_predictions.parquet`, or the `00_locked_specs/eval_manifest.json`
that ``synthetic-respondent-eval`` writes when it is run with `--predictions_parquet`
(the manifest records the parquet path, which must still exist). The RQ-level
files also need `rq_level/rq_level_rqs.csv` in each directory.

File                          | Description
:---------------------------- | :----------
`paired_item_level.csv`       | Matched `(persona, item)` differences (`accuracy`, `persona_lift`, `skill_vs_population`, `within_question_r`, `tvd`, `entropy_ratio`) with 95% persona-cluster BCa bootstrap confidence intervals (`ci_low`, `ci_high`) and two-sided bootstrap p-values (`p_boot`). Uses its own auto-proposed catalog. `p_boot` is not multiplicity-adjusted.
`paired_rq_level_summary.csv` | Matched decidable RQ differences (`decision_parity`, `mean_twin_boot_pass_rate`, `parity_share_of_ceiling`), discordant counts (`ref_pass_run_fail`, `ref_fail_run_pass`), exact binomial `mcnemar_p`, and Holm-Bonferroni family-wise error rate adjusted p-values (`mcnemar_p_holm`). Written only when the inputs are ``synthetic-respondent-eval`` output directories. Holm covers the non-reference arms only.
`paired_rq_level_per_rq.csv`  | Per-RQ pass and bootstrap pass-rate differences between each run and the reference arm.
`paired_check_level.csv`      | Per-check pass and twin value differences between each run and the reference arm.

`paired_item_level.csv` compares matched `(persona, item)` pairs with a
persona-cluster BCa bootstrap; it re-proposes its own catalog and cannot take
yours, so hand-tagged duplicates and exclusions are included.
`paired_rq_level_summary.csv` gives an exact McNemar test on RQs decidable in
both arms. That test and the RQ interval treat RQs as independent although they
share respondents, so read them as descriptive; with fewer than 6 discordant RQs
the p-value cannot fall below 0.05, so a non-significant result is not evidence
of no difference. `mcnemar_p_holm` adjusts only across the non-reference arms.
The `p_boot` values are not adjusted: name one primary item-level metric before
running. The item-level intervals resample personas and hold the questions
fixed, and the RQ-level interval resamples only the RQs that were written; none
of them covers new studies.
