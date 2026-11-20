# Schemas, Catalog Roles, and Hypothesis Check DSL

This reference defines the input schemas, question catalog columns, declarative
research question check grammar (`rq_specs.json`), and open-ended stance coding
schema (`stance_coding.json`) consumed by the evaluation binaries in the
[synthetic_respondent_eval package](../../../src/synthetic_respondent_eval/).

## Table of Contents

-   [1. Input Data Schemas](#1-input-data-schemas)
    -   [A. Predictions Table](#a-predictions-table-all_predictionsparquet-or-iter_predictionsjsonl)
    -   [B. Consolidated Human Profile Table](#b-consolidated-human-profile-table-consolidated_datacsv)
    -   [C. Study Timeline Table](#c-study-timeline-table-study_timelinecsv)
    -   [D. Full Panel Reference Table](#d-full-panel-reference-table-full_panel_referencecsv)
-   [2. Question Catalog Schema](#2-question-catalog-schema-questions_catalogcsv)
-   [3. Research Question Specification Grammar](#3-research-question-specification-grammar-rq_specsjson)
    -   [Top-Level RQ Object Fields](#top-level-rq-object-fields)
    -   [Statistic and Segment Objects](#statistic-and-segment-objects)
    -   [Ten Declarative Check Types](#ten-declarative-check-types-type)
    -   [Verdicts and the Pass Rule](#verdicts-and-the-pass-rule)
    -   [Complete `rq_specs.json` Example](#complete-rq_specsjson-example)
-   [4. Open-Ended Stance Coding Schema](#4-open-ended-stance-coding-schema-stance_codingjson)
    -   [`RQCodingSpec` and `CodingVariable` Fields](#rqcodingspec-and-codingvariable-fields)
    -   [Referencing Coded Variables in `rq_specs.json`](#referencing-coded-variables-in-rq_specsjson)

--------------------------------------------------------------------------------

## 1. Input Data Schemas

### A. Predictions Table (`all_predictions.parquet` or `iter_*/predictions.jsonl`)

Supply synthetic respondent predictions as either a single Parquet file
(`--predictions_parquet` or `<run_dir>/all_predictions.parquet`) or iteration
subdirectories (`<run_dir>/iter_*/predictions.jsonl`). When adapting an external
or vendor Bring-Your-Own-Predictions (BYOP) CSV/Parquet file, map each row to
the canonical columns below (every evaluated row requires both a matched human
ground-truth answer and the synthetic prediction, with `[single] ` or
`[multiple] ` prefixed onto the question text for closed items; open-ended rows
must carry `question_type = open_ended_text`, otherwise they are scored as
closed categorical items). ``stance_coder`` drops rows typed as closed but also
codes rows with a blank type and whole files without a `question_type` column,
so an untyped file can be both stance-coded and scored as closed items. Columns:

Column (`SingleItemPrediction`) | Shorthand / BYOP Alias | Type                         | Required         | Description
:------------------------------ | :--------------------- | :--------------------------- | :--------------- | :----------
`user_id`                       | `User`                 | `string`                     | Yes              | Unique respondent or persona identifier matching `consolidated_data.csv`.
`study_id`                      | `Study id`             | `string`                     | Yes              | Study identifier (for example, `Study_001_Gaming`).
`data_description`              | `question_id`          | `string`                     | Yes              | Canonical question text prefixed by response format: `[single] ...`, `[multiple] ...`, or `[open] ...`.
`ground_truth_point`            | `ground_truth`         | `string`                     | Yes              | Human respondent's actual response string. For `[multiple]` items, semicolon-delimited options (`Option A; Option B`).
`predicted_response_text`       | `prediction`           | `string`                     | Yes              | Synthetic respondent's predicted response string in the same format as `ground_truth_point`.
`options`                       | `Options`              | `list[str]` or JSON `string` | For closed items | Ordered list of valid answer options for `[single]` and `[multiple]` items when options are not embedded inline in `data_description` (`... - Options: Opt A, Opt B` or `The answer options were: • Opt A • Opt B`). Empty list `[]` for `[open]` items.
`data_id`                       | -                      | `string`                     | Optional         | Stable item identifier within a study. Automatically synthesized from `(study_id, data_description)` when omitted in BYOP tables.
`question_type`                 | `question_type`        | `string`                     | For open items   | Closed/open taxonomy (`likert_ordinal`, `categorical_nominal`, `multi_select`, `numeric_continuous`, `open_ended_text`). Automatically inferred from `data_description` and `options` when omitted, which types free-text answers as a closed item.
`data_type`                     | `data_type`            | `string`                     | Optional         | Source modality (`Survey response`, `Quantitative`, or `Qualitative`). Defaults to `Qualitative` for rows typed `open_ended_text` and `Survey response` otherwise.
`iteration_id`                  | `iteration`            | `int`                        | Optional         | Monte Carlo simulation index. Defaults to `1`. Under `--iteration_policy=first`, only the lowest iteration is scored.
`individual_accuracy`           | -                      | `float`                      | Optional         | Per-row closed-item score on `[0.0, 1.0]`. Automatically computed by `refresh_closed_item_scores` for every closed row with a parseable prediction.

### B. Consolidated Human Profile Table (`consolidated_data.csv`)

Passed via `--profile_csv` (or `--human_long_csv` in
``direct_decision_forecaster``) to compute per-persona study counts
(`persona_study_counts_from_records`), profile attribute slices
(`slices/slice_attributes.csv`), and segment filters in `rq_specs.json`. In
``direct_decision_forecaster`` the human table is used to list items and options
and for segment membership. The forecast is graded against the held-out human
answers in `--reference_predictions_parquet` when that flag is set, otherwise
against the human table. RQ tables are written under
`<forecast_output_dir>/<prior_data>/ref_twin_heldout/` (or `ref_full_panel/`).

Column             | Type     | Required | Description
:----------------- | :------- | :------- | :----------
`User`             | `string` | Yes      | Unique human respondent identifier.
`Study id`         | `string` | Yes      | Source study identifier (`Profile` for static onboarding attributes, or `<Study id>` for study responses).
`Data type`        | `string` | Yes      | Record category (`Profile`, `Survey response` / `Quantitative`, or `Qualitative`).
`Data description` | `string` | Yes      | Attribute name or canonical question text (`[single] ...`, `[multiple] ...`, `[open] ...`).
`Data point`       | `string` | Yes      | Recorded human value or response string.
`Options`          | `string` | Optional | JSON-encoded list or semicolon-delimited string of valid options for closed survey items when options are not embedded in `Data description`.

### C. Study Timeline Table (`study_timeline.csv`)

Passed via `--study_timeline_csv` (or `--timeline_csv` in
``direct_decision_forecaster``) for chronological splits
(`--split_unit=chronological`) and prior-study marginal baselines
(`--analyses=prev_marginals`). `run_pipeline --dry_run_split_audit` with
`--split_unit=loso` writes `loso_split.json`. With `--split_unit=chronological`
it writes `leakage_audit.json`.

Column           | Shorthand Alias    | Type                    | Required | Description
:--------------- | :----------------- | :---------------------- | :------- | :----------
`study_id`       | `Study id`         | `string`                | Yes      | Study identifier matching `Study id` in `consolidated_data.csv` (must include a dated `Profile` row in canonical 5-column files; auto-inferred 1 day before the earliest study in shorthand 2- or 3-column files).
`fielding_start` | `field_start_date` | `YYYY-MM-DD`            | Yes      | First fielding day (or empty when both `fielding_start` and `fielding_end` are undated).
`fielding_end`   | `field_end_date`   | `YYYY-MM-DD`            | Optional | Last fielding day (inclusive; defaults to `fielding_start` when omitted in 2-column shorthand files).
`date_source`    | -                  | `string`                | Optional | Provenance of the fielding dates (defaults to `"user_supplied"` in shorthand files).
`confirmed`      | -                  | `bool` (`true`/`false`) | Optional | Whether dates were confirmed by the study owner (defaults to `"true"` in shorthand files).

### D. Full Panel Reference Table (`full_panel_reference.csv`)

Passed via `--distribution_reference_csv` (``synthetic-respondent-eval``) and
`--structure_reference_csv` (``synthetic-respondent-validity``). It holds the
answers of the full human panel in the `consolidated_data.csv` columns (`User`,
`Study id`, `Data type`, `Data description`, `Data point`). The cohort is the
set of respondents in the predictions table. Both flags are optional: without
`--distribution_reference_csv` the `_fixed_ref` rows are not written, and
without `--structure_reference_csv` relationship fidelity is not produced.

--------------------------------------------------------------------------------

## 2. Question Catalog Schema (`questions_catalog.csv`)

Generated automatically by `propose_questions_catalog` (in
[questions_catalog.py](../../../src/synthetic_respondent_eval/questions_catalog.py))
or supplied via `--questions_catalog_csv`. Edit `question_role`. When editing an
existing catalog in place, keep its header columns. If the file has both `role`
and `question_role`, set both: `question_role` wins when the two differ. If it
has only `role`, edit `role`. Catalog rows match on equality, after trimming
surrounding whitespace, of `(study_id, question_text)` with the predictions'
`(study_id, data_description)`. Items missing from the catalog are scored.

Column                    | Shorthand Alias                         | Type     | Allowed Values / Description
:------------------------ | :-------------------------------------- | :------- | :---------------------------
`question_id`             | -                                       | `string` | Item identifier (`Q001`, `Q002`, ... in an auto-proposed catalog).
`study_id`                | `Study id`                              | `string` | Study identifier matching the predictions table.
`question_text`           | `Data description` / `data_description` | `string` | Match key: must equal the predictions' `data_description` after trimming surrounding whitespace. The aliases are read only when `question_text` is empty.
`question_type`           | -                                       | `string` | Informational; scoring uses the predictions table.
`canonical_question_type` | -                                       | `string` | Informational; scoring uses the predictions table.
`role`                    | -                                       | `string` | Legacy granular role. For dropping and excluding items it is read only when `question_role` is empty; the concept slice and the screener-field lookup also read it, so keep it equal to `question_role`.
`question_role`           | -                                       | `string` | The five canonical roles: `standard_target`, `concept_or_ab_stimulus`, `profile_duplicate_target`, `grounding_or_slicing_attribute`, `exclude`. Unknown strings become `standard_target`.
`is_concept_or_ab`        | `is_concept_item`                       | `bool`   | Concept or A/B stimulus flag.
`ab_variant_group`        | `concept_type`                          | `string` | A/B stimulus group.
`ab_variant_label`        | -                                       | `string` | Variant label within the group.
`duplicate_key`           | -                                       | `string` | Key of the duplicated profile field. Derived from `duplicate_profile_field` when empty.
`duplicate_profile_field` | `profile_attribute_match`               | `string` | Name of the matching static profile field for a profile duplicate, else empty.
`duplicate_risk`          | -                                       | `string` | Duplicate risk tag set by the auto-proposal.
`notes`                   | -                                       | `string` | Free text (`auto-proposed` in a generated catalog).

> **Survey Weight Rejection**: `reject_survey_weights` raises a `ValueError` if
> a catalog or input table contains any column named `weight`, `weights`,
> `survey_weight`, `survey_weights`, `sample_weight`, `sample_weights`, or
> `respondent_weight`. Survey weights are not supported. `--persona_weights_csv`
> applies per-persona weights to the distribution fidelity report only.

--------------------------------------------------------------------------------

## 3. Research Question Specification Grammar (`rq_specs.json`)

Implemented in
[research_question_metrics.py](../../../src/synthetic_respondent_eval/research_question_metrics.py).
The root JSON object holds `"specs"` (or `"research_questions"` in shorthand
draft files). When editing an existing `rq_specs.json` file in place, preserve
its existing top-level key and check field style; when authoring a new file for
``synthetic-respondent-eval``, use the canonical `"specs"` and `stat` structure below.

> **Non-Negotiable Pre-Scoring Lock**: Every field in `rq_specs.json`
> (`threshold` / `value`, `min_checks_pass`, `checks` membership, and `stakes`)
> must be frozen before viewing synthetic predictions or RQ evaluation results.
> Never add `min_checks_pass`, relax a multi-check pass count, adjust a
> threshold, or drop a failing check after seeing that an RQ missed.

### Top-Level RQ Object Fields

Field                            | Type         | Required | Description
:------------------------------- | :----------- | :------- | :----------
`study_id`                       | `string`     | Yes      | Study identifier (`Study id`).
`rq_id`                          | `string`     | Yes      | Unique research question identifier within the study (for example, `"RQ1"`).
`research_question` (or `title`) | `string`     | No       | Short descriptive hypothesis statement for reports.
`stakes` (or `stakes_level`)     | `string`     | No       | Decision criticality tier: `"p0_high"` (weight `9.0`), `"p1_medium"` (weight `3.0`), or `"p2_low"` (weight `1.0`, default).
`min_checks_pass`                | `int`        | No       | Minimum number of checks in `checks` on which the twin must agree with the human panel for the RQ to pass. When this is below the number of checks, a pass does not guarantee equal verdicts. Defaults to `len(checks)` (all checks must pass). Must be set prior to viewing predictions, never added post-hoc to rescue a failed check.
`separability`                   | `string`     | No       | Optional `"high"` or `"low"` prior separability tag.
`not_scored_reason`              | `string`     | No       | Optional reason string (`null` when scored; set when an RQ is intentionally skipped).
`checks`                         | `list[dict]` | Yes      | Non-empty list of check specifications (see the 10 check types below).

The stakes weights (`9.0`, `3.0`, `1.0`), the `min_tau` default of `0.6` and the
`0.80` ceiling caveat are code defaults; `--min_rq_personas=8` is the skill's
working cut-off (the flag defaults to 0). This reference gives no derivation for
any of them, so report them as conventions and state them with the result.

### Statistic and Segment Objects {#statistic-and-segment-objects}

-   **`<stat>` object**: Identifies the item statistic evaluated on both the
    human panel and the synthetic panel (`<ref>` is the exact `data_description`
    / `question_id` or a prefix unique within the study):
    -   Option share (single option or union of options):
        `{"item": "<ref>", "options": ["Option A", ...]}`
    -   Mean polarity rank (Likert ordinal scale):
        `{"item": "<ref>", "mean": true}`
-   **`<segment>` object**: Splits respondents into two subgroups using human
    profile or study attributes:
    -   `{"item": "<ref>", "study_id": "Profile", "group_a": ["..."], "group_b":
        ["..."]}`
    -   (In shorthand draft specs, segments may also appear as `segment_a` /
        `segment_b` dictionaries with
        `{"source": "profile", "field": "...", "values": [...]}`.)

### Ten Declarative Check Types (`type`)

1.  **`top_k`**: Asserts that `target_option` (or `expected_option` /
    `expected_options` with exactly one entry) appears among the top `k` most
    frequently selected options on `item` (`question_id`).
    -   Fields: `type: "top_k"`, `item` (or `question_id`), `k` (`int`),
        `target_option` (or `expected_option` / `expected_options` with exactly
        one entry), optional `exclude_options` (`list[str]`).
2.  **`top_k_overlap`**: Asserts that the synthetic and human top-`k` option
    sets share at least `min_overlap` options (or match `target_option`).
    -   Fields: `type: "top_k_overlap"`, `item` (or `question_id`), `k` (`int`),
        `min_overlap` (`int`, default `k`: the two top-`k` sets must be
        identical), optional `target_option`, optional `exclude_options`
        (`list[str]`).
3.  **`threshold`**: Checks whether `stat` falls on the same side of `threshold`
    (`stat >= threshold`) in both the synthetic and human panels (or compares
    `metric` against `value` with `op` in shorthand specs).
    -   Canonical fields: `type: "threshold"`, `stat` (`dict`), `threshold`
        (`float`).
    -   Shorthand fields: `question_id`, `metric`, `op`, `value` (`float`),
        optional `option` / `options`.
4.  **`order`**: Checks that `stat_a` and `stat_b` have the same ordering sign
    (`sign(stat_a - stat_b)` matches between human and synthetic panels).
    -   Canonical fields: `type: "order"`, `stat_a` (`dict`), `stat_b` (`dict`).
    -   Shorthand fields: `question_id`, `metric`, `higher_option`,
        `lower_option`.
5.  **`rank_corr`**: Checks that the Kendall tau-b of option shares on `item`
    between the synthetic and human panels is at least `min_tau`.
    -   Canonical fields: `type: "rank_corr"`, `item` (`str`), `min_tau`
        (`float`, default `0.6`), optional `exclude_options` (`list[str]`).
6.  **`segment_order`**: Checks that subgroup `group_a` vs. `group_b` in
    `segment` has the same directional ordering on `stat`
    (`sign(stat|A - stat|B)`) in both panels.
    -   Canonical fields: `type: "segment_order"`, `stat` (`dict`), `segment`
        (`dict`).
    -   Shorthand fields: `question_id`, `segment_a`, `segment_b`, `metric`,
        optional `option`.
7.  **`diff_threshold`**: Checks whether `(stat_a - stat_b) >= threshold` (or
    `(stat|A - stat|B) >= threshold` when `stat` and `segment` are given) holds
    on the same side in both panels.
    -   Canonical fields: `type: "diff_threshold"`, `threshold` (`float`), and
        either `("stat_a", "stat_b")` or `("stat", "segment")`.
8.  **`in_band`**: With `band: [lo, hi]`, passes when both panels are inside or
    both are outside; with `tolerance`, passes when
    `|twin - human| <= tolerance`.
    -   Canonical fields: `type: "in_band"`, `stat` (`dict`), and either `band`
        (`[lo, hi]`) or `tolerance` (`float`).
9.  **`cross_item_rank_corr`**: Checks that the Kendall tau-b between the
    synthetic and human vectors of $\ge 3$ item statistics (`stats`) is at least
    `min_tau`.
    -   Canonical fields: `type: "cross_item_rank_corr"`, `stats`
        (`list[stat]`), `min_tau` (`float`, default `0.6`).
10. **`diff_of_diffs`**: Tests an interaction effect $((a|_A - b|_A) - (a|_B -
    b|_B))$ using `stat_a`, `stat_b`, and `segment` (or four statistics
    `stat_a`, `stat_b`, `stat_c`, `stat_d`) for sign agreement
    (`threshold: null`) or against a numeric `threshold`.
    -   Canonical fields: `type: "diff_of_diffs"`, `stat_a`, `stat_b`, and
        either `segment` or `("stat_c", "stat_d")`, plus optional `threshold`.

> **Known Limits**: `rank_corr` at `min_tau` 0.6 is passed by a panel where
> every twin picks the human modal option on items with 5 or fewer options
> (tau-b 0.82, 0.71, 0.63 for 3, 4, 5 options, and 1.0 for 2 options). Raising
> `min_tau` to 0.8 removes the 4- and 5-option cases only; on items with 2 or 3
> options `rank_corr` cannot detect this collapse, so read it next to spread
> fidelity. `in_band` with `band` does not check direction. Untargeted top-`k`
> ties are broken by option order; a targeted `top_k` whose target is tied
> across the `k` boundary is `INCONCLUSIVE` and does not pass. Segment checks
> run with as few as one person per group, and `--min_rq_personas` counts
> respondents on the item, not per segment.

### Verdicts and the Pass Rule

Checks with a verdict on each panel (`threshold`, `diff_threshold`, `in_band`
with `band`, targeted `top_k` and `top_k_overlap`, `order`, `segment_order`,
`diff_of_diffs`) grade `TRUE` or `FALSE` on the point estimate; `INCONCLUSIVE`
is kept for missing data, exact ties on the sign checks, and a targeted top-`k`
tied at the `k` boundary. `rank_corr`, `cross_item_rank_corr`, untargeted
`top_k` / `top_k_overlap` and tolerance `in_band` have no human verdict: the
human side is always `TRUE`. An RQ passes when at least `min_checks_pass` checks
agree, which is not the same as equal verdicts when `min_checks_pass` is below
the number of checks; compare `human_verdict` and `twin_verdict` directly for
those RQs. RQs with `human_ceiling < 0.80` carry
`sampling_risk_caveat = LOW_SAMPLE_STABILITY` and are counted in
`n_sampling_risk_caveat`. There is no stability-restricted match rate: filter
`rq_level_rqs.csv` on `human_ceiling` yourself.

In a `--rq_self_check` run the twin side is replaced by the human answers, so
`pass` is `TRUE` unless the check does not resolve on the human data. An exact
tie on a sign check gives `status` `scored` and, on that check, `pass` `FALSE`
and grade `INCONCLUSIVE`; when the RQ needs that check to reach
`min_checks_pass`, the RQ's `human_verdict` is `INCONCLUSIVE` and the RQ is left
out of `rq_match_rate` but counted in `rq_match_rate_all_scored`. A targeted
top-`k` tied at the `k` boundary and an undefined rank correlation also give
`pass` `FALSE`. An item with no parseable human rows, or an item that is not in
the data, gives `status` `error` with empty `pass` and verdict columns and the
reason in `detail`; a statistic that is undefined on existing rows (for example
an empty segment cell) stays `scored` with `pass` `FALSE`. The run still exits
0, so look for these rows. Treat each of these as a spec problem to fix before
scoring. To see whether a hypothesis holds on the cohort, read `human_verdict`.
`rank_corr`, `cross_item_rank_corr`, untargeted `top_k` / `top_k_overlap` and
tolerance `in_band` have no human verdict to read.

### Complete `rq_specs.json` Example

```json
{
  "specs": [
    {
      "study_id": "Study_001_Gaming",
      "rq_id": "RQ1",
      "research_question": "Creators rank unpredictable ad revenue above brand deal discovery as their primary monetization pain point.",
      "stakes": "p0_high",
      "min_checks_pass": 1,
      "checks": [
        {
          "type": "order",
          "stat_a": {
            "item": "[multiple] Which monetization challenges have you experienced in the past 6 months?",
            "options": ["Unpredictable ad revenue"]
          },
          "stat_b": {
            "item": "[multiple] Which monetization challenges have you experienced in the past 6 months?",
            "options": ["Finding brand sponsorship deals"]
          }
        }
      ]
    }
  ]
}
```

--------------------------------------------------------------------------------

## 4. Open-Ended Stance Coding Schema (`stance_coding.json`)

Consumed by ``stance_coder``
([stance_coder.py](../../../src/synthetic_respondent_eval/stance_coder.py)
and `stance_coder_main.py`). The runtime root object contains an `"rqs"` list of
`RQCodingSpec` objects, each holding a `"variables"` list of `CodingVariable`
definitions (draft specs may also use a flat `"variables"` list with `var_name`,
`question_ids`, and `coding_prompt`; when editing an existing draft file in
place, preserve its existing structure and keys).

### `RQCodingSpec` and `CodingVariable` Fields

Object / Field                   | Shorthand Alias | Type        | Required | Description
:------------------------------- | :-------------- | :---------- | :------- | :----------
`RQCodingSpec.study_id`          | `study_id`      | `string`    | Yes      | Study identifier matching `study_id` in predictions.
`RQCodingSpec.rq_id`             | `rq_id`         | `string`    | Yes      | Associated research question identifier.
`RQCodingSpec.research_question` | -               | `string`    | Yes      | Contextual RQ description (excluded from the coder prompt by default unless `--include_research_question=true`).
`RQCodingSpec.linked_items`      | `question_ids`  | `list[str]` | Yes      | One or more `[open]` question strings (or unique prefixes) whose responses are coded.
`CodingVariable.name`            | `var_name`      | `string`    | Yes      | Short `[a-z0-9_]+` variable identifier (must not end with `_evidence`).
`CodingVariable.coding_question` | `coding_prompt` | `string`    | Yes      | **Neutral** instruction describing what stance or theme to classify. Must not state what most respondents feel, leak the expected hypothesis direction, or contain double quotes or square brackets (parentheses are allowed when options round-trip cleanly).
`CodingVariable.categories`      | `categories`    | `list[str]` | Yes      | Mutually exclusive category labels ($\ge 2$ categories; 2-category `["Yes", "Not expressed"]` binary variables and $\ge 3$-category variables are both supported). **Must include `"Not expressed"`** as the fallback option for off-topic or uninformative responses.
`CodingVariable.ordered`         | -               | `bool`      | No       | `false` (default, nominal categories) or `true` (ordered Likert polarity categories; mutually exclusive with `multi: true`).
`CodingVariable.multi`           | `multi`         | `bool`      | No       | `false` (default, single-label `[single]`) or `true` (multi-theme check-all-that-apply `[multiple]`).
`CodingVariable.items`           | -               | `list[int]` | No       | Optional indices into `linked_items` when a variable applies to a subset of the RQ's open questions (`null` = all `linked_items`).
`CodingVariable.max_selected`    | -               | `int`       | No       | Optional cap on selected categories when `multi: true`.

### Referencing Coded Variables in `rq_specs.json`

Once ``stance_coder`` produces `coded_labels.csv`, reference any coded variable
inside `rq_specs.json` using the canonical `coded_item_ref` prefix (or shorthand
token):

-   Single-label (`multi: false`):
    `"[single] Coded label <study_id>/<rq_id>/<name>."`
-   Multi-label (`multi: true`):
    `"[multiple] Coded label <study_id>/<rq_id>/<name>."`
-   Shorthand token: `"coded:<study_id>:<rq_id>:<var_name>"`
