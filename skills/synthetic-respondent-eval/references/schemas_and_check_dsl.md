# Schemas, Catalog Roles, and Hypothesis Check DSL

Input schemas, 5-role catalog rules, 10-check `rq_specs.json` grammar, and
`stance_coding.json` format for `synthetic-respondent-eval` v1.

## 1. Input Data Schemas

### A. Predictions Table (`--predictions`: `.csv`, `.tsv`, `.jsonl`, `.parquet`)

One row per respondent x item x draw. Survey weight columns (`weight`,
`weights`, `survey_weight`, `survey_weights`, `sample_weight`,
`sample_weights`, `respondent_weight`, `respondent_weights`) raise `ValueError`.

| Column | Accepted BYOP Aliases | Required | Description |
| :--- | :--- | :--- | :--- |
| `user_id` | `User`, `respondent`, `respondent_id`, `persona_id`, `participant_id` | Yes | Unique respondent or persona id. |
| `study_id` | `Study id`, `survey`, `survey_id`, `study`, `wave` | No (default `study_1`) | Survey or study id. |
| `question_id` | `question_id` | No | Stable item id. |
| `data_description` | `Data description`, `question_text`, `q_text`, `question`, `question_id` | Yes | Question text, optionally prefixed `[single]`, `[multiple]`, or `[open]`. |
| `options` | `Options`, `choices`, `answer_options`, `scale_options` | Closed items | JSON list, `;`-delimited, or `\|`-delimited options in display order. |
| `question_type` | `question_type` | No | `likert_ordinal`, `categorical_nominal`, `multi_select`, `numeric_continuous`, or `open_ended_text`. |
| `ground_truth_point` | `ground_truth`, `Data point`, `truth`, `real_answer`, `human_answer` | Yes | Human answer (`;` or JSON list for multi-select). |
| `predicted_response_text` | `prediction`, `response`, `twin_answer`, `synthetic_answer`, `llm_response`, `predicted_answer` | Yes | Synthetic answer in the same format; empty means missing. |
| `iteration_id` | `iteration` | No (default `1`) | Draw index. The loader keeps the earliest non-missing draw per `(user_id, item)`. |
| `is_dropped` | `is_dropped` | No | True when the synthetic answer failed (normalized to `twin_missing`). |

Convert vendor tables or wide human/twin tables with `synthetic-respondent-eval adapt`:
- Long vendor table: `--input <path> --output <path>`
- Wide tables: `--human_wide <path> --twin_wide <path> --id_col <col> --output <path>`

### B. Optional Tables (`--profile`, `--study_directory`, `--reference`)

- **Profile (`--profile`)**: Long format with `User`, `Study id` (`Profile` for
  static attributes), `Data description`, `Data point`. Used only for segment
  checks.
- **Study directory (`--study_directory` in `forecast`)**: CSV with `study_id`,
  `name`, `design_description`.
- **Fixed reference (`--reference` in `score`)**: Same format as
  `--predictions`; supplies `P_h` for `crowd_fidelity` and `spread_fidelity`.

## 2. Five-Role Question Catalog (`questions_catalog.csv`)

Columns: `study_id`, `question_text`, `question_id`, `question_type`,
`question_role`, `notes`. Unknown roles raise `ValueError` in `check` and
`lock` (`strict=True`), and fall back to `standard_target` with a warning
elsewhere.

| Role (`question_role`) | Scoring Behavior |
| :--- | :--- |
| `standard_target` | Scored in `headline` metrics. |
| `concept_or_ab_stimulus` | Scored in `headline` metrics. |
| `profile_duplicate_target` | Scored separately in `profile_duplicate`, excluded from `headline`. |
| `grounding_or_slicing_attribute` | Excluded from item metrics; may define segments. |
| `exclude` | Excluded from all metrics. |

## 3. Hypothesis Check DSL (`rq_specs.json`)

Root JSON holds `{"specs": [...]}` (or `"research_questions"` in shorthand).
Freeze all fields before viewing synthetic results.

### Top-Level RQ Fields

- `study_id` (`str`), `rq_id` (`str`), `research_question` (`str`).
- `stakes`: `"p0_high"` (`9.0`), `"p1_medium"` (`3.0`), `"p2_low"` (`1.0`).
- `min_checks_pass` (`int`, default `len(checks)`), `checks` (`list`).

### `<stat>` and `<segment>` Objects

- **Option share**: `{"item": "<ref>", "options": ["Option A"]}`
- **Likert mean (rank `1..R`)**: `{"item": "<ref>", "mean": true}`
- **Inter-item correlation**: `{"corr": {"item_x": "<ref1>", "item_y": "<ref2>", "method": "pearson"}}` (`"pearson"` or `"spearman"`)
- **Segment**: `{"item": "<attr>", "study_id": "Profile", "group_a": ["..."], "group_b": ["..."]}` (shorthand: `segment_a` / `segment_b`)

Item refs resolve by exact `question_id`, exact `data_description`, then unique
prefix; ambiguous refs are errors.

### Ten Check Types (`type`)

1. **`threshold`**: `stat`, `op` (`>=`, `>`, `<=`, `<`), `threshold`, optional `segment`.
2. **`order`**: `stat_a`, `stat_b` (or `question_id`, `higher_option`, `lower_option`); TRUE when `stat_a > stat_b`.
3. **`top_k`**: `item`, `k`, optional `target_option`, optional `exclude_options`. Tie across rank `k` is `INCONCLUSIVE`.
4. **`top_k_overlap`**: `item`, `k`, optional `min_overlap` (default `k`), optional `exclude_options`.
5. **`rank_corr`**: `item`, optional `min_tau` (default `0.6`), optional `exclude_options`. Mode-collapsed panels are `INCONCLUSIVE`.
6. **`segment_order`**: `stat`, `segment`; TRUE when `stat|A > stat|B`.
7. **`diff_threshold`**: `threshold` plus `("stat_a", "stat_b")` or `("stat", "segment")`; TRUE when `diff >= threshold`.
8. **`in_band`**: `stat` plus `band: [lo, hi]` or `tolerance` (`|other - human| <= tolerance`).
9. **`cross_item_rank_corr`**: `stats` (>= 3 stat dicts), optional `min_tau` (`0.6`).
10. **`diff_of_diffs`**: `stat_a`, `stat_b` plus `segment` (or `stat_c`, `stat_d`), optional `threshold` (sign match when omitted).

**Pass rule**: An RQ passes when `human_state == "CONCLUSIVE"` (`TRUE` or
`FALSE`) and at least `min_checks_pass` checks match the human conclusions.
Missing items or zero human rows yield `status == "error"` (failing `lock`).

## 4. Open-Ended Coding Schema (`stance_coding.json` and `coded_labels.csv`)

Root JSON holds `{"rqs": [{"study_id", "rq_id", "research_question", "linked_items", "variables"}]}`.

- **Variable rules**: `name` matches `[a-z0-9_]+`; `coding_question` must be
  neutral (no expected direction, majority claims, or mention of twins/AI);
  `categories` (>= 2) must include `"Not expressed"`; `multi` (`bool`).
- **Referencing in `rq_specs.json`**:
  `"[single] Coded label <study_id>/<rq_id>/<name>."` (`[multiple]` when
  `multi: true`) or `"coded:<study_id>:<rq_id>:<name>"`.
- **`coded_labels.csv` columns**: `study_id`, `rq_id`, `user_id`,
  `coded_variable`, `human_label`, `twin_label`, `human_valid`, `twin_valid`,
  `options_json`, `iteration_id`, `multi`, `human_evidence`, `twin_evidence`.
  The loader also accepts `ground_truth_point`, `predicted_response_text`, and
  `data_description`.
