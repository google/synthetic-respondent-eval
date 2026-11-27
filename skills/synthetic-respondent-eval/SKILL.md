---
name: synthetic-respondent-eval
description: >-
  Evaluates synthetic survey respondents, digital twins, and AI personas against
  matched human survey and interview ground truth across six metrics: crowd
  fidelity, persona lift, spread fidelity, relationship fidelity, open-ended
  agreement, and decision parity.
  Use when:
  - Benchmarking synthetic survey or digital-twin predictions against human data.
  - Converting vendor or wide tables with `adapt` and authoring `questions_catalog.csv`,
    `rq_specs.json`, or `stance_coding.json`.
  - Running pre-registration (`catalog`, `check`, `lock`, `status`), side-blind
    open-ended coding (`code`), zero-shot forecasting (`forecast`), or `score`.
  Don't use for:
  - Human-only survey analysis without synthetic predictions, or designing live
    surveys.
---

# Synthetic Respondent Eval

Offline CLI (`synthetic-respondent-eval`) for scoring synthetic survey
respondents against matched human ground truth. Every non-LLM command runs
without network calls; only `code` and `forecast` call an LLM backend.

## Six-Metric Scorecard

Report all six metrics together from `scorecard.md` and `metrics.csv`:

| Dimension | Metric | 0% / Floor Anchor | 100% / Ceiling Anchor | Output File |
| :--- | :--- | :--- | :--- | :--- |
| 1. Crowd Fidelity | `crowd_fidelity` | Uniform / know-nothing (`0%`) | Same-size human sample (`100%`) | `metrics.csv` |
| 2. Persona Lift | `persona_lift` (`pp`) | Leave-one-out human crowd guess (`0 pp`) | Individual human match | `metrics.csv` |
| 3. Spread Fidelity | `spread_fidelity` | Single-option mode collapse (`0%`) | Same-size human spread (`100%`) | `metrics.csv` |
| 4. Relationship Fidelity | `relationship_fidelity_incl_collapsed` | Noise or collapse (`r = 0`) | Same-size human Likert matrix (`100%`) | `metrics.csv` |
| 5. Open-Ended Agreement | `cohens_kappa` | Chance agreement (`0.00`) | Perfect agreement (`1.00`) | `coding_agreement.csv` |
| 6. Decision Parity | `raw_parity`, `normalized_parity` | `0%` of conclusive RQs | `mean_human_ceiling` (bootstrap) | `parity_rqs.csv` |

When `--reference` is passed to `score`, crowd and spread fidelity use that
fixed human panel as `P_h`. All closed items (`likert_ordinal`,
`categorical_nominal`, `multi_select`) are included in pooled metrics. Items
with role `profile_duplicate_target` are scored in `bucket="profile_duplicate"`,
separate from `bucket="headline"`.

## Methodological Guardrails

1. **Keep outputs out of version control**: Write `--out` and `--ledger` to a
   git-ignored path such as `./eval_out`, because outputs contain
   respondent-level data and coded quotes.
2. **Drop survey weight columns**: Any weight column raises `ValueError`,
   because every metric is unweighted and silently ignoring weights would
   misstate population estimates.
3. **Use exact option matching**: Single answers match options only by exact
   string, case-insensitive string, or 1-based index, because fuzzy matching
   silently changes answers.
4. **Keep single-draw scoring separate from ensembles**: Score one synthetic
   answer per respondent and item rather than pooling multiple draws, because
   scoring a hidden ensemble against single draws inflates accuracy.
5. **Pair `crowd_fidelity` with `spread_fidelity` and `persona_lift`**: A
   panel that collapses onto the human modal option can score positive crowd
   fidelity while spread fidelity drops toward `0%` and persona lift stays near
   `0 pp`.
6. **Keep collapsed Likert pairs (`relationship_fidelity_incl_collapsed`)**:
   Retain zero-variance synthetic pairs as `r = 0.0`, because dropping them
   rewards mode-collapsed panels on the surviving pairs.
7. **Lock specs before scoring**: Never change thresholds, `min_checks_pass`,
   `stakes`, or checks after seeing synthetic results, because a rule fitted to
   the outcome is no longer a test.
8. **Code open-ends side-blind**: Never show human and synthetic answers
   together to a judge, because judges drift toward agreement when they see
   both. Include `"Not expressed"` in `categories`, because silence is not
   disagreement and forcing a stance biases agreement.
9. **Reuse one frozen human ceiling and frozen human codes**: Pass the same
   locked human codes (`--human_codes` in `code`), `--lock_dir`, and `--ledger`
   (or place each arm's `--out` under one shared parent directory so they share
   `<parent>/ledger.jsonl`) across arms, because different denominators make
   arms incomparable.
10. **Separate small studies (`--min_personas 8`)**: Report studies with fewer
    than 8 respondents separately, because their RQ verdicts flip under
    resampling.

## Workflow Phases and Commands

### Phase 1: Adapt and Propose Catalog

Convert vendor or wide tables if needed, then propose `questions_catalog.csv`
without computing synthetic results:

```bash
synthetic-respondent-eval adapt \
  --human_wide ./data/human_wide.csv \
  --twin_wide ./data/twin_wide.csv \
  --id_col respondent_id \
  --output ./eval_out/run1/predictions.csv

synthetic-respondent-eval catalog \
  --predictions ./eval_out/run1/predictions.csv \
  --profile ./data/profile.csv \
  --out ./eval_out/run1
```

Edit `question_role` in `questions_catalog.csv`: `standard_target` and
`concept_or_ab_stimulus` go to `headline`; `profile_duplicate_target` goes to
`profile_duplicate`; `grounding_or_slicing_attribute` and `exclude` are not
scored.

### Phase 2: Check, Blind Coding, and Spec Lock

Validate inputs, code open-ended answers side-blind if any RQ uses
`coded:<study_id>:<rq_id>:<name>`, then run `lock` to verify the human panel
passes its own checks and freeze SHA-256 hashes and bootstrap ceilings:

```bash
synthetic-respondent-eval check \
  --predictions ./data/preds.csv \
  --profile ./data/profile.csv \
  --catalog ./eval_out/run1/questions_catalog.csv \
  --rq_specs ./specs/rq_specs.json \
  --coding_spec ./specs/stance_coding.json \
  --out ./eval_out/run1

synthetic-respondent-eval code \
  --predictions ./data/preds.csv \
  --coding_spec ./specs/stance_coding.json \
  --llm gemini \
  --llm_cache ./eval_out/llm_cache.jsonl \
  --out ./eval_out/run1

synthetic-respondent-eval lock \
  --predictions ./data/preds.csv \
  --profile ./data/profile.csv \
  --catalog ./eval_out/run1/questions_catalog.csv \
  --rq_specs ./specs/rq_specs.json \
  --coding_spec ./specs/stance_coding.json \
  --coded_labels ./eval_out/run1/coded_labels.csv \
  --resamples 500 \
  --seed 0 \
  --out ./eval_out/run1
```

When scoring another synthetic arm on the same study, reuse the frozen human
codes with `--human_codes ./eval_out/run1/00_locked_specs/frozen_human_codes.csv`.

### Phase 3: Zero-Shot Forecaster Baseline (Optional)

`forecast` prompts an LLM for aggregate option shares per RQ target with no
personas (`K=20` samples at temperature `1.0` by default) and grades them
against the same human conclusions and frozen ceilings. Correlation checks and
multi-select means are marked `not_scorable`.

```bash
synthetic-respondent-eval forecast \
  --predictions ./data/preds.csv \
  --profile ./data/profile.csv \
  --catalog ./eval_out/run1/questions_catalog.csv \
  --rq_specs ./specs/rq_specs.json \
  --coding_spec ./specs/stance_coding.json \
  --coded_labels ./eval_out/run1/coded_labels.csv \
  --llm gemini \
  --samples 20 \
  --out ./eval_out/run1
```

### Phase 4: Score and Status

`score` refuses to run if specs differ from `spec_lock` unless `--allow_unlocked`
is passed (which writes `NOT PRE-REGISTERED` on line 1 of `scorecard.md`).
Check progress anytime with `status`:

```bash
synthetic-respondent-eval score \
  --predictions ./data/preds.csv \
  --profile ./data/profile.csv \
  --catalog ./eval_out/run1/questions_catalog.csv \
  --rq_specs ./specs/rq_specs.json \
  --coding_spec ./specs/stance_coding.json \
  --coded_labels ./eval_out/run1/coded_labels.csv \
  --forecast_dir ./eval_out/run1 \
  --min_personas 8 \
  --resamples 500 \
  --seed 0 \
  --out ./eval_out/run1

synthetic-respondent-eval status --out ./eval_out/run1
```

## Decision Parity and Ceiling

Each check returns `TRUE`, `FALSE`, or `INCONCLUSIVE`. An RQ is `CONCLUSIVE`
when its human verdict is `TRUE` or `FALSE` given `min_checks_pass`.
Inconclusive human RQs are excluded from `raw_parity` and counted separately.
`lock` computes each RQ's `ceiling` as the share of `B=500` human bootstrap
resamples that match the full human panel, and `score` reports
`normalized_parity = raw_parity / mean_human_ceiling` and
`stakes_weighted_parity` (`p0_high=9`, `p1_medium=3`, `p2_low=1`).

## References

- [Schemas, Catalog Roles, and Hypothesis Check DSL](references/schemas_and_check_dsl.md)
- [Output CSV and Metric Dictionary](references/output_csv_dictionary.md)
