# Synthetic Respondent Eval

Offline Bring-Your-Own-Predictions (BYOP) Python evaluation suite and
LLM-agnostic agent skill for benchmarking synthetic survey respondents,
digital twins, and AI personas against matched human survey and interview
ground truth.

> **Disclaimer:** This is not an officially supported Google product.
> Eligibility for the
> [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
> is determined by the
> [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## What It Measures (Six-Metric Scorecard)

1. **Crowd Fidelity (`crowd_fidelity_fixed_ref`)**: Marginals recovery calibrated
   between a uniform random clicker (`0%`) and a same-$N$ human reference panel
   (`100%`).
2. **Persona Lift (`persona_lift`)**: Individual prediction accuracy over the
   study's leave-one-out human crowd modal/median answer (in percentage points).
3. **Spread Fidelity (`spread_fidelity_fixed_ref`)**: Miller-Madow response
   entropy recovery calibrated between single-option mode collapse (`0%`) and
   real human spread (`100%`).
4. **Relationship Fidelity (`relationship_fidelity_incl_collapsed`)**: Recovery
   of the empirical inter-item Pearson correlation matrix across Likert items,
   including zero-variance collapsed pairs.
5. **Open-Ended Agreement (`cohens_kappa`)**: Side-blind, chance-corrected
   Cohen's kappa on coded open-ended responses.
6. **Decision Parity (`rq_match_rate` vs. `mean_human_ceiling`)**: Share of
   pre-registered research hypotheses (`rq_specs.json`) on which the synthetic
   panel agrees with the human panel, reported alongside the human bootstrap
   ceiling and zero-shot baseline.

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
# 1. Propose an initial 5-role question catalog
synthetic-respondent-eval \
  --predictions_parquet=./data/all_predictions.parquet \
  --profile_csv=./data/consolidated_data.csv \
  --output_dir=./eval_out/catalog_draft \
  --analyses=catalog

# 2. Run the human ground-truth self-check and lock specs
synthetic-respondent-eval \
  --predictions_parquet=./data/all_predictions.parquet \
  --profile_csv=./data/consolidated_data.csv \
  --questions_catalog_csv=./specs/questions_catalog.csv \
  --rq_specs_json=./specs/rq_specs.json \
  --output_dir=./eval_out/rq_self_check \
  --ledger_jsonl=./eval_out/eval_run_ledger.jsonl \
  --analyses=catalog,rq \
  --rq_self_check=true

# 3. Score synthetic respondent predictions offline
synthetic-respondent-eval \
  --predictions_parquet=./data/all_predictions.parquet \
  --profile_csv=./data/consolidated_data.csv \
  --questions_catalog_csv=./specs/questions_catalog.csv \
  --rq_specs_json=./specs/rq_specs.json \
  --human_ceiling_ref_csv=./eval_out/rq_self_check/rq_level/rq_level_rqs_self_check.csv \
  --output_dir=./eval_out/main \
  --ledger_jsonl=./eval_out/eval_run_ledger.jsonl

# 4. Run validity extensions (inter-item structure, PPI++, Likert bias)
synthetic-respondent-validity \
  --predictions_parquet=./data/all_predictions.parquet \
  --profile_csv=./data/consolidated_data.csv \
  --questions_catalog_csv=./specs/questions_catalog.csv \
  --structure_reference_csv=./data/full_panel_reference.csv \
  --output_dir=./eval_out/main/validity_extensions

# 5. Compare two or more arms with paired bootstrap and McNemar tests
synthetic-respondent-compare \
  --run_dirs=./eval_out/no_info,./eval_out/grounded \
  --labels=no_info,grounded \
  --output_dir=./eval_out/paired_comparison
```

## Agent Skill

This repository includes an LLM-agnostic agent skill in
[`skills/synthetic-respondent-eval/SKILL.md`](skills/synthetic-respondent-eval/SKILL.md)
with reference guides for input/output schemas, the 10-check hypothesis DSL,
zero-shot forecasting, and side-blind open-ended stance coding:

- [`skills/synthetic-respondent-eval/SKILL.md`](skills/synthetic-respondent-eval/SKILL.md)
- [`skills/synthetic-respondent-eval/references/schemas_and_check_dsl.md`](skills/synthetic-respondent-eval/references/schemas_and_check_dsl.md)
- [`skills/synthetic-respondent-eval/references/output_csv_dictionary.md`](skills/synthetic-respondent-eval/references/output_csv_dictionary.md)

## Running Tests

```bash
python3 -m unittest discover -s tests -p "*_test.py"
```

## License

Apache 2.0. See [LICENSE](LICENSE).
