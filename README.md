# Synthetic Respondent Eval

Offline evaluation suite for benchmarking synthetic survey respondents and
digital twins against matched human survey and interview ground truth.

> **Disclaimer:** This is not an officially supported Google product.
> Eligibility for the
> [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
> is determined by the
> [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## What It Does

1. **Pre-registration hand-holding**: Proposes a 5-role question catalog,
   validates specs, runs a human self-check, locks spec hashes, and logs runs
   in a tamper-evident SHA-256 ledger.
2. **Six key metrics**: Computes crowd fidelity, persona lift, spread fidelity,
   relationship fidelity, open-ended agreement, and decision parity with
   persona-cluster bootstrap intervals and a finite-sample bias flag.
3. **Side-blind open-ended coding**: Codes human and synthetic open-ended
   answers separately with an LLM and reports Cohen's kappa.
4. **Decision parity**: Grades pre-registered research-question (RQ) checks on
   human and synthetic panels alongside a bootstrap human ceiling.
5. **Zero-shot forecaster**: Predicts aggregate option shares without personas
   and grades them on the same RQs.

## Installation

This package is not on PyPI. Install from GitHub or a local checkout:

```bash
pip install git+https://github.com/google/synthetic-respondent-eval
pip install -e ".[dev]"       # local editable install with pytest and ruff
pip install -e ".[parquet]"   # optional Parquet input support
```

## Quick Start

The quickstart uses `examples/`, which is included in a git checkout (not in
the installed wheel). Write outputs to a git-ignored directory such as
`./eval_out`. The example below uses `examples.offline_llm:make_backend` as a
deterministic stand-in for `--llm gemini`.

<!-- quickstart:start -->
```bash
PYTHONPATH=. synthetic-respondent-eval check \
  --predictions examples/predictions.csv --profile examples/profile.csv \
  --catalog examples/questions_catalog.csv --rq_specs examples/rq_specs.json \
  --coding_spec examples/stance_coding.json --out ./eval_out/run1

PYTHONPATH=. synthetic-respondent-eval code \
  --predictions examples/predictions.csv --coding_spec examples/stance_coding.json \
  --llm examples.offline_llm:make_backend --out ./eval_out/run1

PYTHONPATH=. synthetic-respondent-eval lock \
  --predictions examples/predictions.csv --profile examples/profile.csv \
  --catalog examples/questions_catalog.csv --rq_specs examples/rq_specs.json \
  --coding_spec examples/stance_coding.json --coded_labels ./eval_out/run1/coded_labels.csv \
  --out ./eval_out/run1

PYTHONPATH=. synthetic-respondent-eval forecast \
  --predictions examples/predictions.csv --profile examples/profile.csv \
  --catalog examples/questions_catalog.csv --rq_specs examples/rq_specs.json \
  --coding_spec examples/stance_coding.json --coded_labels ./eval_out/run1/coded_labels.csv \
  --llm examples.offline_llm:make_backend --out ./eval_out/forecast

# For a second arm, reuse frozen human codes via: code --human_codes ./eval_out/run1/00_locked_specs/frozen_human_codes.csv
PYTHONPATH=. synthetic-respondent-eval score \
  --predictions examples/predictions.csv --profile examples/profile.csv \
  --catalog examples/questions_catalog.csv --rq_specs examples/rq_specs.json \
  --coding_spec examples/stance_coding.json --coded_labels ./eval_out/run1/coded_labels.csv \
  --forecast_dir ./eval_out/forecast --out ./eval_out/run1

PYTHONPATH=. synthetic-respondent-eval status --out ./eval_out/run1
```
<!-- quickstart:end -->

## Scorecard

`score` writes `scorecard.md` (first line: `Pre-registered: yes` or
`NOT PRE-REGISTERED`) and `metrics.csv`, which report `crowd_fidelity`,
`persona_lift`, `spread_fidelity`, `relationship_fidelity_incl_collapsed`,
`cohens_kappa`, and `raw_parity` / `normalized_parity` next to the human
bootstrap ceiling (plus `forecast_*` rows when `--forecast_dir` is passed).
It also writes `parity_rqs.csv`, `parity_checks.csv`, `coding_agreement.csv`
(when `--coded_labels` is passed), and `run_manifest.json` (hashes, flags,
counts, and ledger head).

## Custom LLM Serving

`code` and `forecast` accept `--llm package.module:factory`:

```python
from synthetic_respondent_eval.llm import FunctionBackend

def make_backend(model=None, temperature=0.0):
  def call_model(prompt: str, system: str | None = None) -> dict:
    # Call your model endpoint here and return a parsed JSON dict.
    return {"label": "Not expressed", "evidence": ""}
  return FunctionBackend(call_model, name="custom", model=model or "default")
```

## Data and Privacy

Outputs contain respondent-level data and coded quotes. Write `--out` and
`--ledger` outside version control (for example `./eval_out`, which is
git-ignored). Only `code` and `forecast` make network calls; they send
question and answer text to the configured `--llm` provider.

## Agent Skill

- [`skills/synthetic-respondent-eval/SKILL.md`](skills/synthetic-respondent-eval/SKILL.md)
- [`skills/synthetic-respondent-eval/references/schemas_and_check_dsl.md`](skills/synthetic-respondent-eval/references/schemas_and_check_dsl.md)
- [`skills/synthetic-respondent-eval/references/output_csv_dictionary.md`](skills/synthetic-respondent-eval/references/output_csv_dictionary.md)

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

Apache 2.0. See [LICENSE](LICENSE).
