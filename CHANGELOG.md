# Changelog

## 1.0.0

A complete rewrite. The package is smaller, depends only on numpy, pandas, and
scipy (pyarrow optional), and is specified by `SPEC.md`.

### Added

- `synthetic-respondent-eval` CLI with `adapt`, `catalog`, `check`, `lock`,
  `code`, `forecast`, `score`, and `status` commands.
- Pre-registration hand-holding: spec checks, a human self-check, frozen
  ceilings and human codes, spec hashes, and a tamper-evident run ledger that
  one lock can share across several arms.
- Key metrics with persona-cluster bootstrap intervals: twin accuracy, persona
  lift, crowd fidelity, spread fidelity, relationship fidelity, and zero-shot
  lifts on paired rows. Every row reports its bootstrap SE and bias, and the
  scorecard flags metrics whose finite-sample bias exceeds one SE.
- Decision parity with three-state verdicts, order-free tie rules, and human
  ceilings that depend only on human answers.
- Side-blind open-ended coding with Cohen's kappa; backend errors are recorded
  per text instead of aborting the run.
- Zero-shot forecaster: direct forecasts of answer shares, graded on the same
  research questions, with forecast crowd fidelity.
- Runnable example data and an offline demo backend under `examples/`.

### Removed

- Modules and features outside the core workflow, including PPI-style
  estimators, Likert calibration, slice reports, ICC, previous-study baselines,
  chronological audits, and multi-arm comparison reports.
- The absl and matplotlib dependencies.

## 0.1.0

Initial release.
