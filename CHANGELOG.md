# Changelog

## 1.0.0

Initial public release of `synthetic-respondent-eval`, a standalone Python
package (`numpy`, `pandas`, `scipy`; `pyarrow` optional) specified by `SPEC.md`.

### Highlights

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
- Runnable synthetic example data and an offline demo backend under `examples/`.
