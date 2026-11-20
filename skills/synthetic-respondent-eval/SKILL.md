---
name: synthetic-respondent-eval
description: >-
  Evaluates synthetic respondents, digital twins, AI personas, LLM respondents,
  synthetic panels, and silicon samples against human survey and interview ground
  truth across 6 dimensions: crowd fidelity, persona lift, spread fidelity,
  relationship fidelity, blind stance agreement, and decision parity.
  Use when:
  - Benchmarking synthetic panel, digital twin, or BYOP predictions against
    human survey or interview data.
  - Authoring question catalogs (`questions_catalog.csv`), hypothesis specs
    (`rq_specs.json`), or blind stance coding specs (`stance_coding.json`).
  - Running zero-shot baselines, direct forecasters, PPI++ validity reports,
    chronological split audits, or paired multi-arm comparisons.
  Don't use for:
  - Any task without synthetic or LLM predictions: never load for analysis of
    human-only survey data (descriptive statistics, cross-tabs), designing
    survey questions (use survey-design), or building live surveys (use
    qualtrics-survey).
metadata:
  icon: 🔬
---

# Synthetic Respondent and Digital Twin Evaluation

Evaluate whether synthetic respondents (digital twins, LLM personas, synthetic
panels, or silicon samples) reproduce human survey distributions, individual
respondent variation, qualitative stances, and research conclusions on held-out
studies.

The evaluation suite in the
[synthetic_respondent_eval package](../../src/synthetic_respondent_eval/)
accepts any Bring-Your-Own-Predictions (BYOP) table matching the standard schema
and scores it offline without re-running persona inference. Every valid
benchmark requires matched human ground-truth responses; never render a
pass/fail verdict on vendor or synthetic predictions that lack real human
answers.

## Six-Metric Baseline-to-Ceiling Scorecard

Report six metrics together. They are on different scales. Crowd, spread and
relationship fidelity are rescaled so that 0% is a named floor and 100% is a
same-size human reference; values below 0% or above 100% occur. Persona lift is
a difference in accuracy, in percentage points, with no computed ceiling.
Open-ended agreement is Cohen's kappa. Decision parity is `rq_match_rate`, the
share of decidable research questions on which the twin panel passes; report
`mean_human_ceiling` next to it and `zero_shot_rq_match_rate` as the baseline.

Dimension                    | Headline Metric                                            | Floor or baseline                                                 | Ceiling or reference                                                                                    | Primary Output File
:--------------------------- | :--------------------------------------------------------- | :---------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------ | :------------------
**1. Crowd Fidelity**        | `crowd_fidelity_fixed_ref` (`%` of achievable)             | Random uniform clicker ($F_{\text{uniform}}$)                     | Simulated same-n panel drawn from the reference distribution ($F_{\text{ref}}$)                         | `distribution_fidelity/distribution_fidelity_summary.csv`
**2. Persona Lift**          | `persona_lift` (`pp` over the leave-one-out crowd answer)  | Leave-one-out crowd answer: mode, or median for Likert (`0.0 pp`) | None computed                                                                                           | `baseline_skill_metrics.csv` (`segment == "all"`, `all_closed`)
**3. Spread Fidelity**       | `spread_fidelity_fixed_ref` (`%` of achievable)            | Mode collapse onto a single option ($E_{\text{collapse}}$)        | Spread gap between two simulated same-n panels drawn from the reference distribution ($E_{\text{ref}}$) | `distribution_fidelity/distribution_fidelity_summary.csv`
**4. Relationship Fidelity** | `relationship_fidelity_incl_collapsed` (`%` of real panel) | Independent noise or zero-variance collapse ($r = 0.0$)           | Same-$N$ human inter-item correlation matrix ($r_{\text{ref}}$)                                         | `validity_extensions/structure.csv`
**5. Open-Ended Agreement**  | `cohens_kappa` (blind-coded Cohen's $\kappa$)              | Chance stance agreement ($\kappa = 0.0$)                          | $\kappa = 1.0$ (mathematical maximum)                                                                   | `coded_stance_kappa_by_study.csv` (`coded_stance_kappa.csv`)
**6. Decision Parity**       | `rq_match_rate`, with `mean_human_ceiling` next to it      | 0 (no RQ passes); compare with `zero_shot_rq_match_rate`          | `mean_human_ceiling` (persona bootstrap, `--num_resamples`, default 500)                                | `rq_level/rq_level_summary.csv` (`study_id == "ALL"`)

Never report raw item accuracy (or compare accuracy only against uniform random
guessing) without the study's leave-one-out crowd baseline
(`population_baseline_accuracy`), and never cite `Crowd Fidelity` in isolation:
if every synthetic persona gives the exact same modal answer, `Crowd Fidelity`
can still be above 0% on a skewed item while `Spread Fidelity` collapses to `0%`
and `Persona Lift` is about `0 pp`. Read the
[Output CSV and Metric Dictionary](references/output_csv_dictionary.md) for the
columns behind each metric.

--------------------------------------------------------------------------------

## End-to-End 4-Phase Workflow

Execute evaluations in four sequential phases so that data hygiene, item
classification, and hypothesis locking happen before you score model
predictions.

```mermaid
flowchart TD
  P1["Phase 1: Ingest, Data Governance Gate, and Alignment Setup"]
  P2["Phase 2: Question Catalog and 5-Role Classification (questions_catalog.csv)"]
  P3["Phase 3: Hypothesis Specs (rq_specs.json), Blind Stance Coding (stance_coder), Human Self-Check (--rq_self_check), Stakes, and Pre-Scoring Spec Lock"]
  P4["Phase 4: Zero-Shot Baselines, Unified Offline Evaluation (evaluate_predictions), Validity Extensions (validity_extensions_report), and Paired Comparison"]
  P1 --> P2 --> P3 --> P4
```

### Phase 1: Ingest, Data Governance Gate, and Alignment Setup

1.  **Enforce the Output Directory Gate**:
    -   Never write evaluation outputs, prediction tables, or human respondent
        extracts inside a `.git` directory or tracked source repository.
    -   Direct `--output_dir` and `--ledger_jsonl` to an untracked local
        directory (for example `./eval_out/...`). `synthetic-respondent-eval`
        enforces `assert_safe_output_dir` on `--output_dir`; apply the same rule
        to `--ledger_jsonl` and the other CLIs.
2.  **Verify Survey Weight Policy**:
    -   The evaluator does not support survey weights in this version and stops
        with a `ValueError` if a catalog or input table has a weight column
        (names in the schema reference). Remove the column and say in the
        scorecard that results are unweighted.
3.  **Verify the Holdout Split Regime**:
    -   **Study Holdout (`--split_unit=loso`)**: Leave-one-study-out; the standard cross-study benchmark regime. Holds out one target study at a time while
        grounding each persona on other studies.
    -   **Chronological Holdout
        (`--split_unit=chronological --study_timeline_csv=...`)**: Forecaster
        regime. Restricts persona grounding strictly to studies whose fielding
        ended (`fielding_end` / `field_end_date`) before the target study's
        start date (`fielding_start` / `field_start_date`). Grounding a target
        study on any study fielded after it constitutes future temporal leakage
        and invalidates forecasting claims. Supply `study_timeline.csv` (columns
        in section 1C of the schema reference) and run `chronological_leakage_audit` (in
        `src/synthetic_respondent_eval/chronological_leakage_audit.py`), which
        writes `leakage_audit.json`. The
        audit raises on a violation, so also read `timeline_fully_confirmed` and
        `unconfirmed_studies`: shorthand timelines mark every date confirmed.
        The audit covers only predictions you generate from
        that split. For predictions supplied by someone else, record the holdout
        regime as stated by the supplier and unverified.
    -   **Within-Study Question Holdout (`--split_unit=question`)**: Diagnostic
        upper bound only. Always label question-split runs as an upper-bound
        diagnostic in scorecards because grounding includes the same
        respondent's sibling answers from the target study; never present
        question-split accuracy as expected accuracy on new unseen studies.
4.  **Format Predictions and Profile Records**:
    -   Prepare predictions as `all_predictions.parquet` or
        `iter_*/predictions.jsonl` and human profile records as
        `consolidated_data.csv`. Closed-ended questions can either embed answer
        choices in `data_description` (`... - Options: Opt A, Opt B` or
        `The answer options were: • Opt A • Opt B`) or provide a separate
        `options` / `Options` column. See
        [Schemas, Catalog Roles, and Hypothesis Check DSL](references/schemas_and_check_dsl.md)
        for canonical and BYOP shorthand column names and the `[single] ` /
        `[multiple] ` prefixes. Open-ended rows must carry
        `question_type = open_ended_text` in the predictions table. Without it
        they are scored as closed categorical items; the `[open] ` prefix and
        the catalog do not prevent this.

### Phase 2: Question Catalog and 5-Role Classification

Every unique `(study_id, data_description)` item must be classified into a
`questions_catalog.csv` table before scoring.

1.  **Auto-Propose or Supply `questions_catalog.csv`**:
    -   Run ``synthetic-respondent-eval`` once with `--analyses=catalog`, without
        `--questions_catalog_csv` and without `--ledger_jsonl`, to get a draft
        `questions_catalog.csv` and `00_locked_specs/` with no twin results
        computed (with the ledger flag this run adds a line and later honest
        runs show a spec count of 2). Then edit `question_role` only (and `role`
        to the same value if the file has both) and pass the file on every later
        run. An unknown role string is treated as `standard_target` and rows
        that do not match the predictions are ignored, so those items are
        scored, both without a message (matching rule in section 2 of the schema
        reference). After each run check that `n_headline_dropped_questions` in
        `evaluation_summary.json` and the item list in
        `distribution_fidelity_per_question.csv` match your catalog.
2.  **Audit the 5 Item Roles (`question_role`)**:
    -   `standard_target`: Standard held-out survey attitude, behavior, or
        preference item scored in headline metrics.
    -   `concept_or_ab_stimulus`: Reaction to a novel feature concept, pricing
        tier, or A/B stimulus introduced in the study
        (`is_concept_or_ab = True`). Scored in headline metrics and sliced
        separately in `slices/slice_concept_items.csv`.
    -   `profile_duplicate_target`: Any survey question whose answer is already
        present verbatim or near-verbatim in the persona's static onboarding
        profile or screener attributes (such as age bracket, country, subscriber
        tier, primary upload platform, or baseline satisfaction). **Keep
        `profile_duplicate_target` out of headline accuracy** because scoring
        items the persona already sees in its prompt measures prompt copying,
        not prediction. By default
        (`--headline_drop_roles=profile_duplicate_target`) the evaluator keeps
        these items out of the headline tables and scores them separately (files
        in section 1 of the output dictionary).
    -   `grounding_or_slicing_attribute`: Segmentation variable. The evaluator
        does not drop this role. If such an item appears as a prediction row and
        must not be scored, tag it `exclude` or add the role to
        `--headline_drop_roles`.
    -   `exclude`: Administrative metadata, timestamps, or attention checks
        excluded from all scoring.
3.  **Check the Question Types (`question_type` in the predictions table)**:
    -   Types are read from the predictions table; the catalog's `question_type`
        does not change scoring.
    -   `likert_ordinal`: Ordered rating scales (normalized to `[0, 1]` from the
        item's options).
    -   `categorical_nominal`: Unordered single-select choices.
    -   `multi_select`: Check-all-that-apply items (`[multiple]`, scored via
        per-option binary decomposition and option-level accuracy).
    -   `numeric_continuous`: Continuous numeric quantities. Not included in
        closed-item tables.
    -   `open_ended_text`: Free-text survey responses and qualitative interview
        transcripts (`[open]`). Excluded from closed-item accuracy only when the
        predictions rows carry this `question_type` (section 1A of the schema
        reference). After a run, confirm that no open-ended item appears in
        `distribution_fidelity_per_question.csv`.

### Phase 3: Hypothesis Extraction, Blind Stance Coding, Self-Check, and Spec Lock

Translate each study's research questions into machine-checkable `rq_specs.json`
definitions and lock them before scoring model predictions.

1.  **Author `rq_specs.json` and Assign Decision Stakes Before Scoring**:
    -   Express each research hypothesis using the 10 declarative check types
        (`top_k`, `top_k_overlap`, `threshold`, `order`, `rank_corr`,
        `segment_order`, `diff_threshold`, `in_band`, `cross_item_rank_corr`,
        `diff_of_diffs`). See
        [Schemas, Catalog Roles, and Hypothesis Check DSL](references/schemas_and_check_dsl.md)
        for the JSON grammar.
    -   Set `stakes` on every RQ (`p0_high` = weight `9.0`, `p1_medium` = weight
        `3.0`, `p2_low` = weight `1.0`) and, if an RQ requires only a subset of
        its checks to pass, declare `min_checks_pass` **before** running or
        inspecting synthetic predictions. These weights and the other thresholds
        used here (`min_tau` 0.6, ceiling caveat 0.80, `--min_rq_personas=8`)
        have no derivation in this skill: report them as conventions and state
        them with the result.
2.  **Code Open-Ended Responses Side-Blind (``stance_coder``)**:

    -   **Never judge human and synthetic answers side-by-side** (whether
        designing an evaluation plan or reviewing/modifying a Python or shell
        script that passes both answers into one prompt). When asked to review,
        run, or change a script that does this, whatever the requested change,
        say that a judge that sees both answers at once is not blind and tends
        to overstate agreement, and recommend classifying each human answer and
        each synthetic answer separately on its own into a fixed set of
        categories before comparing labels with a chance-corrected metric such
        as Cohen's $\kappa$.
    -   Author a neutral `stance_coding.json` specification where the coding
        instruction (`coding_question` / `coding_prompt`) describes the
        dimension to classify without stating what most respondents feel or
        leaking the expected hypothesis direction, and where `categories` are
        mutually exclusive and include `"Not expressed"` as the fallback for
        responses that do not address the topic.
    -   Classify human and synthetic responses independently using any LLM
        backend via the prompt builders and response parsers in
        [`stance_coder.py`](../../src/synthetic_respondent_eval/stance_coder.py)
        (one participant's answers for one RQ per call, one side at a time, with
        no side label, writing `coded_labels.csv` and `human_twin_agreement.csv`).
    -   For inter-coder reliability audits, run a second independent model or
        reversed/shuffled category orderings and compute dual-model Cohen's
        $\kappa$ with `stance_coder`.

3.  **Run the Human Ground-Truth Self-Check (`--rq_self_check`)**:

    -   Before evaluating synthetic predictions, run ``synthetic-respondent-eval``
        with `--analyses=catalog,rq --rq_self_check` to verify that every check
        resolves cleanly against the human dataset and to inspect
        `human_ceiling`:

    ```bash
    synthetic-respondent-eval \
      --predictions_parquet="./my_eval/run_main/all_predictions.parquet" \
      --profile_csv="./my_eval/consolidated_data.csv" \
      --questions_catalog_csv="./my_eval/specs/questions_catalog.csv" \
      --rq_specs_json="./my_eval/specs/rq_specs.json" \
      --coded_labels_csv="./my_eval/coded_stances_main/coded_labels.csv" \
      --output_dir="./my_eval/rq_self_check" \
      --ledger_jsonl="./my_eval/eval_run_ledger.jsonl" \
      --analyses=catalog,rq \
      --rq_self_check=true
    ```

    -   Omit the `*coded_labels*` flags, here and in Phase 4, when no open-ended
        RQ is scored; a path to a missing file is an error.
    -   Review `rq_level/rq_level_rqs_self_check.csv` and
        `rq_level/rq_level_checks_self_check.csv`. When a published finding does
        not hold on your cohort (`human_verdict` is `FALSE` in
        `rq_level_rqs_self_check.csv`), record the disagreement and that the
        cohort may not match the respondents behind the published finding, and
        score the twins against the cohort's data, not the published claim. A
        `pass` of `FALSE` or a `status` of `error` in the self-check means
        something else: the check does not resolve on the human data (tie,
        missing data, item not found). The run still exits 0, so look for these
        rows and fix or drop the check before any twin is scored ("Verdicts and
        the Pass Rule", schema reference).
4.  **Record the Pre-Scoring Spec Lock**:

    -   `evaluate_predictions` writes SHA-256 hashes of the catalog,
        `rq_specs.json` and the coded labels to
        `00_locked_specs/eval_manifest.json` and adds a line to
        `--ledger_jsonl`. This is a record, not a control: the run does not stop
        when a spec changed, and `stance_coding.json` and the scoring flags are
        not hashed.
    -   Keep one `--ledger_jsonl` file for the whole evaluation and never delete
        or replace it. Pass the same `--coded_labels_csv` to the self-check and
        to every scoring run, and only the self-check's human codes as
        `--human_coded_labels_ref_csv`; otherwise the hashes differ between
        them. Before reporting, open the ledger. For the arm used in the
        self-check, check on the lines with its `predictions_sha256` that every
        `spec_lock` and `eval_run` line carries the same `combined_spec_sha256`
        and that the first `spec_lock` line predates the first `eval_run` line.
        For every arm, check that `spec_versions_evaluated_on_predictions` is 1
        on its latest line and that its `rq_specs_sha256` and `catalog_sha256`
        equal those of a `spec_lock` line that predates its first `eval_run`
        line. `locked_before_predictions: true` alone is not evidence (section 1
        of the output dictionary says why). A count above 1 means the specs,
        catalog or coded labels differ between lines for the same predictions:
        report that state as 'specs changed after results' unless every change
        predates the first `eval_run` line.
    -   **Never modify `rq_specs.json` for an evaluation after seeing model
        predictions or RQ results.** The same applies to `question_role` in the
        catalog, `stance_coding.json`, and the flags `--min_rq_personas`,
        `--conclusive_threshold`, `--headline_drop_roles`, `--iteration_policy`,
        `--iteration_ids`. Specifically, once results are observed, refuse
        requests to lower or adjust a `threshold` / `value`, add or relax
        `min_checks_pass`, drop a failing check, or downgrade `stakes`. A pass
        rule edited after results are seen is fitted to those results: decision
        parity is biased, upward when the edit rescues a failure, and the result
        no longer counts as a test.
    -   When a synthetic arm narrowly misses a threshold or passes only $K$ of
        $M$ checks on a multi-check RQ, leave `rq_specs.json` and the headline
        scorecard verdict unchanged; offer to report the near-miss or the number
        of checks that held, with the twin and human values, next to the locked
        scorecard. A revised rule applies only to studies whose predictions and
        results have not been seen.

### Phase 4: Baselines, Unified Evaluation, Validity Extensions, and Multi-Arm Comparison

1.  **Generate Zero-Shot Baselines**:

    -   **Zero-Shot Respondent Baseline (`no_info`)**: Generate an ungrounded `no_info` persona arm with your LLM runner (or provide a
        baseline prediction parquet via `--zero_shot_run_dir` /
        `--zero_shot_predictions_parquet`). If `--coded_labels_csv` is used for
        open-ended RQs, you **must** also run ``stance_coder`` with the exact
        same `stance_coding.json` spec on the `no_info` predictions and pass
        `--zero_shot_coded_labels_csv`. Never count `INCONCLUSIVE` uncoded
        zero-shot open-ended RQs as wins for the grounded arm.
    -   **Zero-Shot Direct Hypothesis Forecaster
        (`direct_decision_forecaster.py`)**: Optional baseline (`prior_data="none"`)
        where any LLM predicts aggregate panel option shares directly from the
        questionnaire without simulating individual personas. Use the prompt
        builders, aggregators, and graders in
        [`direct_decision_forecaster.py`](../../src/synthetic_respondent_eval/direct_decision_forecaster.py)
        with your preferred LLM API client.

2.  **Run Unified Offline Evaluation (``synthetic-respondent-eval``)**:

    -   Without a `full_panel_reference.csv` (section 1D of the schema
        reference), omit `--distribution_reference_csv` and
        `--structure_reference_csv`: the `_fixed_ref` rows are then not written,
        so report `crowd_fidelity` and `spread_fidelity` (within-cohort
        reference) and say that relationship fidelity was not produced.
    -   Score your primary synthetic respondent arm with fixed-reference human
        distributions and frozen human ceiling references:

    ```bash
    synthetic-respondent-eval \
      --predictions_parquet="./my_eval/run_main/all_predictions.parquet" \
      --profile_csv="./my_eval/consolidated_data.csv" \
      --questions_catalog_csv="./my_eval/specs/questions_catalog.csv" \
      --rq_specs_json="./my_eval/specs/rq_specs.json" \
      --coded_labels_csv="./my_eval/coded_stances_main/coded_labels.csv" \
      --zero_shot_predictions_parquet="./my_eval/run_no_info/all_predictions.parquet" \
      --zero_shot_coded_labels_csv="./my_eval/coded_stances_no_info/coded_labels.csv" \
      --human_ceiling_ref_csv="./my_eval/rq_self_check/rq_level/rq_level_rqs_self_check.csv" \
      --human_coded_labels_ref_csv="./my_eval/coded_stances_main/coded_labels.csv" \
      --distribution_reference_csv="./my_eval/full_panel_reference.csv" \
      --output_dir="./my_eval/eval_main" \
      --ledger_jsonl="./my_eval/eval_run_ledger.jsonl" \
      --min_rq_personas=8 \
      --conclusive_threshold=0.0 \
      --iteration_policy=first
    ```

3.  **Run Validity Extensions (``synthetic-respondent-validity``)**:

    -   Compute inter-item relationship structure (`relationship_fidelity` and
        `relationship_fidelity_incl_collapsed`), realized `PPI++` effective
        human sample size multiplier (`ppi.csv`), Likert scale bias and
        calibration, and subgroup hierarchy recovery:

    ```bash
    synthetic-respondent-validity \
      --predictions_parquet="./my_eval/run_main/all_predictions.parquet" \
      --profile_csv="./my_eval/consolidated_data.csv" \
      --questions_catalog_csv="./my_eval/specs/questions_catalog.csv" \
      --structure_reference_csv="./my_eval/full_panel_reference.csv" \
      --output_dir="./my_eval/eval_main/validity_extensions"
    ```

4.  **Run Paired Multi-Arm Comparison (``synthetic-respondent-compare``)**:

    -   Do not claim that one arm beats another without a paired test. Run
        ``synthetic-respondent-compare`` on the ``synthetic-respondent-eval`` output
        directories of each arm (one `--output_dir` per arm, same specs and
        flags; the first directory is the reference). Name one primary
        item-level metric and, with more than two arms, one primary comparison
        before running: the `p_boot` values are not adjusted across metrics or
        arms. Never report only the arm or metric that came out best. Read the
        RQ-level McNemar test as descriptive, and do not read a non-significant
        result as evidence of no difference; section 4 of the output dictionary
        says why. None of the intervals covers new studies.

    ```bash
    synthetic-respondent-compare \
      --run_dirs="./my_eval/eval_no_info,./my_eval/eval_loso,./my_eval/eval_chrono" \
      --labels="no_info,loso,chronological" \
      --output_dir="./my_eval/paired_comparison"
    ```

--------------------------------------------------------------------------------

## Methodological Guardrails and Failure Modes

1.  **Freeze One Shared Cohort Human Ceiling Across All Arms
    (`--human_ceiling_ref_csv`)**:
    -   `human_ceiling` is a persona bootstrap of the human rows only
        (definition under `mean_human_ceiling` in the output dictionary). It
        differs between arms when the persona set differs or the human open-ends
        were re-coded, so compute it once in the self-check run and pass that
        file as `--human_ceiling_ref_csv` (and `--human_coded_labels_ref_csv`)
        to every arm. Headline `rq_match_rate` with `mean_human_ceiling` next to
        it. `normalized_parity` (`rq_match_rate / mean_human_ceiling`) divides a
        point-estimate match rate by a bootstrap reproducibility rate, so it can
        exceed 100%; treat it, `stakes_weighted_parity` and
        `normalized_boot_pass` as secondary columns.
2.  **Use Direct Point-Estimate Grading (`--conclusive_threshold=0.0`)**:
    -   Keep `--conclusive_threshold=0.0` (the default): checks grade on the
        point estimate. Some check types have no human verdict, and an RQ pass
        is not the same as equal verdicts when `min_checks_pass` is below the
        number of checks: compare `human_verdict` and `twin_verdict` directly
        for those RQs. RQs with `human_ceiling < 0.80` carry
        `sampling_risk_caveat = LOW_SAMPLE_STABILITY`; there is no
        stability-restricted match rate. See "Verdicts and the Pass Rule" in the
        schema reference.
3.  **Keep Collapsed Item Pairs in Relationship Structure
    (`relationship_fidelity_incl_collapsed`)**:
    -   When an ungrounded (`no_info`) or low-temperature twin gives the exact
        same answer for every persona on an item, its correlation with other
        items is undefined and `relationship_fidelity` drops those pairs, so a
        collapsed arm is scored on fewer pairs than a grounded arm. Report
        `relationship_fidelity_incl_collapsed` together with
        `relationship_fidelity`, `n_reference_pairs` and
        `n_reference_pairs_incl_collapsed`, state how many pairs were imputed,
        and pass `--structure_common_pairs_with` to compare arms on the same
        pairs. Details are in section 3A of the output dictionary.
4.  **Never Compare Multi-Iteration Ensembles Against Single-Draw Arms
    (`--iteration_policy=first`)**:
    -   Default `--iteration_policy=first` filters predictions to the lowest
        iteration index (lowest `iteration_id` present) so every arm represents
        a single synthetic panel draw. Averaging across multiple simulated draws
        (`--iteration_policy=pooled`, tagged `ensemble_pooled_<K>`) divides the
        draw-to-draw part of the variance by about $K$, so compare arms only
        under the same `--iteration_policy`.
5.  **Separate Small-Sample Interview Cohorts from Survey Headlines
    (`--min_rq_personas`)**:
    -   `--min_rq_personas` defaults to `0` in the CLI. This skill uses 8 as a
        working cut-off, not a validated one: pass `--min_rq_personas=8`
        explicitly for quantitative survey headlines so small qualitative
        cohorts (for example 4 to 7 interview participants) are not pooled into
        headline survey percentages, and state the cut-off with the result.
        Score small interview studies in a separate directional IDI table (with
        `--min_rq_personas=4`) next to the survey headline.

--------------------------------------------------------------------------------

## Reference Documentation

-   [Schemas, Catalog Roles, and Hypothesis Check DSL](references/schemas_and_check_dsl.md):
    Input table schemas (`all_predictions.parquet`, `consolidated_data.csv`,
    `questions_catalog.csv`), the 10-check `rq_specs.json` grammar, and
    `stance_coding.json` rules.
-   [Output CSV and Metric Dictionary](references/output_csv_dictionary.md):
    Output layout of ``synthetic-respondent-eval`` and the columns behind the six
    scorecard metrics, the validity report and the paired comparison.

## Contributions

To contribute or modify this skill or its references, follow the
[contribution guidelines](../../CONTRIBUTING.md) before making changes.
