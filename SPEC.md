# synthetic-respondent-eval v1 specification

This file is the contract for the implementation, the tests, and the red team.
When code and this file disagree, this file wins until it is changed on purpose.
Keep it short: one rule per bullet, with the reason when the rule is a
methodological guardrail.

## 0. Scope

v1 does five things well:

1.  Pre-registration hand-holding (catalog, spec checks, human self-check, spec
    lock, tamper-evident ledger, next-step guidance).
2.  Key metrics: crowd fidelity, persona lift, spread fidelity, relationship
    fidelity, open-ended agreement, decision parity.
3.  Side-blind open-ended (OE) coding with an LLM, plus agreement statistics.
4.  Decision parity: grading pre-registered research-question (RQ) checks on
    human and synthetic panels, with a bootstrap human ceiling.
5.  A zero-shot forecaster baseline that predicts aggregate answer shares
    without personas and is graded on the same RQs.

Non-goals for v1: survey weights (rejected with an error), PPI++, calibration,
subgroup slice reports, chronological split audits, multi-arm significance
testing, and scoring `numeric_continuous` items.

Dependencies: `numpy`, `pandas`, `scipy`; `pyarrow` only for Parquet input.
No other runtime dependency. LLM calls use the standard library.

## 1. Data model

### 1.1 Predictions table (long format, one row per respondent x item x draw)

| Column | Required | Meaning |
| :-- | :-- | :-- |
| `user_id` | yes | Respondent or persona id (the same id on human and synthetic side). |
| `study_id` | no (default `study_1`) | Survey or study id. |
| `question_id` | no | Stable item id. |
| `data_description` | yes | Question text, optionally prefixed `[single]`, `[multiple]`, `[open]`. |
| `options` | closed items | JSON list (or `;`, `\|` delimited) of answer options in display order. |
| `question_type` | no | `likert_ordinal`, `categorical_nominal`, `multi_select`, `numeric_continuous`, `open_ended_text`; inferred when absent (1.2). |
| `ground_truth_point` | yes | Human answer. Multi-select: `;`-delimited or JSON list. |
| `predicted_response_text` | yes | Synthetic answer in the same format; empty means missing. |
| `iteration_id` | no (default 1) | Monte Carlo draw index. |
| `is_dropped` | no | True when the synthetic answer failed; treated as missing (normalized tables carry this as `twin_missing`). |

-   Column aliases are accepted (for example `respondent_id`, `question_text`,
    `human_answer`, `twin_answer`); the loader maps them to canonical names.
-   Any column whose name contains "weight" (case and separators ignored) or
    equals `wt` or `pweight` raises `ValueError`, because every metric is
    unweighted and silently ignoring weights would misstate population
    estimates.
-   One synthetic answer per (user, item): keep the earliest draw whose
    synthetic answer is present; if every draw is missing keep the earliest draw
    with a missing synthetic answer. There is no pooled mode in v1, because
    scoring a hidden ensemble against single draws inflates accuracy and pooled
    draws break leave-one-out baselines and ceilings.
-   Truthy flags (`is_dropped`, `human_valid`, ...) accept booleans, 1/0,
    1.0/0.0, and the strings true/yes/y/t/x/selected/checked (true) or
    false/no/n/f/empty/nan/none/n/a/na/-/null (false) in any case; other values
    raise `ValueError`. Rows whose key
    fields are all empty (spreadsheet blank rows) are dropped. Missing values
    of any kind (None, NaN, pandas NA) are missing, but the literal strings
    "None", "N/A", "NA", and "null" are real answers.
-   Text inputs are read as UTF-8 with an optional byte-order mark.
-   The human panel never depends on synthetic failures: a missing synthetic
    answer removes the row from synthetic-side statistics only.

### 1.2 Question types, options, and answer parsing

-   Type inference: `[open]` prefix or no options -> `open_ended_text`;
    `[multiple]` -> `multi_select`; options that are all integers 3..11 long, or
    at least 3 ranked options with every non-unranked option containing an
    agreement / likelihood / satisfaction / frequency scale stem ->
    `likert_ordinal`; otherwise `categorical_nominal`.
-   Option list: the `options` column wins; otherwise options listed inline in
    the question text (bullets, `[a; b; c]`, or `- Options: a, b, c`).
-   Single answer to option index: exact match, then case-insensitive match,
    then 1-based integer index. No fuzzy or prefix matching; anything else is
    invalid (missing). Reason: fuzzy matching silently changes answers.
-   Multi-select answer: split on `;` (or JSON list), match each part as above,
    ignore unmatched parts; empty text, or text with no matching part, is
    missing. Selecting nothing must be an explicit option such as "None of
    these", because an empty cell cannot be told apart from a failed answer.
-   Likert rank: 1-based position among the ranked options
    (`data.likert_ranks`), reversed when the list runs from a positive end
    ("Very satisfied", "Strongly agree") to a negative end, so a higher rank
    always means more positive. Likert value: rank rescaled to `[0, 1]`
    (`data.likert_values`). Options such as "Don't know", "Not sure", "Prefer
    not to say", "None", and "Other" are unranked: they count in shares but are
    left out of means, correlations, and distance-based accuracy (a row with an
    unranked answer on either side scores exact-match accuracy). Reason:
    treating "Don't know" as the top scale point corrupts means.

### 1.3 Human profile table (optional, for segment checks)

Long format with `User`, `Study id` (`Profile` for static attributes),
`Data description`, `Data point`. Used only to define respondent segments.

### 1.4 Question catalog (`questions_catalog.csv`)

Columns: `study_id`, `question_text`, `question_id` (optional),
`question_type`, `question_role`, `notes`. Roles:

| Role | Effect |
| :-- | :-- |
| `standard_target` | Scored in headline metrics. |
| `concept_or_ab_stimulus` | Scored in headline metrics. |
| `profile_duplicate_target` | Scored in a separate bucket, excluded from headline, because the persona already saw this answer in its profile. |
| `grounding_or_slicing_attribute` | Never scored; may define segments. |
| `exclude` | Never scored. |

Unknown roles raise `ValueError` in `check` and in any locked run, and fall
back to `standard_target` with a warning elsewhere. Two catalog rows for the
same item are an error, because a row order that decides the role would let an
edit change scoring without changing the lock hash.

### 1.5 RQ specs (`rq_specs.json`)

Root: `{"specs": [RQ, ...]}`. RQ fields: `study_id`, `rq_id`,
`research_question`, `stakes` (`p0_high`=9, `p1_medium`=3, `p2_low`=1),
`min_checks_pass` (default: all checks), `checks` (list).

Stat objects: option share `{"item": ref, "options": [..]}` (for multi-select
items, the fraction of respondents who chose at least one listed option);
Likert mean `{"item": ref, "mean": true}` as the mean Likert rank (1..R, so a
threshold of 3.99 on a five-point item means "above 4"); correlation
`{"corr": {"item_x": ref, "item_y": ref, "method": "pearson"|"spearman"}}`.
Segments: `{"item": attribute_ref, "group_a": [..], "group_b": [..]}`.
Item refs resolve by exact `question_id`, exact text, then unique prefix;
ambiguous refs are errors.

Ten check types, each returning `TRUE`, `FALSE`, or `INCONCLUSIVE`:

| Type | Fields | TRUE when | INCONCLUSIVE when |
| :-- | :-- | :-- | :-- |
| `threshold` | `stat`, `op`, `threshold`, opt. `segment` | `stat op threshold`; with `segment`, the statistic is `stat\|A - stat\|B` | stat undefined |
| `order` | `stat_a`, `stat_b` | `stat_a > stat_b` | equal or undefined |
| `top_k` | `item`, `k`, opt. `target_option`, `exclude_options` | every rank-`k` tie-break passes (target option in top `k`, or untargeted top-`k` set equals human top-`k` set); `k` is capped at the number of eligible options | tie-breaks at rank `k` disagree (or human tie at `k`) |
| `top_k_overlap` | `item`, `k`, opt. `min_overlap` | every rank-`k` tie-break has overlap >= `min_overlap` (`FALSE` if every tie-break has overlap < `min_overlap`); `k` and `min_overlap` are capped at `min(k, #eligible options)` | tie-breaks at rank `k` disagree, or a human self-tie leaves the overlap undecided |
| `rank_corr` | `item`, opt. `min_tau` (0.6) | Kendall tau between panel option shares >= `min_tau` | a panel puts all mass on one option |
| `segment_order` | `stat`, `segment` | `stat\|A > stat\|B` | equal, undefined, or an empty segment |
| `diff_threshold` | `threshold`, (`stat_a`,`stat_b`) or (`stat`,`segment`), opt. `op` (`>=`) | `diff op threshold` (default `>=`) | undefined |
| `in_band` | `stat`, `band` [lo, hi] or `tolerance` | stat inside band (tolerance: within `tolerance` of the human stat) | undefined |
| `cross_item_rank_corr` | `stats` (>= 3), opt. `min_tau` | Kendall tau of the stats against human ordering >= `min_tau` | fewer than 3 defined stats |
| `diff_of_diffs` | `stat_a`, `stat_b`, `segment` or (`stat_c`,`stat_d`), opt. `threshold`, opt. `op` (`>=`) | `diff_of_diffs op threshold` (sign match when no threshold) | undefined |

Checks that compare against "the human panel" (untargeted `top_k`,
`top_k_overlap`, `rank_corr`, `cross_item_rank_corr`, `in_band` with tolerance)
are evaluated on the human panel as TRUE by construction.

### 1.6 OE coding spec (`stance_coding.json`) and coded labels

-   `{"rqs": [{"study_id", "rq_id", "research_question", "linked_items": [refs],
    "variables": [{"name", "coding_question", "categories", "multi"}]}]}`.
-   `name` matches `[a-z0-9_]+`. `categories` has >= 2 entries and must include
    `"Not expressed"`, because silence is not disagreement and forcing a stance
    biases agreement.
-   `coding_question` must be neutral: no expected direction, no majority
    claims, no mention of twins, personas, or AI. `check` flags violations.
-   `coded_labels.csv` columns: `study_id`, `rq_id`, `user_id`,
    `coded_variable`, `human_label`, `twin_label`, `human_valid`, `twin_valid`,
    `options_json`, `iteration_id`. Multi labels are `;`-delimited. The loader
    also accepts a layout where the human code is in `ground_truth_point`, the
    synthetic code in `predicted_response_text`, and the categories in
    `data_description`.
-   Coded variables join decision parity as closed items with description
    `"[single] Coded label <study_id>/<rq_id>/<name>."` (`[multiple]` when
    `multi`), referable in RQ specs as `coded:<study_id>:<rq_id>:<name>`.

## 2. Pre-registration hand-holding

Commands, in the order a researcher runs them:

1.  `catalog`: proposes `questions_catalog.csv` from the data without computing
    any synthetic result. Ledger event `catalog_draft`.
2.  `check`: validates catalog, RQ specs, and coding spec against the data and
    prints a checklist with errors, warnings, and the next command. Errors:
    unknown or ambiguous item refs, items without options, unknown roles or
    check types, coding categories without `Not expressed`, segment checks
    without a profile table. Warnings: non-neutral coding questions, RQs whose
    human panel has fewer than `min_personas` (default 8) respondents, items
    answered by fewer than 5 humans. Exit code 1 on any error.
3.  `lock`: runs decision parity with the human panel as its own synthetic
    panel (every conclusive check must match), computes and freezes per-RQ
    human ceilings, and writes `00_locked_specs/` with copies of the catalog,
    RQ specs, coding spec, and frozen human codes plus their SHA-256 hashes.
    Ledger event `spec_lock`. Fails if any check errors on human data.
4.  `score` (and `forecast`): refuse to run when the current specs differ from
    the last `spec_lock`, unless `--allow_unlocked`, in which case the
    scorecard says "NOT PRE-REGISTERED" in its first line. Ledger event
    `eval_run` with the predictions hash.
5.  `status`: reads the ledger and output folder, prints which steps are done,
    whether specs changed since the lock, and the next command.

Hashes use canonical JSON (sorted keys, no whitespace) for JSON files and
normalized CSV (sorted columns and rows, UTF-8) of the raw table as read, before
any role or value coercion, so formatting-only edits do not break a lock but
any content edit does. Frozen human codes are hashed on their human columns
only (study, RQ, user, variable, human label, human validity), so every arm can
reuse them. The lock covers the catalog, RQ specs, coding spec, frozen human
codes, and frozen ceilings.

Ledger: append-only JSONL. Each line has `event`, `timestamp_utc`,
`tool_version`, the relevant hashes, and `prev_line_sha256`. The lock folder
keeps a copy of its `spec_lock` ledger line (`lock_entry.json`) and prints a
short `lock_id` (SHA-256 of that line) for researchers to record outside the
tool, for example in a pre-registration document.

`prereg.verify_lock` is the single check used by `score`, `forecast`, and
`status`. It reports a problem when: the ledger chain is broken; the last
`spec_lock` line differs from `lock_entry.json`; `hashes.json` differs from the
hashes in that line; any copy in `00_locked_specs/` (including
`frozen_ceilings.json`) no longer matches `hashes.json`; the current inputs
differ from the lock; a `spec_lock` follows an `eval_run` (a re-lock after
seeing results, allowed only with `--allow_relock` and then reported as not
pre-registered); or an `eval_run` recorded in a run manifest is missing from
the ledger (truncation or rollback). The ledger is tamper-evident, not
tamper-proof: someone who rewrites every artifact consistently can forge a
history, which is why the `lock_id` should also live outside the tool.

Guardrails the tool enforces or prints (with reasons):

-   Never change thresholds, `min_checks_pass`, stakes, or checks after seeing
    synthetic results, because a rule fitted to the outcome is no longer a test.
-   Never code human and synthetic answers side by side, because judges drift
    toward agreement when they see both.
-   Use one frozen human ceiling and one set of frozen human codes for every
    compared arm, because different denominators make arms incomparable.
-   Report studies with fewer than 8 respondents separately, because their
    verdicts flip under resampling.
-   Never embed results from an unlocked run (`--allow_unlocked` or
    `--allow_relock`) in a pre-registered scorecard; `score` labels the whole
    scorecard as not pre-registered when any input run was unlocked.

## 3. Key metrics

All metrics use the headline item set (catalog roles `standard_target` and
`concept_or_ab_stimulus`); `profile_duplicate_target` items get the same
metrics in a separate bucket. Closed types are `likert_ordinal`,
`categorical_nominal`, and `multi_select`; multi-select items are included in
every pooled closed-item metric.

### 3.1 Per-row accuracy

-   Likert: `1 - |t - h| / (R - 1)` on ranks over the `R` ranked options
    (`1 - |v_t - v_h|`); rows with an unranked option on either side score exact
    match (`1` if `t == h` else `0`).
-   Categorical: `1` if `t == h` else `0`.
-   Multi-select: Hamming accuracy `1 - |t xor h| / K`. Jaccard
    `|t and h| / |t or h|` (1 when both empty) is reported as a secondary
    column, because Hamming is inflated by the many unselected options.

### 3.2 Persona lift

-   Leave-one-out (LOO) crowd guess for row (u, item), from the other human
    answers to the item: Likert lower median over ranked values (modal fallback
    when fewer than half of the others are ranked); categorical mode (ties broken
    by option order); multi-select options chosen by more than half.
-   `persona_lift` = mean over rows of (synthetic accuracy - LOO crowd accuracy),
    pooled over closed rows and per type, on the 0..1 scale (formatted in
    percentage points in `scorecard.md`).
-   `shuffled_persona_accuracy`: exact expected accuracy under uniform
    permutations of synthetic answers across users within each item;
    `persona_lift_vs_shuffled` = synthetic accuracy minus shuffled accuracy.
    Reason: separates persona signal from item-level bias.

### 3.3 Crowd fidelity

-   Per item, human distribution `P_h` (full human panel, or a fixed reference
    panel when given) and synthetic distribution `P_t`.
-   Similarity: Likert `1 - W1 / (K - 1)` on indices; categorical `1 - TVD`;
    multi-select `1 - mean_j |rate_t,j - rate_h,j|`.
-   Anchors per item: `F_uni` = similarity of a know-nothing panel (single
    answer: uniform over options; multi-select: every option at the human mean
    selection rate across options, so it knows how many options people pick
    but not which). `F_ceil` = mean similarity between two independent panels
    of size n drawn from `P_h` (multinomial for single answer, independent
    Bernoulli per option for multi-select), over `B_ceil` = 200 seeded draws,
    where n = number of synthetic answers to the item. Reason: the observed
    human panel is itself a sample, so a perfect synthetic panel would only
    reach the similarity of two same-size human samples. Ceilings are computed
    once at full sample size and held fixed across bootstrap resamples.
-   `crowd_fidelity = (mean F_t - mean F_uni) / (mean F_ceil - mean F_uni)` over
    items (ratio of means, never mean of ratios, because flat human
    distributions make per-item ratios explode).

### 3.4 Spread fidelity

-   Spread `S(P)`: Miller-Madow corrected entropy normalized by `ln K` (not
    clipped, so the correction never pins values at a boundary); multi-select: mean over options of corrected binary entropy
    normalized by `ln 2`.
-   Spread error `e(P) = |S(P) - S(P_h)|`. Collapse anchor `e_col = S(P_h)`
    (all mass on one option). Ceiling `e_ceil` = mean `|S(a) - S(b)|` over the
    same `B_ceil` pairs of independent size-n draws used for `F_ceil`.
-   `spread_fidelity = (mean e_col - mean e_t) / (mean e_col - mean e_ceil)`.

### 3.5 Relationship fidelity

-   Likert items of one study, respondents answering both items of a pair on
    both sides, at least 5 such respondents.
-   `r_h`, `r_t`: Pearson correlation of `[0, 1]` values per item pair.
-   Pairs with zero human variance are dropped. Pairs with zero synthetic
    variance keep `r_t = 0` in the headline variant
    (`relationship_fidelity_incl_collapsed`), because dropping them rewards
    collapsed panels; the variant that drops them is reported as secondary.
-   `relationship_fidelity = corr(r_t, r_h) / ceiling`, ceiling = mean
    `corr(r_hb, r_h)` over `B_ceil` same-size human resamples. Needs >= 3 pairs.
    When the ceiling is below 0.2, the estimate and CI are NaN (N counts stay
    reported), because below that threshold the human pairs cannot separate a
    good panel from noise.

### 3.6 Uncertainty

-   Persona-cluster bootstrap: resample `user_id`s with replacement (within
    study), `B` = 500 by default, seeded; recompute each metric fully per
    resample, including leave-one-out crowd guesses (a guess frozen at full
    sample makes intervals too narrow when top options are close); report the
    normal interval `estimate +/- 1.96 * bootstrap_se` as `ci_low`, `ci_high`,
    clipped to `[0, 1]` for `[0, 1]`-bounded accuracy metrics (`twin_accuracy`,
    `loo_crowd_accuracy`, `shuffled_persona_accuracy`, `jaccard`, and their
    zero-shot rows; not lifts or fidelity ratios), where `bootstrap_se` is the
    SD of the finite resamples, and `bootstrap_bias` is
    `mean(resamples) - estimate`. The CI describes sampling variability at this
    panel size, not a 95% interval for the population value.
-   Results must not depend on labels or order: bootstrap draws assign
    multiplicities to respondents in a canonical order (sorted by their full
    answer signature with options in sorted order, then id; item ties are broken
    by content only, never item names), and ceiling draws use a random stream
    seeded from the item's content (options in sorted order, human counts, n)
    and the run seed, never from study or item names or their sort order.
-   Fidelity metrics skip items with fewer than 5 synthetic answers. Items are
    never dropped for having a small anchor gap, because flat human
    distributions are exactly where mode collapse shows. Instead, a pooled
    ratio is NaN when its denominator (mean `F_ceil - F_uni`, or mean
    `e_col - e_ceil`) is below 0.02, because then the anchors cannot separate a
    good panel from a know-nothing one. `n_items_uninformative` reports how many
    included items have an individual gap below 0.02, as a diagnostic.
-   Likert items that have unranked options use `1 - TVD` instead of `W1` for
    crowd-fidelity similarity, so where "Don't know" is listed cannot act as a
    scale distance.
-   Fidelity estimates at `n ≈ 30` are finite-sample biased (good panels read
    low, collapsed panels read less negative), which is why `bootstrap_bias`
    and the bias flag exist: when `|bootstrap_bias| > bootstrap_se`, the
    scorecard marks the row with `(bias)` and warns to compare arms on the same
    panel rather than reading the level.
-   Every metric row reports `estimate`, `ci_low`, `ci_high`, `bootstrap_se`,
    `bootstrap_bias`, `n_items`, `n_rows`, `n_personas`,
    `n_items_uninformative`, and `n_boot_nonfinite`; when fewer than 20
    bootstrap resamples are finite, `bootstrap_se`, `bootstrap_bias`, `ci_low`,
    and `ci_high` are `NaN` (and the bias flag does not fire), and when more
    than 5% of bootstrap resamples are non-finite, `ci_low` and `ci_high` are
    `NaN`.

### 3.7 Zero-shot comparison

-   Individual-level zero-shot predictions (same table format, no persona
    information) give `*_zero_shot` rows and `<metric>_lift_over_zero_shot`
    rows (`twin_accuracy_lift_over_zero_shot`, `persona_lift_over_zero_shot`,
    `crowd_fidelity_lift_over_zero_shot`, `spread_fidelity_lift_over_zero_shot`)
    with paired persona-cluster CIs. Lifts use only rows valid in both arms
    (and items present in both for fidelity), so a lift can differ from
    `twin - zero_shot` as printed when arm coverage differs.
-   Forecaster output (section 6) gives forecast crowd fidelity (over
    forecast-target items with everyone population only; no CI, since there are
    no respondent-level synthetic rows) and forecast decision parity next to
    the synthetic panel's numbers.

## 4. Open-ended coding

-   For each coding variable and user, the human text and the synthetic text are
    the user's answers to the variable's linked items (joined with newlines).
-   Each text is coded alone. The prompt contains the research question, the
    coding question, the categories, and that one text; never the other side's
    text, never whether the author is human or synthetic.
-   Coder call: temperature 0, JSON output
    `{"label": str}` or `{"labels": [str]}` for multi, plus `"evidence"` (a
    short verbatim quote, empty for `Not expressed`). Labels must be categories;
    invalid output is retried twice with a short correction note appended to
    the prompt (so cached invalid answers are not replayed), then the code is
    invalid for that side. A backend error after its own retries also marks
    that side invalid and is counted; it never aborts the run.
-   The research question and coding question must not mention humans,
    people's side, twins, personas, synthetic or simulated respondents, AI,
    LLMs, or models; `check` flags them and `code` refuses to run, because the
    coder must not learn which side wrote a text.
-   Codes are cached by SHA-256 of (backend, model, prompt); human codes from one
    run can be frozen and reused for every arm (`--human_codes`).
-   Agreement per variable, over users with valid codes on both sides:
    `raw_agreement`; Cohen's kappa (single: categorical kappa; multi: binary
    kappa per category, averaged over categories with defined kappa);
    `kappa_excl_both_ne` drops pairs where both sides are `Not expressed`.
    Kappa is undefined (NaN) when chance agreement is 1 or there are fewer than
    5 pairs. Multi variables also report mean Jaccard.
-   Pooled rows: pair-weighted mean over variables with defined kappa (the
    excluded-both-NE variant weights by informative pairs).
-   Optional second coder: codes human texts again with another model and
    reports coder-vs-coder kappa.

## 5. Decision parity

-   Panels: human (`ground_truth_point`), synthetic (`predicted_response_text`),
    coded variables merged as closed items, forecaster samples (section 6).
-   Each check yields a conclusion per panel: `TRUE`, `FALSE`, or
    `INCONCLUSIVE` (undefined statistic, tie, or empty segment).
-   RQ verdict on a panel with `k = min_checks_pass` (default: all checks):
    `TRUE` if at least `k` checks are `TRUE`; `FALSE` if
    `#TRUE + #INCONCLUSIVE < k`; otherwise `INCONCLUSIVE`. The human RQ is
    `CONCLUSIVE` when its verdict is `TRUE` or `FALSE`; inconclusive RQs are
    excluded from parity and counted separately, because a panel cannot be
    graded against a result humans themselves did not reach.
-   A check matches when the human conclusion is conclusive and the other
    panel reaches the same conclusion (`in_band` with `tolerance`: the other
    statistic is within `tolerance` of the human statistic). An RQ passes when
    the human RQ is conclusive, the other panel's RQ verdict equals the human
    RQ verdict, and at least `min(k, c)` checks match, where `c` is the number
    of checks with a conclusive human result. Reasons: matching checks alone
    could pass an RQ with the opposite verdict when `k` is below the number of
    checks, and a check humans left undecided cannot be matched by anyone, so
    requiring it would make the RQ impossible to pass even for humans.
-   `raw_parity` = passing RQs / human-conclusive scored RQs.
    `stakes_weighted_parity` weights RQs by stakes (9 / 3 / 1).
-   Human ceiling per RQ: share of `B` = 500 respondent bootstrap resamples
    (same size, seeded) whose resampled human panel passes against the full
    human panel. NaN when the RQ is human-inconclusive or the study has 2 or
    fewer respondents.
-   `normalized_parity` = (passes / scored RQs) / mean ceiling, both computed
    over the human-conclusive RQs that have a defined ceiling.
-   Synthetic stability: `twin_boot_pass_rate` = share of `B` respondent
    bootstrap resamples of the synthetic panel that pass. Ceiling resamples
    sort respondents by human answers and profile only (then `user_id`) so
    ceilings stay invariant across synthetic arms and ID relabeling, whereas
    `twin_boot_pass_rate` also includes synthetic answers in the sort key so
    synthetic stability stays invariant under ID relabeling when humans tie.
-   `min_personas` (default 0 in `score`, 8 recommended): RQs whose smallest
    check involves fewer respondents are `not_scored` with a reason; for
    segment checks the count is the smaller of the two groups.
-   A frozen ceiling file from `lock` replaces per-arm ceilings.
-   Implementation must precompute per-item answer arrays once and apply
    bootstrap weights vectorized; target under 10 s for 50 RQs x 500 resamples
    x 30 respondents.

## 6. Zero-shot forecaster

-   No personas and no respondent data in the prompt (`prior_data = none`).
    Forecasting from earlier studies is out of scope for v1.
-   One prompt per RQ lists every target the RQ's checks read. A target is an
    (item, population) pair; population is everyone, or only respondents who
    gave one of the segment's `group_a` (or `group_b`) answers to the segment
    item, so segment checks get conditional distributions.
-   System prompt: an expert survey forecaster who gives calibrated estimates
    and remembers that respondents differ. User prompt sections: PANEL (the
    `--panel_description` text, default a generic survey panel), TARGET SURVEY
    (study name and design description from an optional study directory CSV,
    default `Survey study <id>.`), TASK, then one block per target: key,
    instruction (single answer: percentages summing to 100; multi-select:
    percentage selecting each option, need not sum to 100), population,
    question text, and the options verbatim.
-   Output JSON: target key -> list of `{"option": str, "percent": number}`.
    A sample is invalid when a target is missing, an option is unknown,
    duplicated, or missing, or a percent is outside [0, 100]. Single-answer
    percentages must sum to between 50 and 150 and are renormalized;
    multi-select percentages become independent rates.
-   `K` = 20 samples per RQ at temperature 1.0 by default. Invalid samples are
    dropped; an RQ with fewer than `K / 2` valid samples gets `status="error"`,
    prints a warning, and counts as not passing in raw and normalized parity;
    the run aborts when more than 5% of all samples are invalid.
-   Likert means on forecasts use the same mean Likert ranks as RQ mean statistics (section 1.5).
-   Per sample, each check is evaluated on the forecast distributions
    (`DistributionView`); the sample passes by the section 5 rule (verdict
    equals the human verdict and at least `min(k, c)` conclusive human checks
    match). Per RQ: `pass` is the pass of the modal conclusion tuple (if modal
    tuples tie and agree on pass, use that; if they disagree, `pass` is false
    and the forecast verdict is `INCONCLUSIVE`, matching per-check modal ties),
    `pass_rate` is the share of passing samples, `modal_share` is the mode's
    frequency, `mean_forecast_pass` grades the mean distribution, and
    `num_valid_samples` is reported.
-   Correlation checks, multi-select means, and multi-select option shares over
    multiple options cannot be computed from aggregate shares; those RQs are
    `not_scorable` with a reason.
-   Grading uses the same human conclusions and frozen ceilings as section 5.
    Summary: `raw_parity`, `normalized_parity`, `normalized_pass_rate`
    (mean `pass_rate` / mean ceiling), and `forecast_crowd_fidelity` (over
    forecast-target items with everyone population; the 5-answer rule does not
    apply because each scored RQ has at least `K / 2` valid samples).
-   Outputs: `prompts.jsonl`, `raw_forecasts.jsonl` (rq, sample index, parsed
    shares, error, prompt hash), `forecast_rqs.csv`, `forecast_checks.csv`,
    `forecast_summary.json`.

## 7. LLM backend

-   Interface: an object with `complete_json(prompt: str, *, system: str | None
    = None, sample: int = 0) -> dict`, constructed with model name and
    temperature. `sample` distinguishes independent draws of the same prompt
    (forecast samples); backends may ignore it, but caches must key on it.
-   Caches key on backend name, model, temperature, system prompt, prompt, and
    sample; wrapper backends expose the inner model and temperature.
-   Built-in backends: `gemini` (public REST API, key in `GEMINI_API_KEY`) and
    `openai` (chat completions, `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`).
-   Plug-in backends: `--llm package.module:factory`, where
    `factory(model=..., temperature=...)` returns the object. This is how users
    route calls to their own serving stack.
-   Up to 3 attempts with exponential backoff on network errors or invalid JSON.
-   Only `code` and `forecast` call an LLM. Every other command must work
    offline.

## 8. CLI

`synthetic-respondent-eval <command> [flags]`:

| Command | Purpose |
| :-- | :-- |
| `adapt` | Convert vendor or wide tables to the long predictions format. |
| `catalog` | Propose `questions_catalog.csv`. |
| `check` | Validate inputs and specs; print the pre-registration checklist. |
| `lock` | Human self-check, frozen ceilings and codes, spec lock. |
| `code` | Side-blind OE coding and agreement. |
| `forecast` | Zero-shot forecaster and its parity. |
| `score` | Key metrics, decision parity, scorecard. |
| `status` | Pre-registration state and next step. |

Common flags: `--predictions`, `--profile`, `--catalog`, `--rq_specs`,
`--coding_spec`, `--coded_labels`, `--out`, `--ledger` (default
`<out>/../ledger.jsonl`), `--seed` (0), `--resamples` (500),
`--min_personas`, `--llm`, `--model`, `--allow_unlocked`, `--allow_relock`.

## 9. Outputs of `score`

`scorecard.md` (first line states pre-registration status),
`metrics.csv` (one row per metric x question type x bucket),
`parity_rqs.csv`, `parity_checks.csv`, `coding_agreement.csv` (when coded
labels are given), `run_manifest.json` (hashes, flags, versions, counts).

## 10. Invariants every release must pass

-   Relabeling user ids, shuffling rows, or renaming studies consistently does
    not change any metric.
-   Same inputs and seed give byte-identical outputs.
-   Synthetic panel equal to the human panel: decision parity 100% on
    conclusive RQs, crowd and spread fidelity >= 100% whenever the pooled
    anchor gap is at least 0.02 (NaN otherwise), kappa 1 where defined.
-   Uniform random synthetic answers on a large panel: crowd fidelity within
    [-10%, 10%].
-   Synthetic panel collapsed on the human modal option: spread fidelity
    within [-10%, 10%].
-   Independent random OE codes: kappa within [-0.1, 0.1] on large samples.
-   Editing any locked file (content, not formatting) makes `score` refuse;
    deleting or editing a ledger line is reported by `status`.
-   Coding prompts never contain the other side's text or side labels.
-   Non-LLM commands make no network calls.

## 11. Externalization rules

-   No internal hostnames, links, ticket numbers, product or model code names,
    people, or real study names anywhere in the repository or commit messages.
-   Tests use synthetic data generated in code; no data files over 20 KB.
-   `tools/check_leaks.py` runs in CI and also scans the messages of commits
    that are not yet on the remote default branch; maintainers run extra
    private checks before pushing.
