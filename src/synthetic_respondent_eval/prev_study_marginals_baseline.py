# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Non-LLM "previous-study marginals" baseline for held-out closed items (#22).

Answers the question: how much of the twin's accuracy could a lookup table
built from the persona's *earlier* answers have achieved, with no LLM?

For each held-out (persona, closed item) the baseline predicts from data that
precedes the target study for that persona (per-persona chronological rule by
default; `all_other` uses every other study, i.e. exactly the context of the
leave-one-study-out (`loso`) split and of the deprecated `study` split):

  Tier A (`match_persona` / `match_population`): find same-type items in an
    earlier study whose question stem (token Jaccard) and option set (token
    Jaccard of normalized option labels) are similar (blended score >= 0.6).
    Use the persona's own answer to the best such item, mapped onto the target
    scale/options; otherwise the population marginal of that item (all other
    personas' answers), mapped the same way.
  Tier B (Likert only, `persona_likert_mean` / `population_likert_mean`): the
    persona's mean normalized position over earlier Likert answers, rescaled
    to the target scale; falls back to the population's mean position.
  Tier C (categorical / multi-select, `persona_option_affinity` /
    `population_option_affinity`): target options whose label resembles an
    option the persona chose earlier (token Jaccard >= 0.5); otherwise the
    target option chosen most often (exact label) by other personas in other
    studies. Abstains (`abstain`) if nothing overlaps.

A "filled" variant replaces abstentions by the same-study leave-one-out
population baseline from `baseline_skill_metrics`.

Population fallbacks use other personas' answers from studies other than the
target study regardless of date: they carry no information about the target
persona's held-out answers, matching how the LOO population baseline uses
other personas' same-study answers.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import json
import re
import types
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics as bsm
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import item_accuracy_metrics
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import scale_value_parser

LIKERT = bsm.LIKERT
CATEGORICAL = bsm.CATEGORICAL
MULTI_SELECT = bsm.MULTI_SELECT
CLOSED_TYPES = bsm.CLOSED_TYPES

SOURCE_MATCH_PERSONA = "match_persona"
SOURCE_MATCH_POPULATION = "match_population"
SOURCE_PERSONA_LIKERT = "persona_likert_mean"
SOURCE_POPULATION_LIKERT = "population_likert_mean"
SOURCE_PERSONA_AFFINITY = "persona_option_affinity"
SOURCE_POPULATION_AFFINITY = "population_option_affinity"
SOURCE_ABSTAIN = "abstain"

MATCH_THRESHOLD = 0.6
AFFINITY_THRESHOLD = 0.5

# precedes(user_id, context_study_id, target_study_id) -> bool
PrecedesFn = Callable[[str, str, str], bool]

_STEM_RE = re.compile(r'The question was:\s*"(.*?)"', re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from have how i in is it its me my"
    " of on or our so that the their them this to was we what when which who"
    " why will with you your yes no".split()
)


def _tokens(text: str) -> frozenset[str]:
  return frozenset(
      t
      for t in _TOKEN_RE.findall((text or "").lower())
      if len(t) > 1 and t not in _STOPWORDS
  )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
  if not a and not b:
    return 0.0
  return len(a & b) / len(a | b)


def question_stem(description: str) -> str:
  m = _STEM_RE.search(description or "")
  return m.group(1) if m else (description or "")


def _norm_option(opt: str) -> str:
  return discrete_option_matcher.strip_option_prefix(str(opt)).strip().lower()


@dataclasses.dataclass(frozen=True)
class QuestionInfo:
  """Static features of one (study, description) question."""

  study_id: str
  description: str
  question_type: str
  options: tuple[str, ...]
  stem_tokens: frozenset[str]
  option_tokens: frozenset[str]
  option_token_sets: tuple[frozenset[str], ...]
  scale: tuple[float, float]


def question_info(
    study_id: str,
    description: str,
    question_type: str,
    fallback_options: Optional[Any] = None,
) -> QuestionInfo:
  """Builds a `QuestionInfo` descriptor for a survey question."""
  opts = tuple(
      discrete_option_matcher.extract_discrete_options(
          description, fallback_options=fallback_options
      )
  )
  opt_sets = tuple(_tokens(_norm_option(o)) for o in opts)
  return QuestionInfo(
      study_id=study_id,
      description=description,
      question_type=question_type,
      options=opts,
      stem_tokens=_tokens(question_stem(description)),
      option_tokens=frozenset().union(*opt_sets) if opt_sets else frozenset(),
      option_token_sets=opt_sets,
      scale=scale_value_parser.get_scale_range_for_item(
          description, opts or None
      ),
  )


def match_score(target: QuestionInfo, cand: QuestionInfo) -> float:
  """Blended stem / option-set similarity in [0, 1]."""
  stem = _jaccard(target.stem_tokens, cand.stem_tokens)
  if not target.option_tokens or not cand.option_tokens:
    return stem
  return 0.5 * stem + 0.5 * _jaccard(target.option_tokens, cand.option_tokens)


def classify_record_type(data_type: str, description: str, point: str) -> str:
  qt = question_type_classifier.infer_question_type(
      types.SimpleNamespace(
          data_type=data_type, data_description=description, data_point=point
      )
  )
  return getattr(qt, "value", str(qt))


# ----------------------------------------------------------------------------
# Answer normalization / mapping.


def _likert_position(point: str, info: QuestionInfo) -> Optional[float]:
  v = scale_value_parser.parse_scale_value(point, info.description)
  lo, hi = info.scale
  if v is None or hi <= lo:
    return None
  return float(min(1.0, max(0.0, (float(v) - lo) / (hi - lo))))


def _position_to_target(pos: float, target: QuestionInfo) -> float:
  lo, hi = target.scale
  return float(round(lo + pos * (hi - lo)))


def _chosen_options(point: str, info: QuestionInfo) -> list[str]:
  """Option labels chosen in a categorical / multi-select answer."""
  if info.question_type == MULTI_SELECT:
    chosen = item_accuracy_metrics.normalize_option_set(
        point, all_options=list(info.options) or None
    )
    return sorted(c for c in chosen if c)
  p = str(point or "").strip()
  return [p] if p else []


def _map_option(label: str, target: QuestionInfo) -> Optional[str]:
  if not target.options:
    return None
  idx = discrete_option_matcher.match_option_raw_index(label, target.options)
  if idx is not None:
    return target.options[idx]
  toks = _tokens(_norm_option(label))
  best, best_j = None, 0.0
  for opt, ot in zip(target.options, target.option_token_sets):
    j = _jaccard(toks, ot)
    if j > best_j:
      best, best_j = opt, j
  return best if best_j >= 0.8 else None


def _format_choice(labels: Sequence[str], target: QuestionInfo) -> str:
  if target.question_type == MULTI_SELECT:
    return "; ".join(labels)
  return labels[0]


@dataclasses.dataclass(frozen=True)
class Prediction:
  text: Optional[str]
  numeric: Optional[float]
  source: str


_ABSTAIN = Prediction(None, None, SOURCE_ABSTAIN)


def _likert_prediction(pos: float, target: QuestionInfo, source: str):
  v = _position_to_target(pos, target)
  return Prediction(str(v), v, source)


# ----------------------------------------------------------------------------
# Index over all closed answers.


@dataclasses.dataclass
class _Answer:
  study_id: str
  qkey: str
  point: str


class PrevStudyIndex:
  """Precomputed lookups over the full records table."""

  def __init__(self, records: pd.DataFrame):
    """Args: records with user_id, study_id, data_type, data_description, data_point."""
    recs = records.dropna(subset=["data_point"]).copy()
    recs["data_point"] = recs["data_point"].astype(str)
    recs = recs[recs["data_point"].str.strip() != ""]
    recs["question_key"] = (
        recs["study_id"].astype(str)
        + "||"
        + recs["data_description"].astype(str)
    )
    self.questions: dict[str, QuestionInfo] = {}
    first = recs.drop_duplicates("question_key")
    for row in first.itertuples(index=False):
      qt = classify_record_type(
          str(row.data_type), str(row.data_description), str(row.data_point)
      )
      if qt in CLOSED_TYPES:
        fb_opts = getattr(row, "options", None)
        if fb_opts is None:
          fb_opts = getattr(row, "Options", None)
        self.questions[row.question_key] = question_info(
            str(row.study_id),
            str(row.data_description),
            qt,
            fallback_options=fb_opts,
        )
    recs = recs[recs["question_key"].isin(self.questions)]
    self.by_user: dict[str, list[_Answer]] = collections.defaultdict(list)
    self.answers: dict[tuple[str, str], str] = {}
    self.by_question: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for row in recs.itertuples(index=False):
      uid, qk = str(row.user_id), row.question_key
      self.by_user[uid].append(_Answer(str(row.study_id), qk, row.data_point))
      self.answers[(uid, qk)] = row.data_point
      self.by_question[qk][uid] = row.data_point
    self.by_type: dict[str, list[str]] = collections.defaultdict(list)
    for qk, info in self.questions.items():
      self.by_type[info.question_type].append(qk)
    # Likert positions per (user, qkey) and population sums per study.
    self._lik_pos: dict[tuple[str, str], float] = {}
    self._lik_study_sum: dict[str, list[float]] = collections.defaultdict(
        lambda: [0.0, 0.0]
    )
    self._lik_user_study: dict[tuple[str, str], list[float]] = (
        collections.defaultdict(lambda: [0.0, 0.0])
    )
    # Exact chosen-label counts per study and per (user, study).
    self._choice_study: dict[str, collections.Counter[str]] = (
        collections.defaultdict(collections.Counter)
    )
    self._choice_user_study: dict[tuple[str, str], collections.Counter[str]] = (
        collections.defaultdict(collections.Counter)
    )
    for uid, answers in self.by_user.items():
      for a in answers:
        info = self.questions[a.qkey]
        if info.question_type == LIKERT:
          pos = _likert_position(a.point, info)
          if pos is None:
            continue
          self._lik_pos[(uid, a.qkey)] = pos
          for acc in (
              self._lik_study_sum[a.study_id],
              self._lik_user_study[(uid, a.study_id)],
          ):
            acc[0] += pos
            acc[1] += 1
        else:
          for lab in _chosen_options(a.point, info):
            n = _norm_option(lab)
            self._choice_study[a.study_id][n] += 1
            self._choice_user_study[(uid, a.study_id)][n] += 1
    self._match_cache: dict[str, list[tuple[float, str]]] = {}

  def target_info(
      self,
      study_id: str,
      description: str,
      qtype: str,
      fallback_options: Optional[Any] = None,
  ):
    """Returns cached or freshly parsed `QuestionInfo` for a target item."""
    qk = f"{study_id}||{description}"
    info = self.questions.get(qk)
    if (
        info is not None
        and info.question_type == qtype
        and (info.options or fallback_options is None)
    ):
      return info
    return question_info(
        study_id, description, qtype, fallback_options=fallback_options
    )

  def matches(self, target: QuestionInfo) -> list[tuple[float, str]]:
    """Same-type questions in other studies with score >= threshold."""
    key = f"{target.study_id}||{target.description}||{target.question_type}"
    if key not in self._match_cache:
      out = []
      for qk in self.by_type.get(target.question_type, ()):
        cand = self.questions[qk]
        if cand.study_id == target.study_id:
          continue
        s = match_score(target, cand)
        if s >= MATCH_THRESHOLD:
          out.append((s, qk))
      out.sort(key=lambda t: (-t[0], t[1]))
      self._match_cache[key] = out
    return self._match_cache[key]

  # -- Tier A ------------------------------------------------------------

  def _map_answer(
      self, point: str, src: QuestionInfo, target: QuestionInfo
  ) -> Optional[Prediction]:
    if target.question_type == LIKERT:
      pos = _likert_position(point, src)
      return None if pos is None else _likert_prediction(pos, target, "")
    mapped = []
    for lab in _chosen_options(point, src):
      m = _map_option(lab, target)
      if m is not None and m not in mapped:
        mapped.append(m)
    if not mapped:
      return None
    if target.question_type == CATEGORICAL:
      mapped = mapped[:1]
    return Prediction(_format_choice(mapped, target), None, "")

  def _population_marginal(
      self, user_id: str, src_qk: str, target: QuestionInfo
  ) -> Optional[Prediction]:
    src = self.questions[src_qk]
    others = {u: p for u, p in self.by_question[src_qk].items() if u != user_id}
    if not others:
      return None
    if target.question_type == LIKERT:
      pos = [self._lik_pos.get((u, src_qk)) for u in others]
      pos = [p for p in pos if p is not None]
      if not pos:
        return None
      return _likert_prediction(float(np.median(pos)), target, "")
    counts: collections.Counter[str] = collections.Counter()
    for p in others.values():
      for lab in _chosen_options(p, src):
        m = _map_option(lab, target)
        if m is not None:
          counts[m] += 1
    if not counts:
      return None
    ranked = sorted(counts, key=lambda k: (-counts[k], k))
    if target.question_type == CATEGORICAL:
      return Prediction(ranked[0], None, "")
    picks = [k for k in ranked if counts[k] >= 0.5 * len(others)] or ranked[:1]
    return Prediction(_format_choice(picks, target), None, "")

  # -- Main entry --------------------------------------------------------

  def predict(
      self,
      user_id: str,
      target: QuestionInfo,
      precedes: PrecedesFn,
  ) -> Prediction:
    tgt_study = target.study_id

    def ok(study: str) -> bool:
      return study != tgt_study and precedes(user_id, study, tgt_study)

    cands = [
        (s, qk)
        for s, qk in self.matches(target)
        if ok(self.questions[qk].study_id)
    ]
    for _, qk in cands:
      point = self.answers.get((user_id, qk))
      if point is None:
        continue
      p = self._map_answer(point, self.questions[qk], target)
      if p is not None:
        return dataclasses.replace(p, source=SOURCE_MATCH_PERSONA)
    for _, qk in cands:
      p = self._population_marginal(user_id, qk, target)
      if p is not None:
        return dataclasses.replace(p, source=SOURCE_MATCH_POPULATION)

    studies = {
        a.study_id for a in self.by_user.get(user_id, ()) if ok(a.study_id)
    }
    if target.question_type == LIKERT:
      s = n = 0.0
      for st in studies:
        acc = self._lik_user_study.get((user_id, st))
        if acc:
          s, n = s + acc[0], n + acc[1]
      if n:
        return _likert_prediction(s / n, target, SOURCE_PERSONA_LIKERT)
      s = n = 0.0
      for st, acc in self._lik_study_sum.items():
        if st == tgt_study:
          continue
        own = self._lik_user_study.get((user_id, st), [0.0, 0.0])
        s, n = s + acc[0] - own[0], n + acc[1] - own[1]
      if n:
        return _likert_prediction(s / n, target, SOURCE_POPULATION_LIKERT)
      return _ABSTAIN

    if not target.options:
      return _ABSTAIN
    chosen_sets = []
    for st in studies:
      for lab in self._choice_user_study.get((user_id, st), {}):
        chosen_sets.append(_tokens(lab))
    scored = []
    for opt, ot in zip(target.options, target.option_token_sets):
      best = max((_jaccard(ot, c) for c in chosen_sets), default=0.0)
      if best >= AFFINITY_THRESHOLD:
        scored.append((best, opt))
    if scored:
      scored.sort(key=lambda t: (-t[0], t[1]))
      picks = [o for _, o in scored]
      if target.question_type == CATEGORICAL:
        picks = picks[:1]
      return Prediction(
          _format_choice(picks, target), None, SOURCE_PERSONA_AFFINITY
      )
    counts = {}
    for opt in target.options:
      n_opt = _norm_option(opt)
      c = 0
      for st, ctr in self._choice_study.items():
        if st == tgt_study:
          continue
        c += ctr.get(n_opt, 0) - self._choice_user_study.get(
            (user_id, st), {}
        ).get(n_opt, 0)
      if c > 0:
        counts[opt] = c
    if counts:
      best = max(sorted(counts), key=lambda k: counts[k])
      return Prediction(best, None, SOURCE_POPULATION_AFFINITY)
    return _ABSTAIN


# ----------------------------------------------------------------------------
# Frame-level API.


def records_frame_from_consolidated_csv(df: pd.DataFrame) -> pd.DataFrame:
  """Maps the consolidated panel CSV columns to snake_case."""
  renamed = df.rename(
      columns={
          "User": "user_id",
          "Study id": "study_id",
          "Data type": "data_type",
          "Data description": "data_description",
          "Data point": "data_point",
          "Options": "options",
      }
  )
  cols = ["user_id", "study_id", "data_type", "data_description", "data_point"]
  if "options" in renamed.columns:
    cols.append("options")
  return renamed[cols]


def all_other_precedes(user_id: str, ctx: str, target: str) -> bool:
  del user_id
  return ctx != target


def prev_predictions(
    predictions: pd.DataFrame,
    index: PrevStudyIndex,
    precedes: PrecedesFn,
) -> pd.DataFrame:
  """One baseline prediction per unique (user_id, question_key) closed item."""
  frame = bsm.add_question_key(predictions)
  frame = frame[frame["question_type"].isin(CLOSED_TYPES)]
  uniq = frame.drop_duplicates(["user_id", "question_key"])
  rows = []
  for r in uniq.itertuples(index=False):
    fb_opts = getattr(r, "options", None)
    if fb_opts is None:
      fb_opts = getattr(r, "Options", None)
    target = index.target_info(
        str(r.study_id),
        str(r.data_description),
        str(r.question_type),
        fallback_options=fb_opts,
    )
    p = index.predict(str(r.user_id), target, precedes)
    rows.append({
        "user_id": r.user_id,
        "question_key": r.question_key,
        "prev_pred_text": p.text,
        "prev_pred_numeric": p.numeric,
        "prev_source": p.source,
    })
  return pd.DataFrame(
      rows,
      columns=[
          "user_id",
          "question_key",
          "prev_pred_text",
          "prev_pred_numeric",
          "prev_source",
      ],
  )


def score_prev_baseline(
    predictions: pd.DataFrame,
    prev: pd.DataFrame,
    score_fn: bsm.ScoreFn = bsm.default_score_fn,
) -> pd.DataFrame:
  """Row-level frame with acc_twin, acc_population, acc_prev, acc_prev_filled."""
  scored = bsm.score_with_baselines(predictions, score_fn=score_fn)
  scored = scored.merge(prev, on=["user_id", "question_key"], how="left")
  scored["prev_source"] = scored["prev_source"].fillna(SOURCE_ABSTAIN)

  def _score(row: pd.Series, text_col: str, num_col: str) -> Optional[float]:
    text = bsm._as_text(row[text_col])  # pylint: disable=protected-access
    num = bsm._as_float(row[num_col])  # pylint: disable=protected-access
    if not text and num is None:
      return None
    return score_fn(
        data_description=bsm._as_text(row["data_description"]),  # pylint: disable=protected-access
        data_type=bsm._as_text(row["data_type"]),  # pylint: disable=protected-access
        ground_truth_point=bsm._as_text(row["ground_truth_point"]),  # pylint: disable=protected-access
        ground_truth_numeric=bsm._as_float(row["ground_truth_numeric"]),  # pylint: disable=protected-access
        predicted_response_text=text,
        predicted_numeric=num,
    )

  cache: dict[tuple[str, str], Optional[float]] = {}
  acc_prev = []
  for _, row in scored.iterrows():
    k = (str(row["user_id"]), str(row["question_key"]))
    if k not in cache:
      cache[k] = (
          None
          if row["prev_source"] == SOURCE_ABSTAIN
          else _score(row, "prev_pred_text", "prev_pred_numeric")
      )
    acc_prev.append(cache[k])
  scored["acc_prev"] = pd.to_numeric(pd.Series(acc_prev, index=scored.index))
  scored["acc_prev_filled"] = scored["acc_prev"].where(
      scored["acc_prev"].notna(), scored["acc_population"]
  )
  return scored


def _cluster_diff_ci(
    df: pd.DataFrame,
    a: str,
    b: str,
    cfg: bsm.BootstrapConfig,
) -> tuple[float, float, float]:
  """Mean(a - b) over rows with persona-cluster percentile bootstrap CI."""
  d = df[[a, b, "user_id"]].dropna()
  if d.empty:
    return float("nan"), float("nan"), float("nan")
  diff = (d[a] - d[b]).to_numpy(dtype=float)
  g = d.groupby("user_id", sort=True)
  codes = g.ngroup().to_numpy()
  n_users = int(codes.max()) + 1
  sums = np.bincount(codes, weights=diff, minlength=n_users)
  cnts = np.bincount(codes, minlength=n_users).astype(float)
  est = float(sums.sum() / cnts.sum())
  rng = np.random.default_rng(cfg.seed)
  w = rng.multinomial(
      n_users, np.full(n_users, 1.0 / n_users), size=cfg.num_resamples
  )
  boot = (w @ sums) / np.maximum(w @ cnts, 1e-12)
  lo, hi = bootstrap_intervals.interval(
      boot, est, cfg.confidence, bootstrap_intervals.METHOD_PERCENTILE
  )
  return est, float(lo), float(hi)


def _skill(acc: float, base: float) -> float:
  if np.isnan(acc) or np.isnan(base) or base >= 1.0:
    return float("nan")
  return (acc - base) / (1.0 - base)


def summarize(
    scored: pd.DataFrame,
    group_cols: Iterable[str] = (),
    cfg: bsm.BootstrapConfig = bsm.BootstrapConfig(num_resamples=500),
) -> pd.DataFrame:
  """Coverage / accuracy / skill table, optionally per group."""
  group_cols = list(group_cols)
  groups = (
      scored.groupby(group_cols, sort=True) if group_cols else [((), scored)]
  )
  rows = []
  for key, g in groups:
    key = key if isinstance(key, tuple) else (key,)
    covered = g[g["acc_prev"].notna()]
    acc_twin = float(g["acc_twin"].mean())
    acc_pop = float(g["acc_population"].mean())
    acc_fill = float(g["acc_prev_filled"].mean())
    d_fill = _cluster_diff_ci(g, "acc_twin", "acc_prev_filled", cfg)
    d_cov = _cluster_diff_ci(covered, "acc_twin", "acc_prev", cfg)
    row = dict(zip(group_cols, key))
    row.update({
        "n_rows": len(g),
        "n_personas": g["user_id"].nunique(),
        "coverage": float(g["acc_prev"].notna().mean()) if len(g) else np.nan,
        "acc_twin": acc_twin,
        "acc_population": acc_pop,
        "acc_prev_covered": float(covered["acc_prev"].mean()),
        "acc_twin_covered": float(covered["acc_twin"].mean()),
        "acc_pop_covered": float(covered["acc_population"].mean()),
        "acc_prev_filled": acc_fill,
        "skill_twin_vs_pop": _skill(acc_twin, acc_pop),
        "skill_prev_filled_vs_pop": _skill(acc_fill, acc_pop),
        "twin_minus_prev_filled": d_fill[0],
        "twin_minus_prev_filled_lo": d_fill[1],
        "twin_minus_prev_filled_hi": d_fill[2],
        "twin_minus_prev_covered": d_cov[0],
        "twin_minus_prev_covered_lo": d_cov[1],
        "twin_minus_prev_covered_hi": d_cov[2],
    })
    rows.append(row)
  return pd.DataFrame(rows)


def report_tables(
    scored: pd.DataFrame,
    cfg: bsm.BootstrapConfig = bsm.BootstrapConfig(num_resamples=500),
) -> Mapping[str, pd.DataFrame]:
  return {
      "overall": summarize(scored, (), cfg),
      "by_question_type": summarize(scored, ["question_type"], cfg),
      "by_source": summarize(scored, ["prev_source"], cfg),
      "by_target_study": summarize(scored, ["study_id"], cfg),
      "by_type_source": summarize(
          scored, ["question_type", "prev_source"], cfg
      ),
  }


def format_markdown(tables: Mapping[str, pd.DataFrame], header: str) -> str:
  cols = [
      "n_rows",
      "coverage",
      "acc_twin",
      "acc_population",
      "acc_prev_filled",
      "skill_twin_vs_pop",
      "skill_prev_filled_vs_pop",
      "twin_minus_prev_filled",
      "twin_minus_prev_filled_lo",
      "twin_minus_prev_filled_hi",
      "acc_prev_covered",
      "acc_twin_covered",
      "twin_minus_prev_covered",
  ]
  out = [header, ""]
  for name, t in tables.items():
    out.append(f"## {name}\n")
    keys = [c for c in t.columns if c not in _METRIC_COLS]
    show = keys + [c for c in cols if c in t.columns]
    out.append("| " + " | ".join(show) + " |")
    out.append("|" + "---|" * len(show))
    for _, r in t.iterrows():
      cells = []
      for c in show:
        v = r[c]
        if isinstance(v, (float, np.floating)):
          cells.append("" if np.isnan(v) else f"{v:.3f}")
        else:
          cells.append(str(v))
      out.append("| " + " | ".join(cells) + " |")
    out.append("")
  return "\n".join(out)


_METRIC_COLS = frozenset({
    "n_rows",
    "n_personas",
    "coverage",
    "acc_twin",
    "acc_population",
    "acc_prev_covered",
    "acc_twin_covered",
    "acc_pop_covered",
    "acc_prev_filled",
    "skill_twin_vs_pop",
    "skill_prev_filled_vs_pop",
    "twin_minus_prev_filled",
    "twin_minus_prev_filled_lo",
    "twin_minus_prev_filled_hi",
    "twin_minus_prev_covered",
    "twin_minus_prev_covered_lo",
    "twin_minus_prev_covered_hi",
})


def to_json(tables: Mapping[str, pd.DataFrame]) -> str:
  return json.dumps(
      {
          k: json.loads(v.to_json(orient="records") or "[]")
          for k, v in tables.items()
      },
      indent=2,
  )
