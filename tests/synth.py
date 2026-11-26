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
"""Deterministic synthetic survey data for tests (no real data, ever).

`make_study` builds one study with Likert, categorical, multi-select, and
open-ended items, a profile attribute for segments, RQ specs covering all ten
check types, and a coding spec. Human answers come from a latent trait so items
correlate; the synthetic panel is derived from humans by `twin` mode.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

LIKERT = ["Very dissatisfied", "Dissatisfied", "Neutral", "Satisfied", "Very satisfied"]
PLANS = ["Free", "Basic", "Pro"]
FEATURES = ["Search", "Upload", "Analytics", "Comments"]
REGIONS = ["North", "South"]
STANCES = ["Positive", "Negative", "Not expressed"]

Q_SAT = "[single] How satisfied are you with the editor?"
Q_EASE = "[single] How satisfied are you with the upload flow?"
Q_HELP = "[single] How satisfied are you with the help center?"
Q_PLAN = "[single] Which plan do you use?"
Q_FEAT = "[multiple] Which features do you use?"
Q_WHY = "[open] What do you think about the editor?"
Q_REGION = "Region"

TEXTS = {
    "Positive": ["I love the editor, it saves me time.", "Great tool, really fast."],
    "Negative": ["I hate how slow the editor is.", "It keeps crashing, frustrating."],
    "Not expressed": ["I mostly upload on weekends.", ""],
}


def _human_answers(rng: np.random.Generator, n: int) -> dict[str, list]:
  trait = rng.normal(size=n)
  region = rng.choice(REGIONS, size=n, p=[0.5, 0.5])
  shift = np.where(region == "North", 0.6, -0.2)

  def likert(loading: float, noise: float) -> list[str]:
    z = loading * trait + shift + rng.normal(scale=noise, size=n)
    idx = np.clip(np.digitize(z, [-1.2, -0.4, 0.4, 1.2]), 0, 4)
    return [LIKERT[i] for i in idx]

  plan = [PLANS[i] for i in rng.choice(3, size=n, p=[0.55, 0.3, 0.15])]
  feats = []
  for t in trait:
    p = np.array([0.8, 0.6, 0.25 + 0.15 * (t > 0), 0.35])
    chosen = [f for f, pi in zip(FEATURES, p, strict=False) if rng.random() < pi]
    feats.append("; ".join(chosen))
  stance = np.where(trait > 0.3, "Positive", np.where(trait < -0.3, "Negative", "Not expressed"))
  why = [TEXTS[s][rng.integers(2)] for s in stance]
  return {"region": list(region), Q_SAT: likert(1.0, 0.5), Q_EASE: likert(0.8, 0.6),
          Q_HELP: likert(0.3, 0.9), Q_PLAN: plan, Q_FEAT: feats, Q_WHY: why,
          "stance": list(stance)}


OPTIONS = {Q_SAT: LIKERT, Q_EASE: LIKERT, Q_HELP: LIKERT, Q_PLAN: PLANS, Q_FEAT: FEATURES}


def _twin_answer(rng, q: str, human: str, mode: str, noise: float, modal: str) -> str:
  if q == Q_WHY:
    return human if mode == "perfect" or rng.random() > noise else TEXTS["Not expressed"][0]
  opts = OPTIONS[q]
  if mode == "perfect":
    return human
  if mode == "collapsed":
    return modal
  if mode == "uniform" or (mode == "noisy" and rng.random() < noise):
    if q == Q_FEAT:
      return "; ".join(f for f in opts if rng.random() < 0.5)
    return opts[rng.integers(len(opts))]
  return human


def make_study(*, seed: int = 0, n_users: int = 40, study_id: str = "s1", twin: str = "noisy",
               noise: float = 0.3, missing_share: float = 0.0, iterations: int = 1
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Returns (predictions, profile) for one study.

  twin: "perfect", "noisy", "uniform", or "collapsed". `missing_share` drops
  that share of synthetic answers (is_dropped=True). `iterations` > 1 adds
  extra draws with fresh noise.
  """
  rng = np.random.default_rng(seed)
  users = [f"u{i:03d}" for i in range(n_users)]
  h = _human_answers(rng, n_users)
  rows = []
  for it in range(1, iterations + 1):
    for q in [Q_SAT, Q_EASE, Q_HELP, Q_PLAN, Q_FEAT, Q_WHY]:
      answers = h[q]
      modal = max(set(answers), key=answers.count) if q != Q_FEAT else answers[0]
      for u, a in zip(users, answers, strict=False):
        t = _twin_answer(rng, q, a, twin, noise, modal)
        dropped = bool(rng.random() < missing_share)
        rows.append({
            "user_id": u, "study_id": study_id, "data_description": q,
            "options": json.dumps(OPTIONS.get(q, [])), "ground_truth_point": a,
            "predicted_response_text": "" if dropped else t, "iteration_id": it,
            "is_dropped": dropped,
        })
  preds = pd.DataFrame(rows)
  profile = pd.DataFrame({"User": users, "Study id": "Profile", "Data description": Q_REGION,
                          "Data point": h["region"]})
  return preds, profile


def rq_specs(study_id: str = "s1") -> dict:
  """RQ specs exercising all ten check types plus a coded variable."""
  seg = {"item": Q_REGION, "study_id": "Profile", "group_a": ["North"], "group_b": ["South"]}
  sat_top2 = {"item": Q_SAT, "options": ["Satisfied", "Very satisfied"]}
  ease_top2 = {"item": Q_EASE, "options": ["Satisfied", "Very satisfied"]}
  checks = [
      ("rq1", [{"type": "threshold", "stat": sat_top2, "op": ">=", "threshold": 0.3}]),
      ("rq2", [{"type": "order", "stat_a": {"item": Q_FEAT, "options": ["Search"]},
                "stat_b": {"item": Q_FEAT, "options": ["Analytics"]}}]),
      ("rq3", [{"type": "top_k", "item": Q_PLAN, "k": 1, "target_option": "Free"}]),
      ("rq4", [{"type": "top_k_overlap", "item": Q_FEAT, "k": 2}]),
      ("rq5", [{"type": "rank_corr", "item": Q_PLAN, "min_tau": 0.6}]),
      ("rq6", [{"type": "segment_order", "stat": {"item": Q_SAT, "mean": True},
                "segment": seg}]),
      ("rq7", [{"type": "diff_threshold", "stat_a": sat_top2, "stat_b": ease_top2,
                "threshold": -0.5}]),
      ("rq8", [{"type": "in_band", "stat": {"item": Q_PLAN, "options": ["Pro"]},
                "band": [0.0, 0.4]}]),
      ("rq9", [{"type": "cross_item_rank_corr", "min_tau": 0.3,
                "stats": [{"item": q, "mean": True} for q in (Q_SAT, Q_EASE, Q_HELP)]}]),
      ("rq10", [{"type": "diff_of_diffs", "stat_a": sat_top2, "stat_b": ease_top2,
                 "segment": seg}]),
      ("rq11", [{"type": "threshold",
                 "stat": {"corr": {"item_x": Q_SAT, "item_y": Q_EASE, "method": "pearson"}},
                 "op": ">=", "threshold": 0.2}]),
      ("rq12", [{"type": "threshold",
                 "stat": {"item": f"coded:{study_id}:rq12:stance", "options": ["Positive"]},
                 "op": ">=", "threshold": 0.2},
                {"type": "threshold", "stat": sat_top2, "op": ">=", "threshold": 0.2}]),
  ]
  return {"specs": [{"study_id": study_id, "rq_id": rid, "research_question": f"Question {rid}",
                     "stakes": "p1_medium", "checks": cs} for rid, cs in checks]}


def coding_spec(study_id: str = "s1") -> dict:
  return {"rqs": [{
      "study_id": study_id, "rq_id": "rq12",
      "research_question": "How do respondents feel about the editor?",
      "linked_items": [Q_WHY],
      "variables": [{"name": "stance", "coding_question": "What stance does the answer take "
                     "on the editor?", "categories": STANCES, "multi": False}],
  }]}


def keyword_coder(prompt: str, system: str | None) -> dict:
  """Fake LLM coder: labels by keywords in the single text it is shown."""
  text = prompt.rsplit("ANSWER:", 1)[-1].lower()
  if any(w in text for w in ("love", "great")):
    return {"label": "Positive", "evidence": "love"}
  if any(w in text for w in ("hate", "crash", "slow")):
    return {"label": "Negative", "evidence": "hate"}
  return {"label": "Not expressed", "evidence": ""}
