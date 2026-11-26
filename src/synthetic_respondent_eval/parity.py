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
"""Decision parity: grading pre-registered RQ checks (SPEC section 5).

Checks are evaluated on panel views, so the same code grades respondent-level
panels (human, synthetic, bootstrap resamples) and aggregate forecast
distributions (SPEC section 6).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from synthetic_respondent_eval import metrics as metrics_lib
from synthetic_respondent_eval import specs as specs_lib
from synthetic_respondent_eval.data import Item, answer_index, likert_ranks

TRUE, FALSE, INCONCLUSIVE = "TRUE", "FALSE", "INCONCLUSIVE"
_EPS = 1e-12


class NotScorable(Exception):
  """Raised when a view cannot compute a statistic (for example a correlation
  or a segment from aggregate shares)."""


@dataclasses.dataclass(frozen=True)
class _SegGroup:
  segment: specs_lib.SegmentSpec
  group: str


def _resolve_item(ref: str, items: Mapping[str, Item]) -> Item:
  ref_s = ref.strip()
  unique = list({id(it): it for it in items.values()}.values())
  if ref_s.startswith("coded:") and len(parts := ref_s.split(":", 3)) == 4:
    c_s = specs_lib.coded_item_description(parts[1], parts[2], parts[3], multi=False)
    c_m = specs_lib.coded_item_description(parts[1], parts[2], parts[3], multi=True)
    hits = [it for it in unique if it.question_id == ref_s or it.key in (ref_s, c_s, c_m)]
    if len(hits) == 1:
      return hits[0]
    raise KeyError(f"{'Ambiguous' if hits else 'Coded'} item ref {ref!r}")
  for hits, lbl in (([it for it in unique if it.question_id == ref_s], "question_id"),
                    ([it for it in unique if it.key == ref_s], "item text")):
    if len(hits) == 1:
      return hits[0]
    if len(hits) > 1:
      raise KeyError(f"Ambiguous {lbl} ref {ref!r}")
  if ref_s in items:
    return items[ref_s]
  pref = [it for it in unique if it.key.startswith(ref_s)]
  if len(pref) == 1:
    return pref[0]
  raise KeyError(f"Ambiguous item prefix {ref!r}: {[it.key for it in pref[:3]]}" if pref else f"Item not found: {ref!r}")


def _option_indices(labels: Sequence[str], options: Sequence[str]) -> list[int]:
  seen: set[int] = set()
  return [i for lbl in labels if (i := answer_index(lbl, options)) is not None and not (i in seen or seen.add(i))]


def _weighted_corr_batch(x: np.ndarray, y: np.ndarray, weights: np.ndarray, method: str) -> np.ndarray:
  b, m = weights.shape
  if m < 3:
    return np.full(b, np.nan, dtype=float)
  if method == "spearman":
    def _ranks(vals: np.ndarray) -> np.ndarray:
      _, inv = np.unique(vals, return_inverse=True)
      g = np.eye(int(inv.max()) + 1, dtype=float)[inv]
      gw = weights @ g
      return ((np.cumsum(gw, axis=1) - gw) + (gw + 1.0) * 0.5) @ g.T
    rx, ry = _ranks(x), _ranks(y)
  elif method == "pearson":
    rx, ry = np.broadcast_to(x[None, :], (b, m)), np.broadcast_to(y[None, :], (b, m))
  else:
    raise ValueError(f"Unknown correlation method: {method!r}")
  ws = np.maximum(w_sum := weights.sum(axis=1), _EPS)
  dx, dy = rx - ((weights * rx).sum(axis=1) / ws)[:, None], ry - ((weights * ry).sum(axis=1) / ws)[:, None]
  vx, vy = (weights * dx * dx).sum(axis=1), (weights * dy * dy).sum(axis=1)
  ok = (w_sum > 0.0) & ((weights > 0.0).sum(axis=1) >= 3) & (vx > _EPS) & (vy > _EPS)
  return np.where(ok, (weights * dx * dy).sum(axis=1) / np.sqrt(np.maximum(vx * vy, 1e-24)), np.nan)


def _kendall_tau_batch(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  if (m := x.shape[1]) < 2:
    return np.full(x.shape[0], np.nan, dtype=float)
  ti, tj = np.triu_indices(m, k=1)
  sx = np.where(np.abs(dx := x[:, ti] - x[:, tj]) <= _EPS, 0.0, np.sign(dx))
  sy = np.where(np.abs(dy := y[:, ti] - y[:, tj]) <= _EPS, 0.0, np.sign(dy))
  n0 = float(len(ti))
  denom = np.sqrt(np.maximum((n0 - (sx == 0.0).sum(axis=1)) * (n0 - (sy == 0.0).sum(axis=1)), 0.0))
  return np.where(denom > 0.0, (sx * sy).sum(axis=1) / np.maximum(denom, 1.0), np.nan)


def _encode_side(items: Mapping[str, Item], users: tuple[str, ...], side: str
                 ) -> dict[str, tuple[Item, np.ndarray, np.ndarray, np.ndarray, bool]]:
  u_idx, n_u, encoded = {u: i for i, u in enumerate(users)}, len(users), {}
  for it in {id(v): v for v in items.values()}.values():
    pos = np.array([u_idx[u] for u in it.users], dtype=int)
    mat, valid = np.zeros((n_u, it.k), dtype=float), np.zeros(n_u, dtype=bool)
    if len(pos) > 0:
      mat[pos] = it.human if side == "human" else it.twin
      valid[pos] = True if side == "human" else it.twin_valid
    num = np.full(n_u, np.nan, dtype=float)
    if not (is_multi := it.qtype == "multi_select") and it.k >= 2 and valid.any():
      scale = likert_ranks(it.options)
      num[valid] = scale[np.argmax(mat[valid], axis=1)]
    encoded[it.key] = (it, mat, valid, num, is_multi)
  return encoded


def _mean_from_shares(shares: np.ndarray, options: Sequence[str]) -> np.ndarray:
  scale = likert_ranks(options)
  ranked = np.isfinite(scale)
  if len(options) < 2 or not ranked.any():
    return np.full(shares.shape[0], np.nan, dtype=float)
  sub = shares[:, ranked]
  tot = sub.sum(axis=1)
  return np.where(tot > 0.0, (sub @ scale[ranked]) / np.maximum(tot, _EPS), np.nan)


def _segment_from_profile(profile: pd.DataFrame | None, seg: specs_lib.SegmentSpec
                          ) -> tuple[frozenset[str], frozenset[str]] | None:
  if profile is None or profile.empty:
    return None
  cols = {str(c).strip().lower(): str(c) for c in profile.columns}
  u_col, s_col = cols.get("user") or cols.get("user_id"), cols.get("study id") or cols.get("study_id") or ""
  d_col, v_col = cols.get("data description") or cols.get("data_description"), cols.get("data point") or cols.get("data_point")
  if not (u_col and d_col and v_col):
    return None
  sub = profile[profile[s_col].astype(str).str.strip().str.lower() == seg.study_id.strip().lower()] if (seg.study_id and s_col) else profile
  descs = sub[d_col].astype(str)
  sub = sub[descs == seg.item] if (descs == seg.item).any() else sub[descs.str.startswith(seg.item)]
  if len(uniq := sub[d_col].astype(str).unique()) > 1:
    raise KeyError(f"Ambiguous profile segment item {seg.item!r}: {list(uniq[:3])}")
  if sub.empty:
    return None
  ga_s, gb_s = {x.strip() for x in seg.group_a}, {x.strip() for x in seg.group_b}
  ga_l, gb_l, ga, gb = {x.lower() for x in ga_s}, {x.lower() for x in gb_s}, set(), set()
  for uid, raw in zip(sub[u_col].astype(str), sub[v_col].astype(str), strict=True):
    if (val := raw.strip()) in ga_s or val.lower() in ga_l:
      ga.add(uid)
    if val in gb_s or val.lower() in gb_l:
      gb.add(uid)
  return frozenset(ga), frozenset(gb)


class RespondentView:
  """Respondent-level panel: one side of encoded items plus respondent weights."""

  def __init__(self, items: Mapping[str, Item], side: str,
               profile: pd.DataFrame | None = None,
               weights: Mapping[str, float] | None = None):
    if side not in ("human", "twin"):
      raise ValueError(f"Unknown side {side!r}; expected 'human' or 'twin'.")
    self._items, self._side, self._profile = dict(items), side, profile
    self._users = tuple(sorted({u for it in self._items.values() for u in it.users}))
    self._u_idx = {u: i for i, u in enumerate(self._users)}
    if weights is None:
      self._w_mat = np.ones((1, len(self._users)), dtype=float)
    else:
      w_arr = np.array([float(weights.get(u, 0.0)) for u in self._users], dtype=float)
      if np.any(w_arr < 0.0):
        raise ValueError("Respondent weights must be nonnegative.")
      self._w_mat = w_arr[None, :]
    self._encoded = _encode_side(self._items, self._users, side)
    self._seg_cache: dict[specs_lib.SegmentSpec, tuple[frozenset[str], frozenset[str]]] = {}
    self._mask_cache: dict[frozenset[str], np.ndarray] = {}
    self._batch_cache: dict[tuple[Any, ...], np.ndarray] = {}

  def _with_batch_weights(self, users: tuple[str, ...], w_mat: np.ndarray) -> RespondentView:
    v = RespondentView.__new__(RespondentView)
    v._items, v._side, v._profile, v._users, v._u_idx, v._w_mat = self._items, self._side, self._profile, users, {u: i for i, u in enumerate(users)}, w_mat
    v._encoded, v._seg_cache, v._mask_cache, v._batch_cache = _encode_side(self._items, users, self._side), self._seg_cache, {}, {}
    return v

  def _resolve(self, item_key: str) -> Item:
    return _resolve_item(item_key, self._items)

  def _user_mask(self, users: frozenset[str] | None) -> np.ndarray | None:
    if users is None:
      return None
    if users not in self._mask_cache:
      mask = np.zeros(len(self._users), dtype=bool)
      if (idx := [self._u_idx[u] for u in users if u in self._u_idx]):
        mask[idx] = True
      self._mask_cache[users] = mask
    return self._mask_cache[users]

  def _shares_batch(self, item_key: str, users: frozenset[str] | None = None) -> np.ndarray:
    it = self._resolve(item_key)
    if (key := ("sh", it.key, users)) not in self._batch_cache:
      _, mat, valid, _, _ = self._encoded[it.key]
      w_eff = self._w_mat * (valid if users is None else (valid & self._user_mask(users)))[None, :]
      tot = w_eff.sum(axis=1)
      out = np.full((w_eff.shape[0], mat.shape[1]), np.nan, dtype=float)
      self._batch_cache[key] = np.divide(w_eff @ mat, tot[:, None], out=out, where=(tot[:, None] > 0.0))
    return self._batch_cache[key]

  def _mean_batch(self, item_key: str, users: frozenset[str] | None = None) -> np.ndarray:
    it = self._resolve(item_key)
    if self._encoded[it.key][4] or it.k < 2:
      return np.full(self._w_mat.shape[0], np.nan, dtype=float)
    return _mean_from_shares(self._shares_batch(it.key, users), it.options)

  def _corr_batch(self, item_x: str, item_y: str, method: str) -> np.ndarray:
    _, _, vx, nx, mx = self._encoded[self._resolve(item_x).key]
    _, _, vy, ny, my = self._encoded[self._resolve(item_y).key]
    mask = vx & vy & np.isfinite(nx) & np.isfinite(ny)
    return np.full(self._w_mat.shape[0], np.nan) if (mx or my or int(mask.sum()) < 3) else _weighted_corr_batch(nx[mask], ny[mask], self._w_mat[:, mask], method)

  def shares(self, item_key: str, users: frozenset[str] | None = None) -> np.ndarray:
    return self._shares_batch(item_key, users)[0]

  def mean(self, item_key: str, users: frozenset[str] | None = None) -> float:
    return float(self._mean_batch(item_key, users)[0])

  def corr(self, item_x: str, item_y: str, method: str) -> float:
    return float(self._corr_batch(item_x, item_y, method)[0])

  def segment_users(self, segment: specs_lib.SegmentSpec) -> tuple[frozenset[str], frozenset[str]]:
    if segment not in self._seg_cache:
      if (prof_res := _segment_from_profile(self._profile, segment)) is not None:
        self._seg_cache[segment] = prof_res
      else:
        it = self._resolve(segment.item)
        ia, ib = _option_indices(segment.group_a, it.options), _option_indices(segment.group_b, it.options)
        self._seg_cache[segment] = (
            frozenset(u for u, row in zip(it.users, it.human, strict=True) if ia and row[ia].any()),
            frozenset(u for u, row in zip(it.users, it.human, strict=True) if ib and row[ib].any()),
        )
    return self._seg_cache[segment]


class DistributionView:
  """Aggregate panel from one forecast sample (SPEC 6)."""

  def __init__(self, shares: Mapping[str, np.ndarray], items: Mapping[str, Item]):
    self._shares = {str(k): np.asarray(v, dtype=float) for k, v in shares.items()}
    self._items = dict(items)

  def _resolve(self, item_key: str) -> Item:
    return _resolve_item(item_key, self._items)

  def shares(self, item_key: str, users: Any = None) -> np.ndarray:
    it = self._resolve(item_key)
    if users is None:
      tkey = target_key(it.key)
      arr = self._shares.get(tkey) if tkey in self._shares else self._shares.get(item_key)
    elif isinstance(users, _SegGroup):
      tkey = target_key(it.key, users.segment, users.group)
      arr = self._shares.get(tkey)
    else:
      raise NotScorable("DistributionView cannot filter by arbitrary respondent sets.")
    if arr is None:
      raise NotScorable(f"Forecast target missing from DistributionView: {tkey!r}")
    if len(arr) != it.k:
      raise ValueError(f"Expected {it.k} option shares for {it.key!r}, got {len(arr)}.")
    return arr

  def mean(self, item_key: str, users: Any = None) -> float:
    it = self._resolve(item_key)
    if it.qtype == "multi_select":
      raise NotScorable(f"Multi-select mean not scorable on aggregate shares: {it.key!r}")
    if np.isnan(arr := self.shares(item_key, users=users)).any():
      return math.nan
    return float(_mean_from_shares(arr[None, :], it.options)[0])

  def corr(self, item_x: str, item_y: str, method: str) -> float:
    raise NotScorable("Correlation cannot be computed from aggregate shares.")

  def segment_users(self, segment: specs_lib.SegmentSpec) -> tuple[_SegGroup, _SegGroup]:
    return _SegGroup(segment, "A"), _SegGroup(segment, "B")


def target_key(item_key: str, segment: specs_lib.SegmentSpec | None = None,
               group: str | None = None) -> str:
  """Stable key for an (item, population) forecast target; group is "A" or "B"."""
  if segment is None:
    return item_key
  if group not in ("A", "B"):
    raise ValueError(f"Expected group 'A' or 'B' with segment, got {group!r}.")
  vals = segment.group_a if group == "A" else segment.group_b
  return f"{item_key} | seg[{group}] {segment.item}={json.dumps(list(vals))}"


def _check_stat_reads(check: specs_lib.CheckSpec) -> list[tuple[specs_lib.StatSpec, specs_lib.SegmentSpec | None, str | None]]:
  ct = check.check_type
  if ct in ("threshold", "in_band") and check.stat is not None:
    return [(check.stat, check.segment, "A"), (check.stat, check.segment, "B")] if check.segment else [(check.stat, None, None)]
  if ct == "order" and check.stat_a and check.stat_b:
    return [(check.stat_a, None, None), (check.stat_b, None, None)]
  if ct == "segment_order" and check.stat and check.segment:
    return [(check.stat, check.segment, "A"), (check.stat, check.segment, "B")]
  if ct == "diff_threshold":
    if check.stat and check.segment:
      return [(check.stat, check.segment, "A"), (check.stat, check.segment, "B")]
    if check.stat_a and check.stat_b:
      return [(check.stat_a, None, None), (check.stat_b, None, None)]
  if ct == "cross_item_rank_corr":
    return [(s, None, None) for s in check.stats]
  if ct == "diff_of_diffs" and check.stat_a and check.stat_b:
    if check.segment:
      return [(s, check.segment, g) for g in ("A", "B") for s in (check.stat_a, check.stat_b)]
    if check.stat_c and check.stat_d:
      return [(s, None, None) for s in (check.stat_a, check.stat_b, check.stat_c, check.stat_d)]
  if ct in ("top_k", "top_k_overlap", "rank_corr") and check.item:
    return []
  raise ValueError(f"Incomplete check specification: {check}")


def forecast_targets(rq: specs_lib.RQSpec, items: Mapping[str, Item]
                     ) -> list[tuple[str, str, specs_lib.SegmentSpec | None, str | None]]:
  """Targets an RQ's checks read: (target key, item key, segment, group).
  Raises NotScorable for correlation checks and multi-select means."""
  targets, seen = [], set()
  for chk in rq.checks:
    if chk.check_type in ("top_k", "top_k_overlap", "rank_corr"):
      it = _resolve_item(chk.item, items)
      if (tk := target_key(it.key)) not in seen:
        seen.add(tk)
        targets.append((tk, it.key, None, None))
      continue
    for stat, seg, grp in _check_stat_reads(chk):
      if stat.corr_item_y:
        raise NotScorable("Correlation checks cannot be computed from aggregate shares.")
      it = _resolve_item(stat.item, items)
      if it.qtype == "multi_select":
        if stat.mean:
          raise NotScorable(f"Multi-select mean not scorable on aggregate shares: {it.key!r}")
        if len(_option_indices(stat.options, it.options)) > 1:
          raise NotScorable(f"Multi-select share over multiple options not scorable on aggregate shares: {it.key!r}")
      if (tk := target_key(it.key, seg, grp)) not in seen:
        seen.add(tk)
        targets.append((tk, it.key, seg, grp))
  return targets


@dataclasses.dataclass(frozen=True)
class CheckResult:
  check_id: str
  check_type: str
  human: str
  other: str
  human_stat: float
  other_stat: float
  match: bool


def _compare_op_arr(val: np.ndarray, thr: float | None, op: str) -> np.ndarray:
  if thr is None:
    return np.zeros(val.shape, dtype=bool)
  ops = {">": val > thr, ">=": val >= thr, "<": val < thr, "<=": val <= thr, "==": np.abs(val - thr) <= _EPS}
  if op not in ops:
    raise ValueError(f"Unsupported operator {op!r}")
  return ops[op]


def _shares_vec(view: Any, item_key: str, users: Any = None) -> np.ndarray:
  return view._shares_batch(item_key, users) if isinstance(view, RespondentView) else view.shares(item_key, users)[None, :]


def _stat_vec(view: Any, stat: specs_lib.StatSpec, users: Any = None) -> np.ndarray:
  if isinstance(view, RespondentView):
    if (key := ("st", stat, users)) in view._batch_cache:
      return view._batch_cache[key]
    if stat.corr_item_y:
      res = view._corr_batch(stat.item, stat.corr_item_y, stat.corr_method)
    elif stat.mean:
      res = view._mean_batch(stat.item, users)
    else:
      it = view._resolve(stat.item)
      idx = _option_indices(stat.options, it.options)
      if not idx:
        res = np.full(view._w_mat.shape[0], np.nan, dtype=float)
      elif view._encoded[it.key][4]:
        _, mat, valid, _, _ = view._encoded[it.key]
        u_mask = valid if users is None else (valid & view._user_mask(users))
        w_eff = view._w_mat * u_mask[None, :]
        tot = w_eff.sum(axis=1)
        chosen = mat[:, idx].any(axis=1).astype(float)
        out = np.full(tot.shape, np.nan, dtype=float)
        res = np.divide(w_eff @ chosen, tot, out=out, where=(tot > 0.0))
      else:
        sh = view._shares_batch(it.key, users)
        res = sh[:, idx].sum(axis=1)
    view._batch_cache[key] = res
    return res
  if stat.corr_item_y:
    return np.array([view.corr(stat.item, stat.corr_item_y, stat.corr_method)], dtype=float)
  if stat.mean:
    return np.array([view.mean(stat.item, users=users)], dtype=float)
  it = view._resolve(stat.item)
  idx = _option_indices(stat.options, it.options)
  if it.qtype == "multi_select" and len(idx) > 1:
    raise NotScorable(f"Multi-select share over multiple options not scorable on aggregate shares: {it.key!r}")
  arr = view.shares(stat.item, users=users)
  return np.array([float(np.sum(arr[idx])) if (idx and not np.isnan(arr).all()) else math.nan], dtype=float)


def _top_k_sets(shares: np.ndarray, keep: list[int], k: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  b, n_opts = shares.shape
  if k <= 0 or not keep:
    empty = np.zeros((b, n_opts), dtype=bool)
    return empty, empty, np.zeros(b, dtype=int), np.ones(b, dtype=bool), np.full(b, np.nan)
  sk = shares[:, keep]
  bad = np.isnan(sk).any(axis=1)
  sorted_desc = np.sort(np.where(bad[:, None], -np.inf, sk), axis=1)[:, ::-1]
  t = sorted_desc[:, k - 1]
  strict_k = (~bad[:, None]) & (sk > t[:, None] + _EPS)
  tied_k = (~bad[:, None]) & (np.abs(sk - t[:, None]) <= _EPS)
  r = np.where(bad, 0, k - strict_k.sum(axis=1))
  no_tie = (~bad) & (tied_k.sum(axis=1) == r)
  strict_k[no_tie] |= tied_k[no_tie]
  tied_k[no_tie] = False
  r[no_tie] = 0
  keep_arr = np.array(keep, dtype=int)
  strict_all = np.zeros((b, n_opts), dtype=bool)
  tied_all = np.zeros((b, n_opts), dtype=bool)
  strict_all[:, keep_arr] = strict_k
  tied_all[:, keep_arr] = tied_k
  return strict_all, tied_all, r, bad, np.where(bad, np.nan, sorted_desc[:, 0])


def _overlap_bounds(S_h: np.ndarray, E_h: np.ndarray, r_h: int,
                    S_o: np.ndarray, E_o: np.ndarray, r_o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  c_ss = (S_h[None, :] & S_o).sum(axis=1)
  a = (S_h[None, :] & E_o).sum(axis=1)
  if not E_h.any():
    non_h = ((~(S_h | E_h))[None, :] & E_o).sum(axis=1)
    return c_ss + np.maximum(0, r_o - non_h), c_ss + np.minimum(r_o, a)
  b = (E_h[None, :] & S_o).sum(axis=1)
  c = (E_h[None, :] & E_o).sum(axis=1)
  d_h = (E_h[None, :] & ~(S_o | E_o)).sum(axis=1)
  d_o = ((~(S_h | E_h))[None, :] & E_o).sum(axis=1)
  rem_h, rem_o = np.maximum(0, r_h - d_h), np.maximum(0, r_o - d_o)
  min_ov = c_ss + np.maximum(0, rem_h - c) + np.maximum(0, rem_o - c) + np.maximum(
      0, np.minimum(c, rem_h) + np.minimum(c, rem_o) - c)
  u = np.arange(int(c.max()) + 1, dtype=int)[:, None]
  valid_u = u <= np.minimum(c[None, :], np.minimum(r_h, r_o[None, :]))
  cand = np.where(valid_u, u + np.minimum(b[None, :], np.maximum(0, r_h - u))
                  + np.minimum(a[None, :], np.maximum(0, r_o[None, :] - u)), 0)
  return min_ov, c_ss + cand.max(axis=0)


def _eval_check_batch(check: specs_lib.CheckSpec, human: RespondentView, other: Any
                      ) -> tuple[str, np.ndarray, float, np.ndarray, np.ndarray]:
  ct = check.check_type
  b = other._w_mat.shape[0] if isinstance(other, RespondentView) else 1
  fail = (INCONCLUSIVE, np.full(b, INCONCLUSIVE), math.nan, np.full(b, math.nan), np.zeros(b, dtype=bool))

  if ct in ("top_k", "top_k_overlap", "rank_corr"):
    it = human._resolve(check.item)
    keep = [i for i in range(it.k) if i not in set(_option_indices(check.exclude_options, it.options))]
    k_eff = min(check.k, len(keep))
    hs, os = _shares_vec(human, it.key), _shares_vec(other, it.key)
    if ct == "top_k" and check.target_option is not None:
      if (ti := answer_index(check.target_option, it.options)) is None or ti not in keep or k_eff <= 0:
        return fail
      def _tgt(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sk, ts = arr[:, keep], arr[:, ti]
        bad = np.isnan(sk).any(axis=1)
        c_t = (~bad) & ((sk >= ts[:, None] - _EPS).sum(axis=1) <= k_eff)
        c_f = (~bad) & (~c_t) & ((sk > ts[:, None] + _EPS).sum(axis=1) >= k_eff)
        return np.where(c_t, TRUE, np.where(c_f, FALSE, INCONCLUSIVE)), np.where(bad, np.nan, ts)
      hc_arr, hv = _tgt(hs)
      oc_arr, ov = _tgt(os)
      hc = str(hc_arr[0])
      return hc, oc_arr, float(hv[0]), ov, (hc != INCONCLUSIVE) & (oc_arr == hc)
    if ct in ("top_k", "top_k_overlap"):
      raw_ov = check.min_overlap if check.min_overlap is not None else k_eff
      need = k_eff if ct == "top_k" else min(raw_ov, k_eff, len(keep))
      h_S, h_E, h_r, h_bad, h_lead = _top_k_sets(hs, keep, k_eff)
      o_S, o_E, o_r, o_bad, o_lead = _top_k_sets(os, keep, k_eff)
      min_self = int(h_S[0].sum()) + max(0, 2 * int(h_r[0]) - int(h_E[0].sum()))
      if h_bad[0] or min_self < need:
        return INCONCLUSIVE, np.full(b, INCONCLUSIVE), math.nan, np.full(b, np.nan), np.zeros(b, dtype=bool)
      min_ov, max_ov = _overlap_bounds(h_S[0], h_E[0], int(h_r[0]), o_S, o_E, o_r)
      is_t = (~o_bad) & (min_ov >= need)
      is_f = (~o_bad) & (max_ov < need)
      oc_arr = np.where(is_t, TRUE, np.where(is_f, FALSE, INCONCLUSIVE))
      return TRUE, oc_arr, float(h_lead[0]), np.where(oc_arr == INCONCLUSIVE, np.nan, o_lead), is_t
    hk, ok_arr = hs[0, keep], os[:, keep]
    if len(keep) < 2 or np.isnan(hk).any() or np.sum(hk > _EPS) <= 1 or np.ptp(hk) <= _EPS:
      return fail
    tau = _kendall_tau_batch(np.broadcast_to(hk[None, :], ok_arr.shape), ok_arr)
    o_bad = np.isnan(ok_arr).any(axis=1) | ((ok_arr > _EPS).sum(axis=1) <= 1) | (np.ptp(ok_arr, axis=1) <= _EPS) | ~np.isfinite(tau)
    ok = (~o_bad) & (tau >= check.min_tau)
    return TRUE, np.where(o_bad, INCONCLUSIVE, np.where(ok, TRUE, FALSE)), 1.0, np.where(o_bad, np.nan, tau), ok

  if ct == "cross_item_rank_corr":
    h_vals = np.array([float(_stat_vec(human, s)[0]) for s in check.stats], dtype=float)
    o_mat = np.column_stack([_stat_vec(other, s) for s in check.stats])
    if int((h_fin := np.isfinite(h_vals)).sum()) < 3 or np.ptp(h_vals[h_fin]) <= _EPS:
      return fail
    if h_fin.all() and np.isfinite(o_mat).all():
      tau = _kendall_tau_batch(np.broadcast_to(h_vals[None, :], o_mat.shape), o_mat)
      o_bad = (np.ptp(o_mat, axis=1) <= _EPS) | ~np.isfinite(tau)
    else:
      tau, o_bad = np.full(b, np.nan), np.ones(b, dtype=bool)
      for i in range(b):
        both = h_fin & np.isfinite(o_mat[i])
        if (int(both.sum()) >= 3 and np.ptp(h_vals[both]) > _EPS and np.ptp(o_mat[i, both]) > _EPS
            and math.isfinite(t_i := float(_kendall_tau_batch(h_vals[both][None, :], o_mat[i, both][None, :])[0]))):
          tau[i], o_bad[i] = t_i, False
    ok = (~o_bad) & (tau >= check.min_tau)
    return TRUE, np.where(o_bad, INCONCLUSIVE, np.where(ok, TRUE, FALSE)), 1.0, np.where(o_bad, np.nan, tau), ok

  reads = _check_stat_reads(check)
  def _scalar_vec(view: Any) -> np.ndarray:
    if len(reads) == 1:
      return _stat_vec(view, reads[0][0])
    if len(reads) == 2:
      if (seg := reads[0][1]) is not None:
        ga, gb = view.segment_users(seg)
        return _stat_vec(view, reads[0][0], ga) - _stat_vec(view, reads[1][0], gb)
      return _stat_vec(view, reads[0][0]) - _stat_vec(view, reads[1][0])
    if check.segment is not None:
      ga, gb = view.segment_users(check.segment)
      return ((_stat_vec(view, reads[0][0], ga) - _stat_vec(view, reads[1][0], ga))
              - (_stat_vec(view, reads[2][0], gb) - _stat_vec(view, reads[3][0], gb)))
    return (_stat_vec(view, reads[0][0]) - _stat_vec(view, reads[1][0])) - (_stat_vec(view, reads[2][0]) - _stat_vec(view, reads[3][0]))

  hv, ov = float(_scalar_vec(human)[0]), _scalar_vec(other)
  if ct == "in_band":
    if check.band is not None:
      lo, hi = check.band
      hc = (TRUE if lo <= hv <= hi else FALSE) if math.isfinite(hv) else INCONCLUSIVE
      oc_arr = np.where(np.isfinite(ov), np.where((ov >= lo) & (ov <= hi), TRUE, FALSE), INCONCLUSIVE)
      return hc, oc_arr, hv, ov, (hc != INCONCLUSIVE) & (oc_arr == hc)
    if check.tolerance is None:
      raise ValueError(f"in_band requires band or tolerance: {check}")
    if not math.isfinite(hv):
      return INCONCLUSIVE, np.full(b, INCONCLUSIVE), math.nan, ov, np.zeros(b, dtype=bool)
    ok = (fin := np.isfinite(ov)) & (np.abs(ov - hv) <= check.tolerance)
    return TRUE, np.where(fin, np.where(ok, TRUE, FALSE), INCONCLUSIVE), hv, np.where(fin, ov, np.nan), ok
  if ct in ("threshold", "diff_threshold") or (ct == "diff_of_diffs" and check.threshold is not None):
    hc = INCONCLUSIVE if (check.threshold is None or not math.isfinite(hv)) else (
        TRUE if _compare_op_arr(np.array([hv]), check.threshold, check.operator)[0] else FALSE)
    fin = np.isfinite(ov) & (check.threshold is not None)
    oc_arr = np.where(fin, np.where(_compare_op_arr(ov, check.threshold, check.operator), TRUE, FALSE), INCONCLUSIVE)
    return hc, oc_arr, (hv if hc != INCONCLUSIVE else math.nan), np.where(fin, ov, np.nan), (hc != INCONCLUSIVE) & (oc_arr == hc)
  hc = INCONCLUSIVE if (not math.isfinite(hv) or abs(hv) <= _EPS) else (TRUE if hv > 0.0 else FALSE)
  fin = np.isfinite(ov)
  oc_arr = np.where(~fin | (fin & (np.abs(ov) <= _EPS)), INCONCLUSIVE, np.where(ov > 0.0, TRUE, FALSE))
  return hc, oc_arr, (hv if math.isfinite(hv) else math.nan), np.where(fin, ov, np.nan), (hc != INCONCLUSIVE) & (oc_arr == hc)


def evaluate_check(check: specs_lib.CheckSpec, human, other) -> CheckResult:
  """Evaluates one check on the human view and another view (SPEC 1.5, 5)."""
  hc, oc_arr, hs, os_arr, m_arr = _eval_check_batch(check, human, other)
  return CheckResult(check.check_id, check.check_type, hc, str(oc_arr[0]), hs, float(os_arr[0]), bool(m_arr[0]))


@dataclasses.dataclass
class ParityResult:
  rqs: pd.DataFrame  # one row per RQ: status, human_state, pass, ceiling, ...
  checks: pd.DataFrame  # one row per check: conclusions, stats, match
  summary: dict  # raw_parity, normalized_parity, stakes_weighted_parity, counts
  ceilings: dict  # (study_id, rq_id) -> human ceiling


def _rq_verdict(conclusions: Sequence[str], min_checks_pass: int) -> str:
  n_t, n_i = sum(c == TRUE for c in conclusions), sum(c == INCONCLUSIVE for c in conclusions)
  return TRUE if n_t >= min_checks_pass else (FALSE if n_t + n_i < min_checks_pass else INCONCLUSIVE)


def _min_check_respondents(rq: specs_lib.RQSpec, human: RespondentView) -> int:
  ns = []
  for chk in rq.checks:
    if chk.check_type in ("top_k", "top_k_overlap", "rank_corr"):
      ns.append(int(human._encoded[human._resolve(chk.item).key][2].sum()))
    for stat, seg, _ in _check_stat_reads(chk):
      v = human._encoded[human._resolve(stat.item).key][2]
      if stat.corr_item_y:
        ns.append(int((v & human._encoded[human._resolve(stat.corr_item_y).key][2]).sum()))
      elif seg is not None:
        ga, gb = human.segment_users(seg)
        ns.append(min(int((v & human._user_mask(ga)).sum()), int((v & human._user_mask(gb)).sum())))
      else:
        ns.append(int(v.sum()))
  return min(ns) if ns else 0


def _profile_signatures(profile: pd.DataFrame | None, study_id: str) -> dict[str, tuple[tuple[str, str, str], ...]]:
  if profile is None or profile.empty:
    return {}
  cols = {str(c).strip().lower(): str(c) for c in profile.columns}
  u_col = cols.get("user") or cols.get("user_id")
  s_col = cols.get("study id") or cols.get("study_id") or ""
  d_col = cols.get("data description") or cols.get("data_description")
  v_col = cols.get("data point") or cols.get("data_point")
  if not (u_col and d_col and v_col):
    return {}
  per_user: dict[str, list[tuple[str, str, str]]] = {}
  s_vals = profile[s_col].astype(str) if s_col else [""] * len(profile)
  sid_low = study_id.strip().lower()
  for uid, sid, desc, val in zip(profile[u_col].astype(str), s_vals, profile[d_col].astype(str), profile[v_col].astype(str), strict=True):
    s_norm = sid.strip().lower()
    if s_norm not in ("", "profile", sid_low):
      continue
    per_user.setdefault(uid, []).append(("" if s_norm == sid_low else s_norm, desc, val.strip()))
  return {uid: tuple(sorted(rows)) for uid, rows in per_user.items()}


def _canonical_user_order(study_id: str, study_items: Mapping[str, Item], hv: RespondentView,
                          tv: RespondentView | None = None,
                          profile: pd.DataFrame | None = None) -> tuple[tuple[str, ...], list[Any]]:
  if not hv._users:
    return (), []
  buckets: dict[tuple[Any, ...], list[tuple[Item, list[int]]]] = {}
  for it in {id(v): v for v in study_items.values()}.values():
    perm = sorted(range(it.k), key=lambda j: it.options[j])
    _, h_mat, h_val, _, _ = hv._encoded[it.key]
    h_counts = tuple(int(x) for x in h_mat[h_val][:, perm].sum(axis=0))
    if tv is not None:
      _, t_mat, t_val, _, _ = tv._encoded[it.key]
      t_counts = tuple(int(x) for x in t_mat[t_val][:, perm].sum(axis=0))
    else:
      t_counts = ()
    b_key = (it.qtype, tuple(it.options[j] for j in perm), h_counts, t_counts)
    buckets.setdefault(b_key, []).append((it, perm))
  ordered_buckets = [buckets[k] for k in sorted(buckets)]
  prof_sigs = _profile_signatures(profile, study_id)
  sigs = []
  for u in hv._users:
    hi = hv._u_idx[u]
    u_items = []
    for grp in ordered_buckets:
      grp_sigs = []
      for it, perm in grp:
        h_row = tuple(int(hv._encoded[it.key][1][hi, j]) for j in perm) if hv._encoded[it.key][2][hi] else ()
        if tv is None:
          grp_sigs.append(h_row)
        else:
          ti = tv._u_idx[u]
          t_row = tuple(int(tv._encoded[it.key][1][ti, j]) for j in perm) if tv._encoded[it.key][2][ti] else ()
          grp_sigs.append((h_row, t_row))
      u_items.append(tuple(sorted(grp_sigs)))
    sigs.append((tuple(u_items), prof_sigs.get(u, ())))
  order = sorted(range(len(hv._users)), key=lambda i: (sigs[i], hv._users[i]))
  return tuple(hv._users[i] for i in order), [sigs[i] for i in order]


def _rq_boot_pass_rate(batch_res: Sequence[tuple[str, np.ndarray, float, np.ndarray, np.ndarray]],
                       hv_str: str, min_checks_pass: int, need_matches: int) -> float:
  hits = np.sum([r[4] for r in batch_res], axis=0)
  oc_mat = np.array([r[1] for r in batch_res])
  n_t = (oc_mat == TRUE).sum(axis=0)
  n_i = (oc_mat == INCONCLUSIVE).sum(axis=0)
  verdicts = np.where(n_t >= min_checks_pass, TRUE, np.where(n_t + n_i < min_checks_pass, FALSE, INCONCLUSIVE))
  return float(((hits >= need_matches) & (verdicts == hv_str)).mean())


def _summarize(rqs: pd.DataFrame, *, include_twin_boot: bool = False, include_forecast: bool = False) -> dict[str, Any]:
  scored = rqs[rqs["status"] == "scored"] if not rqs.empty else rqs
  conc = scored[scored["human_state"] == "CONCLUSIVE"] if not scored.empty else scored
  with_ceil = conc[conc["ceiling"].notna()] if not conc.empty else conc
  raw = float(conc["pass"].mean()) if not conc.empty else math.nan
  ceil = float(with_ceil["ceiling"].mean()) if not with_ceil.empty else math.nan
  norm = float(with_ceil["pass"].mean()) / ceil if not with_ceil.empty and ceil > 0.0 else math.nan
  w = conc["stakes_weight"].to_numpy(dtype=float) if not conc.empty else np.array([], dtype=float)
  out: dict[str, Any] = {
      "n_rqs_total": len(rqs), "n_rqs_scored": len(scored), "n_rqs_conclusive": len(conc),
      "n_rqs_inconclusive": int((scored["human_state"] == "INCONCLUSIVE").sum()) if not scored.empty else 0,
      "n_rqs_not_scored": int((rqs["status"] == "not_scored").sum()) if not rqs.empty else 0,
      "n_rqs_not_scorable": int((rqs["status"] == "not_scorable").sum()) if not rqs.empty else 0,
      "n_rqs_error": int((rqs["status"] == "error").sum()) if not rqs.empty else 0,
      "n_rqs_passed": int(conc["pass"].sum()) if not conc.empty else 0,
      "raw_parity": raw, "mean_ceiling": ceil, "normalized_parity": norm,
      "stakes_weighted_parity": float(np.average(conc["pass"].to_numpy(dtype=float), weights=w)) if len(w) > 0 and w.sum() > 0 else math.nan,
  }
  if include_twin_boot:
    out["mean_twin_boot_pass_rate"] = float(conc["twin_boot_pass_rate"].mean()) if not conc.empty and conc["twin_boot_pass_rate"].notna().any() else math.nan
  if include_forecast:
    pr = float(conc["pass_rate"].mean()) if not conc.empty and conc["pass_rate"].notna().any() else math.nan
    pr_ceil = float(with_ceil["pass_rate"].mean()) if not with_ceil.empty and with_ceil["pass_rate"].notna().any() else math.nan
    out.update({"mean_pass_rate": pr, "normalized_pass_rate": pr_ceil / ceil if math.isfinite(pr_ceil) and math.isfinite(ceil) and ceil > 0.0 else math.nan,
                "mean_forecast_parity": float(conc["mean_forecast_pass"].mean()) if not conc.empty and conc["mean_forecast_pass"].notna().any() else math.nan})
  return out


def _empty_rq_row(rq: specs_lib.RQSpec, status: str, h_state: str, detail: str, ceiling: float = math.nan) -> dict[str, Any]:
  return {"study_id": rq.study_id, "rq_id": rq.rq_id, "research_question": rq.research_question, "status": status,
          "human_state": h_state, "human_verdict": "", "other_verdict": "", "pass": False, "checks_matched": 0,
          "n_checks": len(rq.checks), "min_checks_pass": rq.min_checks_pass, "ceiling": ceiling,
          "twin_boot_pass_rate": math.nan, "stakes": rq.stakes, "stakes_weight": rq.stakes_weight, "detail": detail}


def _group_items(items: Sequence[Item], *, self_check: bool = False) -> dict[str, dict[str, Item]]:
  grouped: dict[str, dict[str, Item]] = {}
  for it in items:
    eff = dataclasses.replace(it, twin=it.human.copy(), twin_valid=np.ones(len(it.users), dtype=bool)) if self_check else it
    grouped.setdefault(it.study_id, {})[it.key] = eff
  return grouped


def grade_rqs(rq_specs: Sequence[specs_lib.RQSpec], items: Sequence[Item], *,
              profile: pd.DataFrame | None = None, n_resamples: int = 500, seed: int = 0,
              min_personas: int = 0, frozen_ceilings: Mapping[tuple[str, str], float] | None = None,
              self_check: bool = False) -> ParityResult:
  """Grades every RQ: human vs synthetic conclusions, pass rule, bootstrap
  human ceilings, raw / normalized / stakes-weighted parity (SPEC 5)."""
  items_by_study = _group_items(items, self_check=self_check)
  study_views: dict[str, tuple[RespondentView, RespondentView, RespondentView | None, RespondentView | None, int]] = {}
  rq_rows, chk_rows, ceilings = [], [], {}
  for rq in rq_specs:
    key_rq = (rq.study_id, rq.rq_id)
    if rq.not_scored_reason:
      ceilings[key_rq] = math.nan
      rq_rows.append(_empty_rq_row(rq, "not_scored", "NOT_SCORED", rq.not_scored_reason))
      continue
    if rq.study_id not in study_views:
      if not (s_items := items_by_study.get(rq.study_id)):
        ceilings[key_rq] = math.nan
        rq_rows.append(_empty_rq_row(rq, "error", "ERROR", f"Study {rq.study_id!r} has no encoded items."))
        continue
      hv, tv = RespondentView(s_items, "human", profile=profile), RespondentView(s_items, "twin", profile=profile)
      canon_h, sig_h = _canonical_user_order(rq.study_id, s_items, hv, profile=profile)
      canon_t, sig_t = _canonical_user_order(rq.study_id, s_items, hv, tv=tv, profile=profile)
      n_u, hv_b, tv_b = len(canon_h), None, None
      if n_resamples > 0 and n_u > 2:
        w_h = metrics_lib._bootstrap_weights([(np.arange(n_u, dtype=int), sig_h)], n_u, n_resamples, seed)[1:]
        w_t = metrics_lib._bootstrap_weights([(np.arange(n_u, dtype=int), sig_t)], n_u, n_resamples, seed)[1:]
        hv_b, tv_b = hv._with_batch_weights(canon_h, w_h), tv._with_batch_weights(canon_t, w_t)
      study_views[rq.study_id] = (hv, tv, hv_b, tv_b, n_u)
    hv, tv, hv_b, tv_b, n_u = study_views[rq.study_id]
    try:
      if min_personas > 0 and (smallest := _min_check_respondents(rq, hv)) < min_personas:
        ceilings[key_rq] = math.nan
        rq_rows.append(_empty_rq_row(rq, "not_scored", "NOT_SCORED", f"smallest_check_n={smallest} < min_personas={min_personas}"))
        continue
      results = [evaluate_check(chk, hv, tv) for chk in rq.checks]
    except (KeyError, ValueError) as exc:
      ceilings[key_rq] = math.nan
      rq_rows.append(_empty_rq_row(rq, "error", "ERROR", str(exc)))
      continue
    chk_rows.extend({"study_id": rq.study_id, "rq_id": rq.rq_id, "check_id": c.check_id, "check_type": c.check_type,
                     "human": c.human, "other": c.other, "human_stat": c.human_stat, "other_stat": c.other_stat, "match": c.match} for c in results)
    hv_str = _rq_verdict([c.human for c in results], rq.min_checks_pass)
    o_verdict = _rq_verdict([c.other for c in results], rq.min_checks_pass)
    h_state, n_matched = ("CONCLUSIVE" if hv_str in (TRUE, FALSE) else "INCONCLUSIVE"), sum(c.match for c in results)
    need_matches = min(rq.min_checks_pass, sum(c.human != INCONCLUSIVE for c in results))
    if frozen_ceilings is not None and key_rq in frozen_ceilings:
      ceil = float(frozen_ceilings[key_rq]) if h_state == "CONCLUSIVE" else math.nan
    elif h_state != "CONCLUSIVE" or hv_b is None or n_u <= 2:
      ceil = math.nan
    else:
      ceil = _rq_boot_pass_rate([_eval_check_batch(chk, hv, hv_b) for chk in rq.checks],
                                hv_str, rq.min_checks_pass, need_matches)
    twin_boot = (math.nan if (h_state != "CONCLUSIVE" or tv_b is None or n_u <= 2) else
                 _rq_boot_pass_rate([_eval_check_batch(chk, hv, tv_b) for chk in rq.checks],
                                    hv_str, rq.min_checks_pass, need_matches))
    ceilings[key_rq] = ceil
    rq_rows.append({**_empty_rq_row(rq, "scored", h_state, "", ceil), "human_verdict": hv_str,
                    "other_verdict": o_verdict,
                    "pass": bool(h_state == "CONCLUSIVE" and o_verdict == hv_str and n_matched >= need_matches),
                    "checks_matched": n_matched, "twin_boot_pass_rate": twin_boot})
  rqs_df = pd.DataFrame(rq_rows)
  return ParityResult(rqs=rqs_df, checks=pd.DataFrame(chk_rows), summary=_summarize(rqs_df, include_twin_boot=True), ceilings=ceilings)


def grade_views(rq_specs: Sequence[specs_lib.RQSpec], items: Sequence[Item],
                other_views: Sequence, *, ceilings: Mapping[tuple[str, str], float],
                profile: pd.DataFrame | None = None) -> ParityResult:
  """Grades RQs where the non-human side is a list of views (forecast samples):
  each check takes the modal conclusion across views (ties INCONCLUSIVE); RQs
  with a NotScorable check get status `not_scorable` (SPEC 6)."""
  items_by_study = _group_items(items)
  human_views = {sid: RespondentView(s_items, "human", profile=profile) for sid, s_items in items_by_study.items()}
  rq_rows, chk_rows, out_ceilings = [], [], {}
  def _meta(row: dict[str, Any], pr: float = math.nan, ms: float = math.nan, mfp: bool = False, n_v: int = len(other_views)) -> dict[str, Any]:
    return {**row, "pass_rate": pr, "modal_share": ms, "mean_forecast_pass": mfp, "num_valid_samples": n_v}
  for rq in rq_specs:
    key_rq = (rq.study_id, rq.rq_id)
    ceil = out_ceilings[key_rq] = float(ceilings.get(key_rq, math.nan))
    if rq.not_scored_reason:
      rq_rows.append(_meta(_empty_rq_row(rq, "not_scored", "NOT_SCORED", rq.not_scored_reason, ceil)))
      continue
    if (hv := human_views.get(rq.study_id)) is None:
      rq_rows.append(_meta(_empty_rq_row(rq, "error", "ERROR", f"Study {rq.study_id!r} has no encoded items.", ceil)))
      continue
    if not other_views:
      rq_rows.append(_meta(_empty_rq_row(rq, "not_scorable", "NOT_SCORABLE", "No forecast views provided.", ceil), n_v=0))
      continue
    try:
      sample_res = [[evaluate_check(chk, hv, ov) for chk in rq.checks] for ov in other_views]
    except NotScorable as exc:
      rq_rows.append(_meta(_empty_rq_row(rq, "not_scorable", "NOT_SCORABLE", str(exc), ceil)))
      continue
    except (KeyError, ValueError) as exc:
      rq_rows.append(_meta(_empty_rq_row(rq, "error", "ERROR", str(exc), ceil)))
      continue
    h_concls = [cr.human for cr in sample_res[0]]
    hv_str = _rq_verdict(h_concls, rq.min_checks_pass)
    h_state = "CONCLUSIVE" if hv_str in (TRUE, FALSE) else "INCONCLUSIVE"
    if h_state != "CONCLUSIVE":
      ceil = out_ceilings[key_rq] = math.nan
    n_s = len(sample_res)
    rq_chk_rows = []
    for j, chk in enumerate(rq.checks):
      top = Counter(sample_res[s][j].other for s in range(n_s)).most_common()
      modal_o = INCONCLUSIVE if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]
      fin = [sample_res[s][j].other_stat for s in range(n_s) if math.isfinite(sample_res[s][j].other_stat)]
      rq_chk_rows.append({"study_id": rq.study_id, "rq_id": rq.rq_id, "check_id": chk.check_id, "check_type": chk.check_type,
                          "human": h_concls[j], "other": modal_o, "human_stat": sample_res[0][j].human_stat,
                          "other_stat": float(np.mean(fin)) if fin else math.nan, "match": bool(h_concls[j] != INCONCLUSIVE and h_concls[j] == modal_o)})
    chk_rows.extend(rq_chk_rows)
    need_matches = min(rq.min_checks_pass, sum(hc != INCONCLUSIVE for hc in h_concls))
    tuples = [tuple(cr.other for cr in sr) for sr in sample_res]
    s_matches = [sum(cr.match for cr in sr) for sr in sample_res]
    s_verdicts = [_rq_verdict(tup, rq.min_checks_pass) for tup in tuples]
    s_passes = [h_state == "CONCLUSIVE" and sv == hv_str and nm >= need_matches for nm, sv in zip(s_matches, s_verdicts, strict=True)]
    counts = Counter(tuples)
    modal_count = max(counts.values())
    tied_indices = [tuples.index(tup) for tup, cnt in counts.items() if cnt == modal_count]
    tied_passes = {s_passes[idx] for idx in tied_indices}
    tied_verdicts = {s_verdicts[idx] for idx in tied_indices}
    tied_matches = {s_matches[idx] for idx in tied_indices}
    if len(tied_passes) == 1:
      rq_pass = next(iter(tied_passes))
      other_verdict = next(iter(tied_verdicts)) if len(tied_verdicts) == 1 else INCONCLUSIVE
      checks_matched = next(iter(tied_matches)) if len(tied_matches) == 1 else sum(r["match"] for r in rq_chk_rows)
    else:
      rq_pass = False
      other_verdict = INCONCLUSIVE
      checks_matched = sum(r["match"] for r in rq_chk_rows)
    mean_pass = rq_pass
    if all(isinstance(v, DistributionView) for v in other_views):
      shared = set.intersection(*(set(v._shares.keys()) for v in other_views))
      mv = DistributionView({k: np.mean([v._shares[k] for v in other_views], axis=0) for k in shared}, items_by_study[rq.study_id])
      try:
        m_crs = [evaluate_check(c, hv, mv) for c in rq.checks]
        mean_pass = bool(h_state == "CONCLUSIVE" and _rq_verdict([c.other for c in m_crs], rq.min_checks_pass) == hv_str
                         and sum(c.match for c in m_crs) >= need_matches)
      except NotScorable:
        mean_pass = False
    rq_rows.append(_meta({**_empty_rq_row(rq, "scored", h_state, "", ceil), "human_verdict": hv_str,
                          "other_verdict": other_verdict,
                          "pass": rq_pass, "checks_matched": checks_matched},
                         pr=float(np.mean(s_passes)) if h_state == "CONCLUSIVE" else math.nan, ms=modal_count / n_s, mfp=mean_pass))
  rqs_df = pd.DataFrame(rq_rows)
  return ParityResult(rqs=rqs_df, checks=pd.DataFrame(chk_rows), summary=_summarize(rqs_df, include_forecast=True), ceilings=out_ceilings)
