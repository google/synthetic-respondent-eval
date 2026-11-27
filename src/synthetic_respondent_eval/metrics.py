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
"""Key metrics with persona-cluster bootstrap CIs (SPEC section 3)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from synthetic_respondent_eval.data import CLOSED_TYPES, Item, likert_values

METRIC_COLUMNS = ("metric", "question_type", "bucket", "estimate", "ci_low", "ci_high",
                  "bootstrap_se", "bootstrap_bias", "n_items", "n_rows", "n_personas",
                  "n_items_uninformative", "n_boot_nonfinite")

_ZERO_TOL = 1e-12
_MIN_FIDELITY_ROWS = 5
_MIN_ANCHOR_GAP = 0.02
_MIN_REL_CEILING = 0.2
_MIN_BOOT_RESAMPLES = 20
_UNIT_INTERVAL_METRICS = frozenset({
    "twin_accuracy",
    "loo_crowd_accuracy",
    "shuffled_persona_accuracy",
    "jaccard",
    "twin_accuracy_zero_shot",
})


def _check_answers_shape(item: Item, answers: np.ndarray) -> np.ndarray:
  arr = np.asarray(answers, dtype=bool)
  if arr.shape != item.human.shape:
    raise ValueError(f"answers shape {arr.shape} != item.human {item.human.shape}")
  return arr


def _valid_mask(mat: np.ndarray, qtype: str) -> np.ndarray:
  return mat.any(axis=1) if qtype == "multi_select" else (mat.sum(axis=1) == 1)


def _seed_rng(payload: object, seed: int) -> np.random.Generator:
  raw = json.dumps({"payload": payload, "seed": seed}, separators=(",", ":"), ensure_ascii=False)
  digest = hashlib.sha256(raw.encode("utf-8")).digest()
  return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def _likert_kernel(options: Sequence[str]) -> np.ndarray:
  vals = likert_values(options)
  both = np.isfinite(vals[:, None]) & np.isfinite(vals[None, :])
  diff = np.abs(np.where(both, vals[:, None] - vals[None, :], 0.0))
  return np.where(both, 1.0 - diff, np.eye(len(options), dtype=float))


def row_accuracy(item: Item, answers: np.ndarray) -> np.ndarray:
  """Per-row accuracy of `answers` (same shape as `item.human`) vs humans (SPEC 3.1).

  Likert and categorical rows use the single True column; multi-select uses
  Hamming accuracy. Rows with no answer get NaN.
  """
  ans = _check_answers_shape(item, answers)
  n, k = item.human.shape
  out = np.full(n, math.nan, dtype=float)
  if item.qtype not in CLOSED_TYPES:
    raise ValueError(f"Unsupported closed question type {item.qtype!r}")
  if n == 0 or k == 0 or (item.qtype != "multi_select" and k < 2):
    return out
  valid = _valid_mask(item.human, item.qtype) & _valid_mask(ans, item.qtype)
  if item.qtype == "multi_select":
    out[valid] = 1.0 - np.mean(ans[valid] ^ item.human[valid], axis=1)
    return out
  h_idx, a_idx = np.argmax(item.human, axis=1), np.argmax(ans, axis=1)
  if item.qtype == "likert_ordinal":
    vals = likert_values(item.options)
    vh, va = vals[h_idx], vals[a_idx]
    both_ranked = valid & np.isfinite(vh) & np.isfinite(va)
    unranked = valid & ~both_ranked
    out[both_ranked] = 1.0 - np.abs(va[both_ranked] - vh[both_ranked])
    out[unranked] = (a_idx[unranked] == h_idx[unranked]).astype(float)
  else:
    out[valid] = (a_idx[valid] == h_idx[valid]).astype(float)
  return out


def jaccard(item: Item, answers: np.ndarray) -> np.ndarray:
  """Per-row Jaccard for multi-select items (1 when both sets are empty)."""
  ans = _check_answers_shape(item, answers)
  inter = np.sum(item.human & ans, axis=1, dtype=float)
  union = np.sum(item.human | ans, axis=1, dtype=float)
  return np.where(union == 0.0, 1.0, inter / np.where(union == 0.0, 1.0, union))


def loo_crowd_answers(item: Item) -> np.ndarray:
  """Leave-one-out crowd guess per human row as an option matrix (SPEC 3.2)."""
  n, k = item.human.shape
  out = np.zeros((n, k), dtype=bool)
  if item.qtype not in CLOSED_TYPES:
    raise ValueError(f"Unsupported closed question type {item.qtype!r}")
  if n < 2 or k == 0:
    return out
  valid = _valid_mask(item.human, item.qtype)
  if int(valid.sum()) < 2:
    return out
  v_idx = np.flatnonzero(valid)
  if item.qtype == "likert_ordinal":
    h_vals = np.argmax(item.human[v_idx], axis=1)
    h_mat = item.human[v_idx].astype(int)
    modal = np.argmax(h_mat.sum(axis=0)[None, :] - h_mat, axis=1)
    scale_vals = likert_values(item.options)
    row_scale = scale_vals[h_vals]
    is_ranked = np.isfinite(row_scale)
    n_ranked = int(is_ranked.sum())
    ranked_pos = np.flatnonzero(is_ranked)
    order = np.argsort(row_scale[ranked_pos], kind="stable")
    s_idx, s_val = h_vals[ranked_pos[order]], row_scale[ranked_pos[order]]
    m_others = len(v_idx) - 1
    n_ranked_others = n_ranked - is_ranked.astype(int)
    med = modal.copy()
    use_ranked = (2 * n_ranked_others >= m_others) & (n_ranked_others > 0)
    if n_ranked >= 1:
      med_u = s_idx[(n_ranked - 1) // 2]
      med_r = (np.where(row_scale <= s_val[(n_ranked - 2) // 2],
                        s_idx[(n_ranked - 2) // 2 + 1], s_idx[(n_ranked - 2) // 2])
               if n_ranked >= 2 else modal)
      med = np.where(use_ranked, np.where(is_ranked, med_r, med_u), modal)
    out[v_idx, med] = True
  elif item.qtype == "categorical_nominal":
    h_mat = item.human[v_idx].astype(int)
    out[v_idx, np.argmax(h_mat.sum(axis=0)[None, :] - h_mat, axis=1)] = True
  else:
    h_mat = item.human[v_idx].astype(int)
    out[v_idx] = (2 * (h_mat.sum(axis=0)[None, :] - h_mat)) > (len(v_idx) - 1)
  return out


def _similarity_vec(p: np.ndarray, p_h: np.ndarray, qtype: str) -> np.ndarray:
  if qtype == "multi_select":
    return 1.0 - np.mean(np.abs(p - p_h), axis=-1)
  sp, sph = p.sum(axis=-1, keepdims=True), p_h.sum(axis=-1, keepdims=True)
  pn = np.divide(p, np.where(sp > 0.0, sp, 1.0))
  phn = np.divide(p_h, np.where(sph > 0.0, sph, 1.0))
  bad = (sp[..., 0] <= 0.0) | (sph[..., 0] <= 0.0)
  if qtype == "likert_ordinal":
    out = 1.0 - np.mean(np.abs(np.cumsum(pn, axis=-1)[..., :-1] - np.cumsum(phn, axis=-1)[..., :-1]), axis=-1)
  elif qtype == "categorical_nominal":
    out = 1.0 - 0.5 * np.sum(np.abs(pn - phn), axis=-1)
  else:
    raise ValueError(f"Unsupported closed question type {qtype!r}")
  return np.where(bad, math.nan, out)


def similarity(p: np.ndarray, p_h: np.ndarray, qtype: str) -> float:
  """Crowd-fidelity similarity between two distributions (SPEC 3.3)."""
  pa, pha = np.asarray(p, dtype=float), np.asarray(p_h, dtype=float)
  if pa.shape != pha.shape or pa.ndim != 1:
    raise ValueError(f"Expected matching 1D arrays, got {pa.shape} and {pha.shape}")
  if len(pa) == 0 or (qtype != "multi_select" and len(pa) < 2):
    return math.nan
  return float(_similarity_vec(pa, pha, qtype))


def _spread_vec(counts: np.ndarray, n: np.ndarray | float, qtype: str) -> np.ndarray:
  c = np.asarray(counts, dtype=float)
  n_arr = np.asarray(n, dtype=float)[..., None]
  k = c.shape[-1]
  if k == 0 or (qtype != "multi_select" and k < 2):
    return np.zeros(c.shape[:-1], dtype=float)
  if qtype == "multi_select":
    c1 = np.clip(c, 0.0, np.maximum(n_arr, 0.0))
    c0 = np.maximum(n_arr - c1, 0.0)
    safe_n = np.where(n_arr > 0.0, n_arr, 1.0)
    p1, p0 = c1 / safe_n, c0 / safe_n
    h1 = np.where(c1 > 0.0, p1 * np.log(np.where(p1 > 0.0, p1, 1.0)), 0.0)
    h0 = np.where(c0 > 0.0, p0 * np.log(np.where(p0 > 0.0, p0, 1.0)), 0.0)
    m_nz = (c1 > 0.0).astype(float) + (c0 > 0.0).astype(float)
    s_opt = (-(h1 + h0) + (m_nz - 1.0) / (2.0 * safe_n)) / math.log(2.0)
    return np.where(n_arr[..., 0] > 0.0, np.mean(s_opt, axis=-1), 0.0)
  if qtype in ("likert_ordinal", "categorical_nominal"):
    tot = c.sum(axis=-1, keepdims=True)
    safe_tot = np.where(tot > 0.0, tot, 1.0)
    safe_n = np.where(n_arr > 0.0, n_arr, safe_tot)
    probs = c / safe_tot
    h_plug = -np.sum(np.where(c > 0.0, probs * np.log(np.where(probs > 0.0, probs, 1.0)), 0.0), axis=-1)
    h_mm = h_plug + ((c > 0.0).sum(axis=-1).astype(float) - 1.0) / (2.0 * safe_n[..., 0])
    return np.where((n_arr[..., 0] > 0.0) & (tot[..., 0] > 0.0), h_mm / math.log(k), 0.0)
  raise ValueError(f"Unsupported closed question type {qtype!r}")


def spread(counts: np.ndarray, n: int, qtype: str) -> float:
  """Miller-Madow corrected normalized entropy (SPEC 3.4)."""
  c = np.asarray(counts, dtype=float)
  if c.ndim != 1:
    raise ValueError(f"Expected 1D counts array, got shape {c.shape}")
  return 0.0 if n <= 0 else float(_spread_vec(c, float(n), qtype))


def _canonical_personas(items: Sequence[Item]) -> tuple[dict[tuple[str, str], int],
                                                       list[tuple[np.ndarray, object]]]:
  """Orders personas within each study canonically by sorted-option content signature, then user_id."""
  by_study_items: dict[str, list[Item]] = {}
  for it in items:
    by_study_items.setdefault(it.study_id, []).append(it)

  study_sigs: dict[str, tuple[list[str], dict[str, tuple]]] = {}
  for sid, s_items in by_study_items.items():
    buckets: dict[tuple, list[tuple[Item, dict[str, int], list[int]]]] = {}
    for it in s_items:
      opt_order = sorted(range(it.k), key=lambda j: it.options[j])
      h_s, t_s = it.human[:, opt_order], it.twin[:, opt_order]
      row_sigs = tuple(sorted(
          (tuple(h_s[i].tolist()), tuple(t_s[i].tolist()), bool(it.twin_valid[i]))
          for i in range(len(it.users))
      ))
      ck = (
          it.qtype,
          tuple(it.options[j] for j in opt_order),
          tuple(int(h_s[:, j].sum()) for j in range(it.k)),
          row_sigs,
      )
      lk = {u: i for i, u in enumerate(it.users)}
      buckets.setdefault(ck, []).append((it, lk, opt_order))

    ordered_buckets = [buckets[ck] for ck in sorted(buckets)]
    uniq_u = sorted({u for it in s_items for u in it.users})
    sigs: dict[str, tuple] = {}
    for u in uniq_u:
      sigs[u] = tuple(
          tuple(sorted(
              (1, it.human[lk[u], opt_order].tolist(), it.twin[lk[u], opt_order].tolist(),
               bool(it.twin_valid[lk[u]]))
              if u in lk else (0,)
              for it, lk, opt_order in b_items
          ))
          for b_items in ordered_buckets
      )
    canon_u = sorted(uniq_u, key=lambda u: (sigs[u], u))
    study_sigs[sid] = (canon_u, sigs)

  # Order studies canonically by content so study renaming preserves everything.
  canon_studies = sorted(
      study_sigs,
      key=lambda sid: ([study_sigs[sid][1][u] for u in study_sigs[sid][0]], sid),
  )
  p_map: dict[tuple[str, str], int] = {}
  groups: list[tuple[np.ndarray, object]] = []
  pos = 0
  for sid in canon_studies:
    canon_u, sigs = study_sigs[sid]
    for u in canon_u:
      p_map[(sid, u)] = pos
      pos += 1
    groups.append((np.arange(pos - len(canon_u), pos, dtype=int), [sigs[u] for u in canon_u]))
  return p_map, groups


def _bootstrap_weights(groups: list[tuple[np.ndarray, object]], n_personas: int, n_resamples: int,
                       seed: int) -> np.ndarray:
  ones = np.ones((1, n_personas), dtype=float)
  if n_resamples <= 0 or n_personas < 2:
    return ones
  w = np.zeros((n_resamples, n_personas), dtype=float)
  for idx, sig_list in groups:
    n_s = len(idx)
    if n_s == 0:
      continue
    s_rng = _seed_rng(sig_list, seed)
    draws = s_rng.integers(0, n_s, size=(n_resamples, n_s))
    offs = (np.arange(n_resamples) * n_s)[:, None] + draws
    w[:, idx] = np.bincount(offs.ravel(), minlength=n_resamples * n_s).reshape(n_resamples, n_s).astype(float)
  return np.vstack([ones, w])


def _metric_row(metric: str, qtype: str, bucket: str, vals: np.ndarray,
                n_items: int, n_rows: int, n_personas: int,
                n_uninf: int = 0) -> dict[str, Any]:
  est, boot = float(vals[0]), vals[1:]
  n_boot = int(boot.size)
  finite_mask = np.isfinite(boot) if n_boot else np.empty(0, dtype=bool)
  n_nonfinite = n_boot - int(finite_mask.sum()) if n_boot else 0
  fin = boot[finite_mask] if n_boot else np.empty(0, dtype=float)
  if math.isfinite(est) and fin.size >= _MIN_BOOT_RESAMPLES:
    se = float(np.std(fin, ddof=1))
    bias = float(np.mean(fin) - est)
    if n_nonfinite <= 0.05 * n_boot:
      lo, hi = est - 1.96 * se, est + 1.96 * se
      if metric in _UNIT_INTERVAL_METRICS:
        lo, hi = max(0.0, lo), min(1.0, hi)
    else:
      lo, hi = math.nan, math.nan
  else:
    lo, hi, se, bias = math.nan, math.nan, math.nan, math.nan
  return {"metric": metric, "question_type": qtype, "bucket": bucket, "estimate": est,
          "ci_low": lo, "ci_high": hi, "bootstrap_se": se, "bootstrap_bias": bias,
          "n_items": int(n_items), "n_rows": int(n_rows), "n_personas": int(n_personas),
          "n_items_uninformative": int(n_uninf), "n_boot_nonfinite": int(n_nonfinite)}


def _prep_item(item: Item, p_map: dict[tuple[str, str], int], ref_item: Item | None,
               ceil_resamples: int, seed: int) -> dict[str, Any]:
  p_idx = np.array([p_map[(item.study_id, u)] for u in item.users], dtype=int)
  h_valid = _valid_mask(item.human, item.qtype)
  t_valid = h_valid & np.asarray(item.twin_valid, dtype=bool) & _valid_mask(item.twin, item.qtype)

  t_acc = row_accuracy(item, item.twin)
  t_acc[~t_valid] = math.nan
  j_acc = jaccard(item, item.twin) if item.qtype == "multi_select" else np.full(len(p_idx), math.nan)
  j_acc[~t_valid] = math.nan

  r_order = np.empty(0, dtype=int)
  likert_ker = None
  sim_qtype = item.qtype
  if item.qtype == "likert_ordinal":
    svals = likert_values(item.options)
    rk_idx = np.flatnonzero(np.isfinite(svals))
    r_order = rk_idx[np.argsort(svals[rk_idx], kind="stable")]
    likert_ker = _likert_kernel(item.options)
    if np.isnan(svals).any():
      sim_qtype = "categorical_nominal"

  pool_src = ref_item if ref_item is not None else item
  pool_h = pool_src.human[_valid_mask(pool_src.human, item.qtype)]
  n_t = int(t_valid.sum())
  p_fixed, s_fixed, f_ceil, e_ceil = None, math.nan, math.nan, math.nan
  cf_gap, sf_gap = math.nan, math.nan

  if n_t > 0 and len(pool_h) > 0:
    p_pool = pool_h.mean(axis=0)
    s_pool = float(_spread_vec(pool_h.sum(axis=0), float(len(pool_h)), item.qtype))
    if ref_item is not None:
      p_fixed, s_fixed = p_pool, s_pool

    sorted_idx = sorted(range(item.k), key=lambda j: pool_src.options[j])
    inv_idx = np.argsort(sorted_idx)
    counts_sorted = pool_h.sum(axis=0)[sorted_idx].astype(int).tolist()
    item_rng = _seed_rng({
        "qtype": item.qtype, "options": [pool_src.options[j] for j in sorted_idx],
        "counts": counts_sorted, "n_h": len(pool_h), "n_t": n_t,
    }, seed)

    b_c = max(ceil_resamples, 1)
    p_sorted = p_pool[sorted_idx]
    if item.qtype == "multi_select":
      p_c = np.clip(p_sorted, 0.0, 1.0)
      c_a_s = item_rng.binomial(n_t, p_c, size=(b_c, item.k)).astype(float)
      c_b_s = item_rng.binomial(n_t, p_c, size=(b_c, item.k)).astype(float)
    else:
      probs = p_sorted / max(float(p_sorted.sum()), _ZERO_TOL)
      c_a_s = item_rng.multinomial(n_t, probs, size=b_c).astype(float)
      c_b_s = item_rng.multinomial(n_t, probs, size=b_c).astype(float)
    c_a, c_b = c_a_s[:, inv_idx], c_b_s[:, inv_idx]
    f_ceil = float(np.mean(_similarity_vec(c_a / float(n_t), c_b / float(n_t), sim_qtype)))
    n_vec = np.full(b_c, float(n_t))
    e_ceil = float(np.mean(np.abs(_spread_vec(c_a, n_vec, item.qtype) - _spread_vec(c_b, n_vec, item.qtype))))
    uni_pool = (np.full(item.k, float(np.mean(p_pool)))
                if item.qtype == "multi_select" else np.full(item.k, 1.0 / item.k))
    f_uni_full = float(_similarity_vec(uni_pool, p_pool, sim_qtype))
    cf_gap, sf_gap = f_ceil - f_uni_full, s_pool - e_ceil

  return {"qtype": item.qtype, "sim_qtype": sim_qtype, "k": item.k, "p_idx": p_idx,
          "h_valid": h_valid, "t_valid": t_valid, "n_t": n_t,
          "h_mat": item.human.astype(float), "t_mat": item.twin.astype(float),
          "t_acc": t_acc, "j_acc": j_acc, "r_order": r_order, "likert_ker": likert_ker,
          "p_fixed": p_fixed, "s_fixed": s_fixed, "f_ceil": f_ceil, "e_ceil": e_ceil,
          "cf_gap": cf_gap, "sf_gap": sf_gap,
          "u_floor": np.full(item.k, 1.0 / item.k)}


def _loo_item_sums(r: dict[str, Any], wh: np.ndarray, h_sub: np.ndarray,
                   t_in_h: np.ndarray | None,
                   t_acc_in_h: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Vectorized per-resample LOO sum/den and twin_valid lift sum/den excluding all copies of i."""
  n_eval, n_h = wh.shape
  sh = wh.sum(axis=1)
  ch = wh @ h_sub
  qt = str(r["qtype"])
  h_idx = np.argmax(h_sub, axis=1) if qt != "multi_select" else None
  r_order: np.ndarray = r["r_order"]  # type: ignore[assignment]
  ker: np.ndarray | None = r["likert_ker"]  # type: ignore[assignment]

  loo_num, loo_den = np.zeros(n_eval), np.zeros(n_eval)
  lift_num, lift_den = np.zeros(n_eval), np.zeros(n_eval)
  chunk = 256
  for i0 in range(0, n_h, chunk):
    s = slice(i0, min(i0 + chunk, n_h))
    wb = wh[:, s]
    hb = h_sub[s, :]
    m_other = sh[:, None] - wb
    c_loo = ch[:, None, :] - wb[:, :, None] * hb[None, :, :]
    ok = (wb > 0.0) & (m_other > 0.0)
    if qt == "multi_select":
      acc = np.mean(((2.0 * c_loo) > m_other[:, :, None]) == (hb[None, :, :] > 0.5), axis=-1)
    else:
      modal = np.argmax(c_loo, axis=-1)
      if qt == "categorical_nominal":
        acc = (modal == h_idx[s][None, :]).astype(float)  # type: ignore[index]
      else:
        if r_order.size > 0:
          c_rk = c_loo[:, :, r_order]
          n_rk = c_rk.sum(axis=-1)
          rk_guess = r_order[np.argmax(np.cumsum(c_rk, axis=-1) >= ((n_rk + 1) // 2)[:, :, None], axis=-1)]
          guess = np.where((2 * n_rk >= m_other) & (n_rk > 0), rk_guess, modal)
        else:
          guess = modal
        acc = ker[h_idx[s][None, :], guess]  # type: ignore[index]
    w_ok = np.where(ok, wb, 0.0)
    loo_num += np.sum(w_ok * acc, axis=1)
    loo_den += np.sum(w_ok, axis=1)
    if t_in_h is not None and t_acc_in_h is not None:
      tm = t_in_h[s]
      if tm.any():
        wt_ok = w_ok[:, tm]
        lift_num += np.sum(wt_ok * (t_acc_in_h[s][tm][None, :] - acc[:, tm]), axis=1)
        lift_den += np.sum(wt_ok, axis=1)
  return loo_num, loo_den, lift_num, lift_den


def _eval_acc_metrics(recs: list[dict[str, Any]], w_all: np.ndarray,
                      n_personas: int) -> dict[str, tuple[np.ndarray, int, int, int]]:
  n_eval = w_all.shape[0]
  sums = {k: np.zeros(n_personas, dtype=float) for k in ("ct", "twin", "jacc")}
  meta: dict[str, list[Any]] = {k: [0, 0, set()] for k in ("h", "t", "lift")}
  loo_num, loo_den = np.zeros(n_eval), np.zeros(n_eval)
  lift_num, lift_den = np.zeros(n_eval), np.zeros(n_eval)
  shuf_num, shuf_den = np.zeros(n_eval), np.zeros(n_eval)

  for r in recs:
    p_idx, h_valid, t_valid = r["p_idx"], r["h_valid"], r["t_valid"]  # type: ignore[assignment]
    t_acc, j_acc = r["t_acc"], r["j_acc"]  # type: ignore[assignment]
    h_sub = r["h_mat"][h_valid]  # type: ignore[index]
    n_h = int(h_valid.sum())
    has_t = bool(t_valid.any())

    if n_h >= 2:
      meta["h"][0] += 1
      meta["h"][1] += n_h
      meta["h"][2].update(p_idx[h_valid].tolist())
      t_in_h = t_valid[h_valid] if has_t else None
      t_acc_in_h = t_acc[h_valid] if has_t else None
      lh, ld, lfn, lfd = _loo_item_sums(r, w_all[:, p_idx[h_valid]], h_sub, t_in_h, t_acc_in_h)
      loo_num += lh
      loo_den += ld
      if has_t:
        meta["lift"][0] += 1
        meta["lift"][1] += int(t_valid.sum())
        meta["lift"][2].update(p_idx[t_valid].tolist())
        lift_num += lfn
        lift_den += lfd

    if has_t:
      pv = p_idx[t_valid]
      wt = w_all[:, pv]
      t_h_sub = r["h_mat"][t_valid]  # type: ignore[index]
      meta["t"][0] += 1
      meta["t"][1] += len(pv)
      meta["t"][2].update(pv.tolist())
      sums["ct"] += np.bincount(pv, minlength=n_personas).astype(float)
      sums["twin"] += np.bincount(pv, weights=t_acc[t_valid], minlength=n_personas)
      if r["qtype"] == "multi_select":
        sums["jacc"] += np.bincount(pv, weights=j_acc[t_valid], minlength=n_personas)
      sw = wt.sum(axis=1)
      safe_sw = np.where(sw > 0.0, sw, 1.0)[:, None]
      ph, pt = (wt @ t_h_sub) / safe_sw, (wt @ r["t_mat"][t_valid]) / safe_sw  # type: ignore[index, operator]
      qt = str(r["qtype"])
      if qt == "categorical_nominal":
        sh_q = np.sum(ph * pt, axis=1)
      elif qt == "likert_ordinal":
        sh_q = np.sum((ph @ r["likert_ker"]) * pt, axis=1)  # type: ignore[operator]
      else:
        sh_q = np.mean(ph * pt + (1.0 - ph) * (1.0 - pt), axis=1)
      shuf_num += np.where(sw > 0.0, sw * sh_q, 0.0)
      shuf_den += sw

  def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), math.nan)

  out: dict[str, tuple[np.ndarray, int, int, int]] = {}
  if meta["t"][1] > 0:
    nt, rt, pt_s = meta["t"][0], meta["t"][1], len(meta["t"][2])
    tv, sv = _ratio(w_all @ sums["twin"], w_all @ sums["ct"]), _ratio(shuf_num, shuf_den)
    out["twin_accuracy"] = (tv, nt, rt, pt_s)
    out["shuffled_persona_accuracy"] = (sv, nt, rt, pt_s)
    out["persona_lift_vs_shuffled"] = (tv - sv, nt, rt, pt_s)
    if all(r["qtype"] == "multi_select" for r in recs):
      out["jaccard"] = (_ratio(w_all @ sums["jacc"], w_all @ sums["ct"]), nt, rt, pt_s)
  if meta["h"][1] > 0:
    out["loo_crowd_accuracy"] = (_ratio(loo_num, loo_den), meta["h"][0], meta["h"][1], len(meta["h"][2]))
  if meta["lift"][1] > 0:
    out["persona_lift"] = (_ratio(lift_num, lift_den), meta["lift"][0], meta["lift"][1], len(meta["lift"][2]))
  return out


def _eval_fidelity(recs: list[dict[str, Any]], w_all: np.ndarray,
                   has_ref: bool) -> dict[str, tuple[np.ndarray, int, int, int, int]]:
  if not recs:
    return {}
  eligible = [r for r in recs if int(r["n_t"]) >= _MIN_FIDELITY_ROWS  # type: ignore[arg-type]
              and (not has_ref or r["p_fixed"] is not None)]
  n_eval = w_all.shape[0]

  def _run(is_spread: bool) -> tuple[np.ndarray, int, int, int, int]:
    if not eligible:
      return np.full(n_eval, math.nan), 0, 0, 0, 0
    gap_key = "sf_gap" if is_spread else "cf_gap"
    uninf = sum(1 for r in eligible
                if not math.isfinite(float(r[gap_key])) or float(r[gap_key]) < _MIN_ANCHOR_GAP)  # type: ignore[arg-type]
    num, den, cnt = np.zeros(n_eval), np.zeros(n_eval), np.zeros(n_eval)
    n_rows, pers = 0, set()
    for r in eligible:
      p_idx, t_valid, h_valid = r["p_idx"], r["t_valid"], r["h_valid"]  # type: ignore[assignment]
      qt, sim_qt = str(r["qtype"]), str(r["sim_qtype"])
      n_rows += int(t_valid.sum())
      pers.update(p_idx[t_valid].tolist())
      wt = w_all[:, p_idx[t_valid]]
      swt = wt.sum(axis=1)
      ct = wt @ r["t_mat"][t_valid]  # type: ignore[index]
      pt = ct / np.where(swt > 0.0, swt, 1.0)[:, None]
      if r["p_fixed"] is not None:
        ph = np.broadcast_to(r["p_fixed"][None, :], pt.shape)  # type: ignore[index]
        sh_val, ok = np.full(n_eval, float(r["s_fixed"])), swt > 0.0  # type: ignore[arg-type]
      else:
        wh = w_all[:, p_idx[h_valid]]
        swh = wh.sum(axis=1)
        ch = wh @ r["h_mat"][h_valid]  # type: ignore[index]
        ph, sh_val = ch / np.where(swh > 0.0, swh, 1.0)[:, None], _spread_vec(ch, swh, qt)
        ok = (swt > 0.0) & (swh > 0.0)
      if is_spread:
        e_t = np.abs(_spread_vec(ct, swt, qt) - sh_val)
        num += np.where(ok, sh_val - e_t, 0.0)
        den += np.where(ok, sh_val - float(r["e_ceil"]), 0.0)  # type: ignore[arg-type]
        cnt += ok.astype(float)
      else:
        f_t = _similarity_vec(pt, ph, sim_qt)
        uni = (np.broadcast_to(np.mean(ph, axis=-1, keepdims=True), ph.shape)
               if qt == "multi_select" else r["u_floor"][None, :])  # type: ignore[index]
        f_uni = _similarity_vec(uni, ph, sim_qt)
        ok_cf = ok & np.isfinite(f_t) & np.isfinite(f_uni)
        num += np.where(ok_cf, f_t - f_uni, 0.0)
        den += np.where(ok_cf, float(r["f_ceil"]) - f_uni, 0.0)  # type: ignore[arg-type]
        cnt += ok_cf.astype(float)
    m_den = np.where(cnt > 0.0, den / np.where(cnt > 0.0, cnt, 1.0), math.nan)
    good = (cnt > 0.0) & (m_den >= _MIN_ANCHOR_GAP)
    vec = np.where(good, num / np.where(good, den, 1.0), math.nan)
    return vec, len(eligible), n_rows, len(pers), uninf

  return {"crowd_fidelity": _run(False), "spread_fidelity": _run(True)}


def _weighted_pearson(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  s = w.sum(axis=1)
  safe_s = np.where(s > 0.0, s, 1.0)
  mx, my = (w @ x) / safe_s, (w @ y) / safe_s
  vx = np.maximum((w @ (x * x)) / safe_s - mx * mx, 0.0)
  vy = np.maximum((w @ (y * y)) / safe_s - my * my, 0.0)
  cov = (w @ (x * y)) / safe_s - mx * my
  ok = (s >= 2.0) & (vx > _ZERO_TOL) & (vy > _ZERO_TOL)
  return np.where(ok, cov / np.sqrt(np.where(ok, vx * vy, 1.0)), math.nan), ok


def _vec_corr(rx: np.ndarray, ry: np.ndarray, *, zero_if_all_zero: bool = False) -> np.ndarray:
  ok = np.isfinite(rx) & np.isfinite(ry)
  cnt = ok.sum(axis=1)
  safe_c = np.where(cnt > 0, cnt, 1)
  ax, ay = np.where(ok, rx, 0.0), np.where(ok, ry, 0.0)
  dx = np.where(ok, ax - (ax.sum(axis=1) / safe_c)[:, None], 0.0)
  dy = np.where(ok, ay - (ay.sum(axis=1) / safe_c)[:, None], 0.0)
  vx, vy, cov = np.sum(dx * dx, axis=1), np.sum(dy * dy, axis=1), np.sum(dx * dy, axis=1)
  good = (cnt >= 3) & (vx > _ZERO_TOL) & (vy > _ZERO_TOL)
  r = np.where(good, cov / np.sqrt(np.where(good, vx * vy, 1.0)), math.nan)
  if zero_if_all_zero:
    r = np.where((cnt >= 3) & (vx > _ZERO_TOL) & np.all(np.where(ok, ry == 0.0, True), axis=1), 0.0, r)
  return r


def _user_likert_vals(item: Item, *, twin: bool = True) -> dict[str, tuple[float, float]]:
  vals = likert_values(item.options)
  hv, tv = vals[np.argmax(item.human, axis=1)], vals[np.argmax(item.twin, axis=1)]
  ok = _valid_mask(item.human, "likert_ordinal") & np.isfinite(hv)
  if twin:
    ok = ok & _valid_mask(item.twin, "likert_ordinal") & np.asarray(item.twin_valid, dtype=bool) & np.isfinite(tv)
  return {u: (float(h_i), float(t_i))
          for u, h_i, t_i, v_i in zip(item.users, hv, tv, ok, strict=True) if v_i}


def _eval_relationship_fidelity(items: Sequence[Item], p_map: dict[tuple[str, str], int],
                                w_all: np.ndarray, ceil_resamples: int, seed: int,
                                ref_map: dict[tuple[str, str], Item] | None) -> dict[str, tuple[np.ndarray, int, int, int]]:
  likert = [it for it in items if it.qtype == "likert_ordinal" and it.k >= 2]
  if len(likert) < 2:
    return {}
  by_study: dict[str, list[Item]] = {}
  for it in likert:
    by_study.setdefault(it.study_id, []).append(it)

  pairs: list[tuple] = []
  study_vals: dict[tuple[str, str], dict[str, dict[str, tuple[float, float]]]] = {}
  for sid, s_items in sorted(by_study.items()):
    if len(s_items) < 2:
      continue
    vals = {it.key: _user_likert_vals(it, twin=True) for it in s_items}
    rvals = {it.key: _user_likert_vals(ref_map[(sid, it.key)], twin=False)
             for it in s_items if ref_map and (sid, it.key) in ref_map}
    study_vals[(sid, "main")] = vals
    study_vals[(sid, "ref")] = rvals
    for i, a in enumerate(s_items):
      for b_it in s_items[i + 1:]:
        common = sorted(set(vals[a.key]) & set(vals[b_it.key]))
        if len(common) < 5:
          continue
        tx = np.array([vals[a.key][u][1] for u in common])
        ty = np.array([vals[b_it.key][u][1] for u in common])
        p_idx = np.array([p_map[(sid, u)] for u in common], dtype=int)
        if ref_map is not None and a.key in rvals and b_it.key in rvals:
          rc = sorted(set(rvals[a.key]) & set(rvals[b_it.key]))
          if len(rc) < 5:
            continue
          rx = np.array([rvals[a.key][u][0] for u in rc])
          ry = np.array([rvals[b_it.key][u][0] for u in rc])
          if np.std(rx) <= _ZERO_TOL or np.std(ry) <= _ZERO_TOL:
            continue
          r_fix = float(np.corrcoef(rx, ry)[0, 1])
          pairs.append((sid, "ref", a.key, b_it.key, rc, p_idx, rx, ry, tx, ty, r_fix))
        else:
          hx = np.array([vals[a.key][u][0] for u in common])
          hy = np.array([vals[b_it.key][u][0] for u in common])
          if np.std(hx) <= _ZERO_TOL or np.std(hy) <= _ZERO_TOL:
            continue
          pairs.append((sid, "main", a.key, b_it.key, common, p_idx, hx, hy, tx, ty, math.nan))
  if len(pairs) < 3:
    return {}

  # Content-seeded per-(study, source) canonical ceiling weights from the panel r_h came from.
  canon_map: dict[tuple[str, str, str], int] = {}
  canon_groups: list[tuple[np.ndarray, object]] = []
  n_canon = 0
  for sid, src_tag in sorted({(p[0], p[1]) for p in pairs}):
    src_vals = study_vals[(sid, src_tag)]
    uniq_u = sorted({u for p in pairs if (p[0], p[1]) == (sid, src_tag) for u in p[4]})
    buckets: dict[tuple, list[Item]] = {}
    for x in by_study[sid]:
      if x.key in src_vals:
        src_x = ref_map[(sid, x.key)] if src_tag == "ref" and ref_map is not None else x
        opt_order = sorted(range(src_x.k), key=lambda j: src_x.options[j])
        ck = (
            tuple(src_x.options[j] for j in opt_order),
            tuple(int(src_x.human[:, j].sum()) for j in opt_order),
            tuple(sorted(v[0] for v in src_vals[x.key].values())),
        )
        buckets.setdefault(ck, []).append(x)
    ordered_buckets = [buckets[ck] for ck in sorted(buckets)]
    sigs = {
        u: tuple(
            tuple(sorted(src_vals[it.key].get(u, (-1.0, -1.0))[0] for it in b_items))
            for b_items in ordered_buckets
        )
        for u in uniq_u
    }
    canon_u = sorted(uniq_u, key=lambda u: (sigs[u], u))
    canon_map.update({(sid, src_tag, u): n_canon + idx for idx, u in enumerate(canon_u)})
    canon_groups.append((np.arange(n_canon, n_canon + len(canon_u), dtype=int), [sigs[u] for u in canon_u]))
    n_canon += len(canon_u)

  w_ceil = _bootstrap_weights(canon_groups, n_canon, max(ceil_resamples, 1), seed)[1:]
  rh_full = np.array([p[10] if math.isfinite(p[10]) else float(np.corrcoef(p[6], p[7])[0, 1]) for p in pairs])
  rhb_mat = np.column_stack([
      _weighted_pearson(w_ceil[:, np.array([canon_map[(p[0], p[1], u)] for u in p[4]], dtype=int)], p[6], p[7])[0]
      for p in pairs
  ])
  ceil_draws = _vec_corr(np.broadcast_to(rh_full[None, :], rhb_mat.shape), rhb_mat)
  finite_ceil = ceil_draws[np.isfinite(ceil_draws)]
  ceiling = float(np.mean(finite_ceil)) if finite_ceil.size else math.nan

  n_eval = w_all.shape[0]
  rh_mat, rt_inc, rt_drop = np.empty((n_eval, len(pairs))), np.empty((n_eval, len(pairs))), np.empty((n_eval, len(pairs)))
  for k_p, (_, _, _, _, _, p_idx, hx, hy, tx, ty, r_fix) in enumerate(pairs):
    rh_b, ok_h = ((np.full(n_eval, r_fix), np.ones(n_eval, dtype=bool))
                  if math.isfinite(r_fix) else _weighted_pearson(w_all[:, p_idx], hx, hy))
    rt_b, ok_t = _weighted_pearson(w_all[:, p_idx], tx, ty)
    rh_mat[:, k_p] = np.where(ok_h, rh_b, math.nan)
    rt_drop[:, k_p] = np.where(ok_h & ok_t, rt_b, math.nan)
    rt_inc[:, k_p] = np.where(ok_h, np.where(ok_t, rt_b, 0.0), math.nan)

  if not math.isfinite(ceiling) or ceiling < _MIN_REL_CEILING:
    nan_vec = np.full(n_eval, math.nan)
    inc_vec, drop_vec = nan_vec, nan_vec
  else:
    inc_vec = _vec_corr(rh_mat, rt_inc, zero_if_all_zero=True) / ceiling
    drop_vec = _vec_corr(rh_mat, rt_drop) / ceiling

  def _counts(keep: list[tuple]) -> tuple[int, int, int]:
    keys = {(p[0], p[2]) for p in keep} | {(p[0], p[3]) for p in keep}
    rows, users_s = 0, set()
    for it in likert:
      if (it.study_id, it.key) in keys:
        ok = _valid_mask(it.human, it.qtype) & _valid_mask(it.twin, it.qtype) & np.asarray(it.twin_valid, dtype=bool)
        rows += int(ok.sum())
        users_s.update(p_map[(it.study_id, u)] for u, v in zip(it.users, ok, strict=True) if v)
    return len(keys), rows, len(users_s)

  return {
      "relationship_fidelity_incl_collapsed": (inc_vec, *_counts(pairs)),
      "relationship_fidelity": (drop_vec, *_counts(
          [p for p, rt in zip(pairs, rt_drop[0], strict=True) if math.isfinite(rt)])),
  }


def compute_key_metrics(items: Sequence[Item], *, reference: Sequence[Item] | None = None,
                        bucket: str = "headline", n_resamples: int = 500,
                        ceil_resamples: int = 200, seed: int = 0) -> pd.DataFrame:
  """Persona lift, shuffled baseline, crowd, spread, and relationship fidelity.

  Returns rows with METRIC_COLUMNS for each metric x question type (plus a
  pooled `all_closed` row where defined). `reference` items, when given,
  replace the human distribution and ceiling resampling pool (fixed reference
  panel). Metric names: twin_accuracy, loo_crowd_accuracy, persona_lift,
  shuffled_persona_accuracy, persona_lift_vs_shuffled, crowd_fidelity,
  spread_fidelity, relationship_fidelity_incl_collapsed,
  relationship_fidelity, jaccard (multi-select only).
  """
  closed = sorted((it for it in items if it.qtype in CLOSED_TYPES), key=lambda it: (it.study_id, it.key))
  if not closed:
    return pd.DataFrame(columns=list(METRIC_COLUMNS))

  ref_map = {(it.study_id, it.key): it for it in reference} if reference is not None else None
  p_map, study_groups = _canonical_personas(closed)
  n_personas = len(p_map)
  prepped = [_prep_item(it, p_map, ref_map.get((it.study_id, it.key)) if ref_map else None,
                        ceil_resamples, seed) for it in closed]
  w_all = _bootstrap_weights(study_groups, n_personas, n_resamples, seed)

  present_qtypes = [qt for qt in CLOSED_TYPES if any(r["qtype"] == qt for r in prepped)]
  rows: list[dict[str, Any]] = []
  for qt in (*present_qtypes, "all_closed"):
    sub = prepped if qt == "all_closed" else [r for r in prepped if r["qtype"] == qt]
    for m_name, args in _eval_acc_metrics(sub, w_all, n_personas).items():
      rows.append(_metric_row(m_name, qt, bucket, *args))
    for m_name, (vals, n_it, n_rw, n_p, n_un) in _eval_fidelity(sub, w_all, ref_map is not None).items():
      rows.append(_metric_row(m_name, qt, bucket, vals, n_it, n_rw, n_p, n_un))
    if qt == "likert_ordinal":
      for m_name, args in _eval_relationship_fidelity(
          closed, p_map, w_all, ceil_resamples, seed, ref_map).items():
        rows.append(_metric_row(m_name, qt, bucket, *args))

  return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def _align_item_options(it: Item, target_options: tuple[str, ...]) -> Item | None:
  if it.options == target_options:
    return it
  if len(it.options) != len(target_options) or set(it.options) != set(target_options):
    return None
  idx_map = {opt: j for j, opt in enumerate(it.options)}
  perm = [idx_map[opt] for opt in target_options]
  return Item(
      study_id=it.study_id, key=it.key, question_id=it.question_id, qtype=it.qtype,
      options=target_options, users=it.users,
      human=it.human[:, perm], twin=it.twin[:, perm], twin_valid=it.twin_valid,
  )


def _pair_arm_items(it_t: Item, it_z: Item) -> tuple[Item, Item] | None:
  it_z_al = _align_item_options(it_z, it_t.options)
  if it_z_al is None:
    return None
  t_ok = _valid_mask(it_t.human, it_t.qtype) & np.asarray(it_t.twin_valid, dtype=bool) & _valid_mask(it_t.twin, it_t.qtype)
  z_ok = _valid_mask(it_z_al.human, it_z_al.qtype) & np.asarray(it_z_al.twin_valid, dtype=bool) & _valid_mask(it_z_al.twin, it_z_al.qtype)
  z_pos = {u: i for i, u in enumerate(it_z_al.users)}
  t_idx, z_idx = [], []
  for i, u in enumerate(it_t.users):
    j = z_pos.get(u)
    if t_ok[i] and j is not None and z_ok[j]:
      t_idx.append(i)
      z_idx.append(j)
  if not t_idx:
    return None
  users = tuple(it_t.users[i] for i in t_idx)
  valid = np.ones(len(t_idx), dtype=bool)
  h_sub = it_t.human[t_idx]
  p_t = Item(study_id=it_t.study_id, key=it_t.key, question_id=it_t.question_id, qtype=it_t.qtype,
             options=it_t.options, users=users, human=h_sub, twin=it_t.twin[t_idx], twin_valid=valid)
  p_z = Item(study_id=it_t.study_id, key=it_t.key, question_id=it_t.question_id, qtype=it_t.qtype,
             options=it_t.options, users=users, human=h_sub, twin=it_z_al.twin[z_idx], twin_valid=valid)
  return p_t, p_z


def zero_shot_lift(items: Sequence[Item], zero_shot_items: Sequence[Item], *,
                   n_resamples: int = 500, seed: int = 0) -> pd.DataFrame:
  """Twin minus zero-shot for accuracy, persona lift, crowd and spread fidelity,
  with paired persona-cluster CIs on rows/items valid in both arms (SPEC 3.7)."""
  zs_map = {(it.study_id, it.key): it for it in zero_shot_items if it.qtype in CLOSED_TYPES}
  matched = [(it, zs_map[(it.study_id, it.key)])
             for it in sorted(items, key=lambda x: (x.study_id, x.key))
             if it.qtype in CLOSED_TYPES and (it.study_id, it.key) in zs_map and it.qtype == zs_map[(it.study_id, it.key)].qtype]
  if not matched:
    return pd.DataFrame(columns=list(METRIC_COLUMNS))

  zs_items = [p[1] for p in matched]
  p_map_z, z_groups = _canonical_personas(zs_items)
  n_z_personas = len(p_map_z)
  z_prep = [_prep_item(it, p_map_z, None, 200, seed) for it in zs_items]
  w_z = _bootstrap_weights(z_groups, n_z_personas, n_resamples, seed)

  paired = [pair for it_t, it_z in matched if (pair := _pair_arm_items(it_t, it_z)) is not None]
  paired_t, paired_z = [p[0] for p in paired], [p[1] for p in paired]
  if paired:
    p_map_p, p_groups = _canonical_personas(paired_t + paired_z)
    n_p_personas = len(p_map_p)
    pt_prep = [_prep_item(it, p_map_p, None, 200, seed) for it in paired_t]
    pz_prep = [_prep_item(it, p_map_p, None, 200, seed) for it in paired_z]
    w_p = _bootstrap_weights(p_groups, n_p_personas, n_resamples, seed)
  else:
    n_p_personas, pt_prep, pz_prep, w_p = 0, [], [], np.ones((1, 0), dtype=float)

  present_qtypes = [qt for qt in CLOSED_TYPES
                    if any(r["qtype"] == qt for r in z_prep) or any(r["qtype"] == qt for r in pt_prep)]
  rows: list[dict[str, Any]] = []
  lift_names = {
      "twin_accuracy": ("twin_accuracy_zero_shot", "twin_accuracy_lift_over_zero_shot"),
      "persona_lift": ("persona_lift_zero_shot", "persona_lift_over_zero_shot"),
      "crowd_fidelity": ("crowd_fidelity_zero_shot", "crowd_fidelity_lift_over_zero_shot"),
      "spread_fidelity": ("spread_fidelity_zero_shot", "spread_fidelity_lift_over_zero_shot"),
  }
  for qt in (*present_qtypes, "all_closed"):
    z_sub = z_prep if qt == "all_closed" else [r for r in z_prep if r["qtype"] == qt]
    z_acc = _eval_acc_metrics(z_sub, w_z, n_z_personas)
    z_fid = _eval_fidelity(z_sub, w_z, False)
    z_res = {**z_acc, **{k: v[:4] for k, v in z_fid.items()}}

    pt_sub = pt_prep if qt == "all_closed" else [r for r in pt_prep if r["qtype"] == qt]
    pz_sub = pz_prep if qt == "all_closed" else [r for r in pz_prep if r["qtype"] == qt]
    pt_acc = _eval_acc_metrics(pt_sub, w_p, n_p_personas) if pt_sub else {}
    pz_acc = _eval_acc_metrics(pz_sub, w_p, n_p_personas) if pz_sub else {}
    pt_fid = _eval_fidelity(pt_sub, w_p, False) if pt_sub else {}
    pz_fid = _eval_fidelity(pz_sub, w_p, False) if pz_sub else {}
    pt_res = {**pt_acc, **{k: v[:4] for k, v in pt_fid.items()}}
    pz_res = {**pz_acc, **{k: v[:4] for k, v in pz_fid.items()}}

    for base, (zs_name, lift_name) in lift_names.items():
      if base in z_res:
        uninf = z_fid[base][4] if base in z_fid else 0
        rows.append(_metric_row(zs_name, qt, "headline", *z_res[base], uninf))
      if base in pt_res and base in pz_res:
        _, n_it, n_rw, n_p = pt_res[base]
        uninf_l = pt_fid[base][4] if base in pt_fid else 0
        rows.append(_metric_row(lift_name, qt, "headline", pt_res[base][0] - pz_res[base][0],
                                n_it, n_rw, n_p, uninf_l))

  return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))
